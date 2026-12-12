"""Training-free open-vocabulary segmentation with SANO3."""

import sys
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.transforms import v2

from .ops import (GlobalPrototypeBank, cluster_tokens, condition_text, extract_primitives,
                  inject_prototypes, reduce_synonyms, relation_aware_matching)
from .prompting import append_points, cache_candidates, candidate_pool, select_point_prompts

THIRD_PARTY = Path(__file__).resolve().parents[1] / 'third_party'
if str(THIRD_PARTY) not in sys.path:
    sys.path.insert(0, str(THIRD_PARTY))

from dinov2.hub.backbones import dinov2_vitl14
from sam3 import build_sam3_image_model
from sam3.model.data_misc import FindStage
from sam3.model.sam3_image_processor import Sam3Processor


def load_class_queries(path):
    """One output class per nonempty line and one text query per synonym."""
    words, class_ids = [], []
    lines = Path(path).read_text(encoding='utf-8-sig').splitlines()
    for index, line in enumerate(line for line in lines if line.strip()):
        names = [name.strip() for name in line.split(',') if name.strip()]
        if not names:
            raise ValueError(f'Missing class names in {path} at class {index}')
        words.extend(names)
        class_ids.extend([index] * len(names))
    if not words:
        raise ValueError(f'Empty class vocabulary: {path}')
    return words, class_ids


def weighted_masks(outputs, size, batch_size):
    """Q = sigmoid(mask logits) × sigmoid(presence logits)."""
    masks = outputs['semantic_seg']
    if masks.ndim == 3:
        masks = masks.unsqueeze(1)
    masks = F.interpolate(masks, size=size, mode='bilinear', align_corners=False).sigmoid()
    presence = outputs['presence_logit_dec'].sigmoid().reshape(batch_size, -1).mean(dim=1)
    return (masks[:, 0] * presence.view(batch_size, 1, 1)).float()


class SANO3(nn.Module):
    """Use a fresh instance for each dataset so its prototype bank starts empty."""

    @torch.no_grad()
    def __init__(self, classname_path, num_cluster, tau, gain_threshold, prob_thd=0.0,
                 bg_idx=-1, query_batch_size=32, sam_checkpoint='weights/sam3.pt',
                 dino_checkpoint='weights/dinov2_vitl14_pretrain.pth'):
        super().__init__()
        self.device = torch.device('cuda')
        words, class_ids = load_class_queries(classname_path)
        self.num_classes = max(class_ids) + 1
        self.num_queries = len(words)
        self.query_ids = torch.tensor(class_ids, device=self.device)
        self.num_clusters = num_cluster * self.num_queries
        self.tau = tau
        self.gain_threshold = gain_threshold
        self.prob_thd = prob_thd
        self.bg_idx = bg_idx
        self.batch_size = query_batch_size

        self.sam = build_sam3_image_model(
            bpe_path=str(THIRD_PARTY / 'sam3/assets/bpe_simple_vocab_16e6.txt.gz'),
            checkpoint_path=str(sam_checkpoint), device='cuda')
        self.processor = Sam3Processor(self.sam, device=self.device)
        self.text = self.sam.backbone.forward_text(words, device='cuda')
        self.bank = GlobalPrototypeBank(self.num_queries, self.text['language_features'].shape[-1],
                                        self.device)

        self.dino = dinov2_vitl14(pretrained=False)
        state = torch.load(dino_checkpoint, map_location='cpu', weights_only=True)
        self.dino.load_state_dict(state, strict=True)
        self.dino.to(self.device).eval()
        side = 32 * self.dino.patch_embed.patch_size[0]
        self.preprocess = v2.Compose([
            v2.ToImage(),
            v2.Resize((side, side), antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    def _ground(self, backbone, tokens, padding, indices, size, trials=None):
        """Decode a batch of queries or several candidate prompts for one query."""
        batch = len(indices)
        ids = torch.as_tensor(indices, device=self.device, dtype=torch.long)
        inputs = dict(backbone)
        inputs['language_features'] = tokens[:, ids, :]
        inputs['language_mask'] = padding[ids]
        inputs['language_embeds'] = self.text['language_embeds'][:, ids, :]
        stage = FindStage(
            img_ids=torch.zeros(batch, device=self.device, dtype=torch.long),
            text_ids=torch.arange(batch, device=self.device, dtype=torch.long),
            input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
            input_points=None, input_points_mask=None)
        prompt = self.sam._get_dummy_prompt(num_prompts=batch)
        if trials:
            append_points(prompt, trials, backbone['vision_features'].shape[-2:])
        outputs = self.sam.forward_grounding(backbone_out=inputs, find_input=stage,
                                             geometric_prompt=prompt, find_target=None)
        return weighted_masks(outputs, size, batch)

    def _refine(self, backbone, tokens, padding, masks, assigned, size):
        """Decode all queries, then re-decode only those that accepted prompts."""
        def decode(indices, trials=None):
            return self._ground(backbone, tokens, padding, indices, size, trials)

        scores = torch.empty((self.num_queries, *size), device=self.device)
        for start in range(0, self.num_queries, self.batch_size):
            ids = list(range(start, min(start + self.batch_size, self.num_queries)))
            scores[ids] = decode(ids)

        cache = cache_candidates(masks, backbone['vision_features'])
        # Unassigned clusters cannot supply negative points.
        assigned_ids = {k for clusters in assigned.values() for k in clusters}
        prompts = {}
        for index in range(self.num_queries):
            target = assigned.get(index, [])
            other = list(assigned_ids - set(target))

            def run_trials(trials):
                return decode([index] * len(trials), trials)

            points = select_point_prompts(candidate_pool(cache, target), candidate_pool(cache, other),
                                          scores[index], run_trials, self.gain_threshold)
            if points is not None:
                prompts[index] = points

        prompted = list(prompts)
        for start in range(0, len(prompted), self.batch_size):
            ids = prompted[start:start + self.batch_size]
            scores[ids] = decode(ids, [prompts[i] for i in ids])
        return scores

    @torch.no_grad()
    def predict(self, image, output_size=None):
        """Return a label map [H, W] and class scores [C, H, W] for an RGB PIL image."""
        x = self.preprocess(image).unsqueeze(0).to(self.device)
        features = self.dino.get_intermediate_layers(x, reshape=True, norm=True)[-1]
        cluster_map, groups = cluster_tokens(features, self.num_clusters)

        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            backbone = self.processor.set_image(image)['backbone_out']
            primitives, masks = extract_primitives(backbone['vision_features'], cluster_map, groups)
            text = condition_text(primitives, self.text['language_features'], self.text['language_mask'])
            matches = relation_aware_matching(primitives, text)
            tokens, padding, assigned, updates = inject_prototypes(
                self.text, primitives, matches, self.bank, self.tau)
            scores = self._refine(backbone, tokens, padding, masks, assigned, image.size[::-1])
            for index, prototype, confidence in updates:
                self.bank.update(index, prototype, confidence)

        if output_size is not None and scores.shape[-2:] != tuple(output_size):
            scores = F.interpolate(scores.unsqueeze(0), size=output_size, mode='bilinear',
                                   align_corners=False).squeeze(0)
        if not torch.isfinite(scores).all():
            raise FloatingPointError('Non-finite segmentation scores')
        if self.num_classes != self.num_queries:
            scores = reduce_synonyms(scores, self.query_ids, self.num_classes)
        prediction = scores.argmax(dim=0)
        if self.bg_idx >= 0:
            prediction[scores.max(dim=0).values < self.prob_thd] = self.bg_idx
        return prediction, scores
