# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
# Modified for SANO3: retain SAM 3 image grounding inference only.
# Distributed under the SAM License; see third_party/licenses/SAM3_LICENSE.
import torch
import torch.nn as nn
from iopath.common.file_io import g_pathmgr
from sam3.model.decoder import TransformerDecoder, TransformerDecoderLayer
from sam3.model.encoder import TransformerEncoderFusion, TransformerEncoderLayer
from sam3.model.geometry_encoders import SequenceGeometryEncoder
from sam3.model.maskformer_segmentation import PixelDecoder, UniversalSegmentationHead
from sam3.model.memory import CXBlock
from sam3.model.model_misc import DotProductScoring, MLP, MultiheadAttentionWrapper as MultiheadAttention, TransformerWrapper
from sam3.model.necks import Sam3DualViTDetNeck
from sam3.model.position_encoding import PositionEmbeddingSine
from sam3.model.sam3_image import Sam3Image
from sam3.model.text_encoder_ve import VETextEncoder
from sam3.model.tokenizer_ve import SimpleTokenizer
from sam3.model.vitdet import ViT
from sam3.model.vl_combiner import SAM3VLBackbone


def _setup_tf32() -> None:
    """Enable TensorFloat-32 for Ampere GPUs if available."""
    if torch.cuda.is_available():
        device_props = torch.cuda.get_device_properties(0)
        if device_props.major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True


_setup_tf32()


def _create_position_encoding(precompute_resolution=None):
    """Create position encoding for visual backbone."""
    return PositionEmbeddingSine(
        num_pos_feats=256,
        normalize=True,
        scale=None,
        temperature=10000,
        precompute_resolution=precompute_resolution
    )


def _create_vit_backbone(compile_mode=None):
    """Create ViT backbone for visual feature extraction."""
    return ViT(
        img_size=1008,
        pretrain_img_size=336,
        patch_size=14,
        embed_dim=1024,
        depth=32,
        num_heads=16,
        mlp_ratio=4.625,
        norm_layer='LayerNorm',
        drop_path_rate=0.1,
        qkv_bias=True,
        use_abs_pos=True,
        tile_abs_pos=True,
        global_att_blocks=(7, 15, 23, 31),
        rel_pos_blocks=(),
        use_rope=True,
        use_interp_rope=True,
        window_size=24,
        pretrain_use_cls_token=True,
        retain_cls_token=False,
        ln_pre=True,
        ln_post=False,
        return_interm_layers=False,
        bias_patch_embed=False,
        compile_mode=compile_mode
    )


def _create_vit_neck(position_encoding, vit_backbone):
    """Create ViT neck for feature pyramid."""
    return Sam3DualViTDetNeck(
        position_encoding=position_encoding,
        d_model=256,
        scale_factors=[4.0, 2.0, 1.0, 0.5],
        trunk=vit_backbone,
        add_sam2_neck=False
    )


def _create_vl_backbone(vit_neck, text_encoder):
    """Create visual-language backbone."""
    return SAM3VLBackbone(visual=vit_neck, text=text_encoder, scalp=1)


def _create_transformer_encoder() -> TransformerEncoderFusion:
    """Create transformer encoder with its layer."""
    encoder_layer = TransformerEncoderLayer(
        activation='relu',
        d_model=256,
        dim_feedforward=2048,
        dropout=0.1,
        pos_enc_at_attn=True,
        pos_enc_at_cross_attn_keys=False,
        pos_enc_at_cross_attn_queries=False,
        pre_norm=True,
        self_attention=MultiheadAttention(
            num_heads=8, dropout=0.1, embed_dim=256, batch_first=True
        ),
        cross_attention=MultiheadAttention(
            num_heads=8, dropout=0.1, embed_dim=256, batch_first=True
        )
    )
    encoder = TransformerEncoderFusion(
        layer=encoder_layer,
        num_layers=6,
        d_model=256,
        num_feature_levels=1,
        frozen=False,
        use_act_checkpoint=True,
        add_pooled_text_to_img_feat=False,
        pool_text_with_mask=True
    )
    return encoder


def _create_transformer_decoder() -> TransformerDecoder:
    """Create transformer decoder with its layer."""
    decoder_layer = TransformerDecoderLayer(
        activation='relu',
        d_model=256,
        dim_feedforward=2048,
        dropout=0.1,
        cross_attention=MultiheadAttention(num_heads=8, dropout=0.1, embed_dim=256),
        n_heads=8,
        use_text_cross_attention=True
    )
    decoder = TransformerDecoder(
        layer=decoder_layer,
        num_layers=6,
        num_queries=200,
        return_intermediate=True,
        box_refine=True,
        num_o2m_queries=0,
        dac=True,
        boxRPB='log',
        d_model=256,
        frozen=False,
        interaction_layer=None,
        dac_use_selfatt_ln=True,
        resolution=1008,
        stride=14,
        use_act_checkpoint=True,
        presence_token=True
    )
    return decoder


def _create_dot_product_scoring():
    """Create dot product scoring module."""
    prompt_mlp = MLP(
        input_dim=256,
        hidden_dim=2048,
        output_dim=256,
        num_layers=2,
        dropout=0.1,
        residual=True,
        out_norm=nn.LayerNorm(256)
    )
    return DotProductScoring(d_model=256, d_proj=256, prompt_mlp=prompt_mlp)


def _create_segmentation_head(compile_mode=None):
    """Create segmentation head with pixel decoder."""
    pixel_decoder = PixelDecoder(
        num_upsampling_stages=3,
        interpolation_mode='nearest',
        hidden_dim=256,
        compile_mode=compile_mode
    )
    cross_attend_prompt = MultiheadAttention(num_heads=8, dropout=0, embed_dim=256)
    segmentation_head = UniversalSegmentationHead(
        hidden_dim=256,
        upsampling_stages=3,
        aux_masks=False,
        presence_head=False,
        dot_product_scorer=None,
        act_ckpt=True,
        cross_attend_prompt=cross_attend_prompt,
        pixel_decoder=pixel_decoder
    )
    return segmentation_head


def _create_geometry_encoder():
    """Create geometry encoder with all its components."""
    geo_pos_enc = _create_position_encoding()
    cx_block = CXBlock(
        dim=256, kernel_size=7, padding=3, layer_scale_init_value=1e-06, use_dwconv=True
    )
    geo_layer = TransformerEncoderLayer(
        activation='relu',
        d_model=256,
        dim_feedforward=2048,
        dropout=0.1,
        pos_enc_at_attn=False,
        pre_norm=True,
        self_attention=MultiheadAttention(
            num_heads=8, dropout=0.1, embed_dim=256, batch_first=False
        ),
        pos_enc_at_cross_attn_queries=False,
        pos_enc_at_cross_attn_keys=True,
        cross_attention=MultiheadAttention(
            num_heads=8, dropout=0.1, embed_dim=256, batch_first=False
        )
    )
    input_geometry_encoder = SequenceGeometryEncoder(
        pos_enc=geo_pos_enc,
        encode_boxes_as_points=False,
        points_direct_project=True,
        points_pool=True,
        points_pos_enc=True,
        boxes_direct_project=True,
        boxes_pool=True,
        boxes_pos_enc=True,
        d_model=256,
        num_layers=3,
        layer=geo_layer,
        use_act_ckpt=True,
        add_cls=True,
        add_post_encode_proj=True
    )
    return input_geometry_encoder


def _create_sam3_model(
    backbone, transformer, input_geometry_encoder, segmentation_head, dot_prod_scoring
):
    """Create the SAM3 image model."""
    common_params = {
        'backbone': backbone,
        'transformer': transformer,
        'input_geometry_encoder': input_geometry_encoder,
        'segmentation_head': segmentation_head,
        'num_feature_levels': 1,
        'o2m_mask_predict': True,
        'dot_prod_scoring': dot_prod_scoring,
        'use_instance_query': False,
        'multimask_output': True
    }
    model = Sam3Image(**common_params)
    return model


def _create_text_encoder(bpe_path: str) -> VETextEncoder:
    """Create SAM3 text encoder."""
    tokenizer = SimpleTokenizer(bpe_path=bpe_path)
    return VETextEncoder(tokenizer=tokenizer, d_model=256, width=1024, heads=16, layers=24)


def _create_vision_backbone(compile_mode=None) -> Sam3DualViTDetNeck:
    """Create SAM3 visual backbone with ViT and neck."""
    position_encoding = _create_position_encoding(precompute_resolution=1008)
    vit_backbone: ViT = _create_vit_backbone(compile_mode=compile_mode)
    vit_neck: Sam3DualViTDetNeck = _create_vit_neck(position_encoding, vit_backbone)
    return vit_neck


def _create_sam3_transformer() -> TransformerWrapper:
    """Create SAM3 transformer encoder and decoder."""
    encoder: TransformerEncoderFusion = _create_transformer_encoder()
    decoder: TransformerDecoder = _create_transformer_decoder()
    return TransformerWrapper(encoder=encoder, decoder=decoder, d_model=256)


def _load_checkpoint(model, checkpoint_path):
    """Load model checkpoint from file."""
    with g_pathmgr.open(checkpoint_path, 'rb') as f:
        ckpt = torch.load(f, map_location='cpu', weights_only=True)
    if 'model' in ckpt and isinstance(ckpt['model'], dict):
        ckpt = ckpt['model']
    sam3_image_ckpt = {k.replace('detector.', ''): v for (k, v) in ckpt.items() if 'detector' in k}
    missing, _ = model.load_state_dict(sam3_image_ckpt, strict=False)
    if missing:
        raise RuntimeError(f"Incomplete SAM 3 checkpoint. Missing keys: {missing}")


def build_sam3_image_model(bpe_path, checkpoint_path, device='cuda'):
    """Construct the image grounding model from a local SAM 3 checkpoint."""
    vision_encoder = _create_vision_backbone()
    text_encoder = _create_text_encoder(bpe_path)
    backbone = _create_vl_backbone(vision_encoder, text_encoder)
    transformer = _create_sam3_transformer()
    dot_prod_scoring = _create_dot_product_scoring()
    segmentation_head = _create_segmentation_head()
    input_geometry_encoder = _create_geometry_encoder()
    model = _create_sam3_model(
        backbone, transformer, input_geometry_encoder, segmentation_head, dot_prod_scoring
    )
    _load_checkpoint(model, checkpoint_path)
    if device == 'cuda':
        model = model.cuda()
    model.eval()
    return model
