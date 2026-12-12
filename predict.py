"""Segment a single image using a dataset vocabulary or a custom class file."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from sano3.runtime import build_model, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image')
    parser.add_argument('--config', default='forest')
    parser.add_argument('--classes', help='One class per line with comma-separated synonyms')
    parser.add_argument('--sam-checkpoint')
    parser.add_argument('--dino-checkpoint')
    parser.add_argument('--output', default='outputs/prediction.png')
    args = parser.parse_args()
    output = Path(args.output)
    if output.suffix.lower() != '.png':
        parser.error('Use a .png output path to preserve the label IDs')
    if output.resolve() == Path(args.image).resolve():
        parser.error('Choose a different path for the output mask')
    config = load_config(args.config)
    if args.classes:
        config['model']['classname_path'] = args.classes
        config['model']['bg_idx'] = -1
    model = build_model(config, args.sam_checkpoint, args.dino_checkpoint)
    if model.num_classes > 256:
        parser.error('Indexed PNG supports up to 256 classes')
    with Image.open(args.image) as image, torch.no_grad():
        labels, _ = model.predict(image.convert('RGB'))
    labels = labels.cpu().numpy().astype(np.uint8)
    output.parent.mkdir(parents=True, exist_ok=True)
    mask = Image.fromarray(labels)
    if args.classes:
        palette = np.random.default_rng(config['seed']).integers(0, 256, (256, 3), dtype=np.uint8)
    else:
        palette = np.asarray(config['data']['palette'], dtype=np.uint8)
    mask.putpalette(palette.ravel().tolist())
    mask.save(output)
    print(output)


if __name__ == '__main__':
    main()
