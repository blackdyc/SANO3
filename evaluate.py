"""Evaluate SANO3 on one FG-OVSSRS dataset."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from sano3.data import image_mask_pairs, image_size, read_mask
from sano3.metrics import intersection_and_union, summarize
from sano3.runtime import build_model, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', help='Dataset name or configuration path')
    parser.add_argument('--data-root', help='Override the dataset root directory')
    parser.add_argument('--sam-checkpoint')
    parser.add_argument('--dino-checkpoint')
    parser.add_argument('--output', help='Result directory (default: outputs/<dataset>)')
    parser.add_argument('--limit', type=int, help='Evaluate a prefix for a quick check')
    args = parser.parse_args()
    config = load_config(args.config)
    if args.data_root:
        config['data']['root'] = args.data_root
    if args.sam_checkpoint:
        config['model']['sam_checkpoint'] = args.sam_checkpoint
    if args.dino_checkpoint:
        config['model']['dino_checkpoint'] = args.dino_checkpoint
    pairs = image_mask_pairs(config['data'])
    if args.limit is not None:
        if args.limit < 1:
            parser.error('--limit must be positive')
        pairs = pairs[:args.limit]
    output = Path(args.output) if args.output else Path('outputs') / Path(args.config).stem.lower()
    if (output / 'metrics.json').exists():
        parser.error(f'Choose a new output directory to preserve existing results in {output}')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    start = time.perf_counter()
    model = build_model(config)
    if model.num_classes != config['data']['num_classes']:
        raise ValueError('The vocabulary and dataset must have the same number of classes')
    rows, processed = [], []
    with torch.no_grad():
        for index, (path, mask_path) in enumerate(pairs, 1):
            with Image.open(path) as image:
                prediction = model.predict(image.convert('RGB'), output_size=image_size(path))[0]
            label = read_mask(mask_path, config['data']['reduce_zero_label'])
            rows.append(intersection_and_union(prediction, label, config['data']['num_classes']))
            processed.append(str(path))
            if index % 10 == 0 or index == len(pairs):
                print(f'[{index}/{len(pairs)}] {time.perf_counter() - start:.1f}s', flush=True)
    metrics, iou, stats = summarize(rows)
    result = dict(metrics=metrics, class_iou={name: float(v) if np.isfinite(v) else None
                  for name, v in zip(config['data']['classes'], iou)}, images=len(pairs),
                  scope='prefix' if args.limit is not None else 'full',
                  elapsed_seconds=time.perf_counter() - start)
    np.savez_compressed(output / 'per_image_stats.npz', intersection=stats[:, 0],
                        union=stats[:, 1], pred_area=stats[:, 2], gt_area=stats[:, 3])
    (output / 'processed_images.json').write_text(json.dumps(processed, indent=2), encoding='utf-8')
    (output / 'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
