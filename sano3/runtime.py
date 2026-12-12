"""Configuration and reproducible inference setup."""
import random
import runpy
from pathlib import Path

import numpy as np
import torch


def load_config(config):
    path = Path(config)
    if not path.is_file():
        path = Path('configs') / f'{config.lower()}.py'
    values = runpy.run_path(str(path))
    return {key: values[key] for key in ['seed', 'model', 'data']}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def build_model(config, sam_checkpoint=None, dino_checkpoint=None):
    from .model import SANO3
    if not torch.cuda.is_available():
        raise RuntimeError('SANO3 requires a CUDA GPU with BF16 support')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('The configured SAM 3 inference uses BF16 autocast')
    kwargs = dict(config['model'])
    if sam_checkpoint:
        kwargs['sam_checkpoint'] = sam_checkpoint
    if dino_checkpoint:
        kwargs['dino_checkpoint'] = dino_checkpoint
    for key, default in [('sam_checkpoint', 'weights/sam3.pt'),
                         ('dino_checkpoint', 'weights/dinov2_vitl14_pretrain.pth')]:
        if not Path(kwargs.get(key, default)).is_file():
            raise FileNotFoundError(f'Missing {key}: {kwargs.get(key, default)}')
    seed_everything(config['seed'])
    fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        torch.backends.mha.set_fastpath_enabled(False)
        with torch.no_grad():
            model = SANO3(**kwargs)
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)
    return model.eval()
