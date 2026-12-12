"""SANO3 configuration for Rescue."""

seed = 42

model = dict(
    classname_path='configs/classes/rescue.txt',
    num_cluster=8,
    tau=0.2,
    gain_threshold=0.1,
    prob_thd=0.0,
    bg_idx=-1,
    query_batch_size=8,
)

data = dict(
    root='data/Rescue/',
    image_dir='img_dir',
    mask_dir='ann_dir',
    image_suffix='.jpg',
    mask_suffix='_lab.png',
    reduce_zero_label=True,
    num_classes=11,
    classes=(
        'debris',
        'water',
        'building-no-damage',
        'building-medium-damage',
        'building-major-damage',
        'building-total-destruction',
        'vehicle',
        'road',
        'tree',
        'pool',
        'sand',
    ),
    palette=[
        [61, 230, 250],
        [180, 120, 120],
        [235, 255, 7],
        [255, 184, 6],
        [255, 0, 0],
        [255, 0, 245],
        [140, 140, 140],
        [160, 150, 20],
        [4, 250, 7],
        [255, 235, 0],
        [0, 255, 255],
    ],
)
