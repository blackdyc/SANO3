"""SANO3 configuration for YRCC."""

seed = 42

model = dict(
    classname_path='configs/classes/yrcc.txt',
    num_cluster=8,
    tau=0.6,
    gain_threshold=0.05,
    prob_thd=0.0,
    bg_idx=-1,
    query_batch_size=32,
)

data = dict(
    root='data/NWPU_YRCC/val+test',
    image_dir='img_dir',
    mask_dir='ann_dir',
    image_suffix='.png',
    mask_suffix='.png',
    reduce_zero_label=True,
    num_classes=3,
    classes=(
        'shore',
        'water',
        'ice',
    ),
    palette=[
        [79, 253, 199],
        [221, 53, 223],
        [251, 255, 41],
    ],
)
