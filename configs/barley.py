"""SANO3 configuration for Barley."""

seed = 42

model = dict(
    classname_path='configs/classes/barley.txt',
    num_cluster=10,
    tau=0.4,
    gain_threshold=0.01,
    prob_thd=0.0,
    bg_idx=-1,
    query_batch_size=32,
)

data = dict(
    root='data/barley/',
    image_dir='img_dir',
    mask_dir='ann_dir',
    image_suffix='.png',
    mask_suffix='.png',
    reduce_zero_label=True,
    num_classes=3,
    classes=(
        'flue-cured tobacco',
        'corn',
        'adlay',
    ),
    palette=[
        [79, 253, 199],
        [221, 53, 223],
        [251, 255, 41],
    ],
)
