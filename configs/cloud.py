"""SANO3 configuration for Cloud."""

seed = 42

model = dict(
    classname_path='configs/classes/cloud.txt',
    num_cluster=8,
    tau=0.8,
    gain_threshold=0.1,
    prob_thd=0.0,
    bg_idx=-1,
    query_batch_size=32,
)

data = dict(
    root='data/cloud/data/l8_biome/',
    image_dir='img_dir/val',
    mask_dir='ann_dir/val',
    image_suffix='.png',
    mask_suffix='.png',
    reduce_zero_label=False,
    num_classes=4,
    classes=(
        'Clear sky',
        'Cloud Shadow',
        'Thin Cloud',
        'Thick Cloud',
    ),
    palette=[
        [79, 253, 199],
        [221, 53, 223],
        [251, 255, 41],
        [77, 2, 115],
    ],
)
