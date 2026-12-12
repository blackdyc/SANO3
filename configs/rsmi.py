"""SANO3 configuration for RSMI."""

seed = 42

model = dict(
    classname_path='configs/classes/rsmi.txt',
    num_cluster=4,
    tau=0.4,
    gain_threshold=0.2,
    prob_thd=0.0,
    bg_idx=-1,
    query_batch_size=32,
)

data = dict(
    root='data/Fine_RSMI',
    image_dir='images/test',
    mask_dir='mask/test',
    image_suffix='.tif',
    mask_suffix='.tif',
    reduce_zero_label=True,
    num_classes=3,
    classes=(
        'Limestone',
        'Sandstone',
        'Shale',
    ),
    palette=[
        [79, 253, 199],
        [221, 53, 223],
        [251, 255, 41],
    ],
)
