"""SANO3 configuration for GIS."""

seed = 42

model = dict(
    classname_path='configs/classes/gis.txt',
    num_cluster=6,
    tau=0.6,
    gain_threshold=0.05,
    prob_thd=0.7,
    bg_idx=0,
    query_batch_size=32,
)

data = dict(
    root='data/GeoSAM_Data/D_gen',
    image_dir='images',
    mask_dir='ann_dir',
    image_suffix='.png',
    mask_suffix='.png',
    reduce_zero_label=False,
    num_classes=3,
    classes=(
        'Background',
        'Sidewalk and crosswalk',
        'Roads',
    ),
    palette=[
        [79, 253, 199],
        [221, 53, 223],
        [251, 255, 41],
    ],
)
