"""SANO3 configuration for Forest."""

seed = 42

model = dict(
    classname_path='configs/classes/forest.txt',
    num_cluster=6,
    tau=0.4,
    gain_threshold=0.3,
    prob_thd=0.0,
    bg_idx=-1,
    query_batch_size=32,
)

data = dict(
    root='data/Forest/',
    image_dir='img_dir',
    mask_dir='ann_dir',
    image_suffix='.png',
    mask_suffix='.png',
    reduce_zero_label=False,
    num_classes=10,
    classes=(
        'Sky',
        'Deciduous trees',
        'Coniferous trees',
        'Fallen trees',
        'Dirt ground',
        'Ground vegetation',
        'Rocks',
        'Building',
        'Fence',
        'Car',
    ),
    palette=[
        [0, 255, 255],
        [0, 127, 0],
        [19, 132, 69],
        [0, 53, 65],
        [130, 76, 0],
        [152, 251, 152],
        [151, 126, 171],
        [250, 150, 0],
        [115, 176, 195],
        [123, 123, 123],
    ],
)
