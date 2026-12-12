# FG-OVSSRS Bench

Download [FG-OVSSRS.zip](https://huggingface.co/datasets/blackdyc/FG-OVSSRS/tree/main) and extract it. You can also use the Hugging Face CLI.

```bash
hf download blackdyc/FG-OVSSRS FG-OVSSRS.zip --repo-type dataset --local-dir data
```

Place or symlink each dataset under the repository root as shown below. Image and annotation directories are relative to the dataset root. To keep your own layout, pass that root to `--data-root`.

| Dataset | Default root | Images | Annotations | Image → label |
| :--- | :--- | :--- | :--- | :--- |
| [Forest](../configs/forest.py) | `data/Forest` | `img_dir` | `ann_dir` | `.png` → `.png` |
| [Cloud](../configs/cloud.py) | `data/cloud/data/l8_biome` | `img_dir/val` | `ann_dir/val` | `.png` → `.png` |
| [Rescue](../configs/rescue.py) | `data/Rescue` | `img_dir` | `ann_dir` | `.jpg` → `_lab.png` |
| [GIS](../configs/gis.py) | `data/GeoSAM_Data/D_gen` | `images` | `ann_dir` | `.png` → `.png` |
| [YRCC](../configs/yrcc.py) | `data/NWPU_YRCC/val+test` | `img_dir` | `ann_dir` | `.png` → `.png` |
| [SkyScapes](../configs/skyscapes.py) | `data/SkyScapes/train+val_crop` | `img_dir` | `ann_dir` | `.png` → `.png` |
| [RSMI](../configs/rsmi.py) | `data/Fine_RSMI` | `images/test` | `mask/test` | `.tif` → `.tif` |
| [Barley](../configs/barley.py) | `data/barley` | `img_dir` | `ann_dir` | `.png` → `.png` |

The evaluator pairs images and single-channel label maps by relative path. It ignores label 255. For datasets with `reduce_zero_label=True`, it also ignores label 0 and shifts the remaining class IDs down by one. Keep the original labels and the [vocabulary](../configs/classes) in their supplied order.

## Evaluate all datasets

Run the following commands from the repository root. Each command initializes a new global prototype bank.

```bash
python evaluate.py forest --output outputs/forest
python evaluate.py cloud --output outputs/cloud
python evaluate.py rescue --output outputs/rescue
python evaluate.py gis --output outputs/gis
python evaluate.py yrcc --output outputs/yrcc
python evaluate.py skyscapes --output outputs/skyscapes
python evaluate.py rsmi --output outputs/rsmi
python evaluate.py barley --output outputs/barley
```
