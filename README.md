<div align="center">


# SANO3

**From Visual Primitives to Semantic Masks: Fine-Grained Visual-Linguistic Alignment for Open-Vocabulary Remote Sensing Image Segmentation**

**ECCV 2026**

[Yuchen Deng](https://orcid.org/0009-0005-9710-6438) · [Yang Xu](https://orcid.org/0000-0003-3514-9705) · [Zhihui Wei](https://orcid.org/0000-0002-4841-6051) · [Zebin Wu](https://orcid.org/0000-0002-7162-0202)

Nanjing University of Science and Technology

[Paper](https://link.springer.com/chapter/10.1007/978-3-032-37242-0_34) · [FG-OVSSRS Bench](https://huggingface.co/datasets/blackdyc/FG-OVSSRS) · [Quick start](#quick-start) · [Results](#results) · [Citation](#citation)

</div>

**SANO3** is a training-free framework for fine-grained open-vocabulary segmentation of remote sensing images. Given an image and a list of class names, SANO3 uses DINOv2 to group patches into visual primitives. It [aligns the primitives with text queries](sano3/ops.py), augments the queries with local and global prototypes, and [iteratively selects point prompts](sano3/prompting.py) to refine SAM 3 masks.

![SANO3 framework showing visual primitive extraction, relation-aware alignment, prototype injection and iterative point prompting](assets/framework.png)

## Installation

We use Python 3.9, PyTorch 2.3.0 and CUDA 11.8 on an NVIDIA RTX 4090. SAM 3 inference requires a CUDA GPU with BF16 support.

```bash
git clone https://github.com/blackdyc/SANO3.git
cd SANO3
conda create -n sano3 python=3.9 -y
conda activate sano3
python -m pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

### Model weights

Request access to [SAM 3](https://huggingface.co/facebook/sam3) on Hugging Face. Once approved, download the SAM 3 and [DINOv2 ViT-L/14](https://github.com/facebookresearch/dinov2) checkpoints.

```bash
hf auth login
hf download facebook/sam3 sam3.pt --local-dir weights
curl -fL https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth -o weights/dinov2_vitl14_pretrain.pth
```

To reuse existing checkpoints, pass `--sam-checkpoint` and `--dino-checkpoint` to either entry point.

## Quick start

Segment a single image with the [YRCC vocabulary](configs/classes/yrcc.txt). Replace `path/to/image.png` with your RGB image.

```bash
python predict.py path/to/image.png --config yrcc --output outputs/yrcc.png
```

For custom categories, create a UTF-8 text file with one class per line. Separate synonyms with commas.

```text
shore, bank
water, river
ice, river ice, frozen river
```

```bash
python predict.py path/to/image.png --config yrcc --classes classes.txt --output outputs/mask.png
```

The output is an indexed PNG. Pixel values are zero-based class IDs in file order. Synonyms share a class ID and their scores are combined by pixelwise maximum. A custom vocabulary uses the chosen configuration's clustering and prompting parameters without background thresholding.

## Evaluation

[FG-OVSSRS Bench](https://huggingface.co/datasets/blackdyc/FG-OVSSRS) covers eight remote sensing datasets. Follow the [data preparation guide](docs/datasets.md) to arrange the images and labels.

```bash
python evaluate.py yrcc --output outputs/yrcc
```

Use a dataset name or a [configuration file](configs). To evaluate the first five images from a different data directory, run

```bash
python evaluate.py configs/yrcc.py --data-root /path/to/NWPU_YRCC/val+test --limit 5 --output outputs/yrcc_demo
```

Each evaluation starts with an empty prototype bank and processes images in sorted order. The output directory contains `metrics.json` with aggregate and per-class scores, the configuration, the image order and per-image statistics.

## Results

![Table 2 from our ECCV 2026 paper comparing mIoU on the eight FG-OVSSRS datasets](assets/results.png)

## Citation

If you use SANO3 or FG-OVSSRS Bench in your research, please cite our paper.

```bibtex
@inproceedings{deng2026sano3,
  title     = {From Visual Primitives to Semantic Masks: Fine-Grained Visual-Linguistic Alignment for Open-Vocabulary Remote Sensing Image Segmentation},
  author    = {Deng, Yuchen and Xu, Yang and Wei, Zhihui and Wu, Zebin},
  booktitle = {European Conference on Computer Vision (ECCV)},
  pages     = {611--628},
  year      = {2026},
  doi       = {10.1007/978-3-032-37242-0_34}
}
```

## Acknowledgements

We thank the authors of [SAM 3](https://github.com/facebookresearch/sam3), [DINOv2](https://github.com/facebookresearch/dinov2), [SegEarth-OV](https://github.com/likyoo/SegEarth-OV) and [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) for their open-source work.

## License

SANO3 code is released under [Apache-2.0](LICENSE). See [third-party licenses](third_party/README.md) for the included backbone code and tokenizer.
