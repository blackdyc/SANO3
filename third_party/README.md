# Third-party software

SANO3 includes the image inference components used by the two frozen backbones. Their licenses apply to the files listed below.

| Component | Files | License |
| --- | --- | --- |
| [SAM 3](https://github.com/facebookresearch/sam3) | `sam3/` | [SAM License](licenses/SAM3_LICENSE) |
| [DINOv2](https://github.com/facebookresearch/dinov2) | `dinov2/` | [Apache-2.0](licenses/DINOV2_LICENSE) |
| [OpenCLIP](https://github.com/mlfoundations/open_clip) and [CLIP](https://github.com/openai/CLIP) | Tokenizer sources and vocabulary used by SAM 3 | [OpenCLIP MIT](licenses/OPEN_CLIP_LICENSE) and [CLIP MIT](licenses/CLIP_LICENSE) |
| [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) | Label handling and IoU computation adapted in [data.py](../sano3/data.py) and [metrics.py](../sano3/metrics.py) | [Apache-2.0](licenses/MMSEGMENTATION_LICENSE) |

The SAM 3 model builder, image model and processor are adapted for single-image grounding. The DINOv2 subset contains the ViT backbone and its dependencies. Upstream copyright notices are retained. Model weights and datasets are distributed separately by their providers.
