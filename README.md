# Grounded 3D-Aware Spatial Vision-Language Modeling (CVPR'26)
[![website](https://img.shields.io/badge/website-6DE1D2?style=for-the-badge&logo=safari&labelColor=555555)](https://www.anjiecheng.me/gr3d)
[![Arxiv](https://img.shields.io/badge/Arxiv-F75A5A?style=for-the-badge&logo=arxiv&labelColor=555555)]()
[![Huggingface](https://img.shields.io/badge/Huggingface-FFD63A?style=for-the-badge&logo=huggingface&labelColor=555555)]()
<!-- [![License](https://img.shields.io/badge/-Apache%202.0-6de198?style=for-the-badge&logo=apache&labelColor=555555)](https://opensource.org/licenses/Apache-2.0) -->

## Method

![GR3D method overview](assets/method.png)

GR3D builds on Region-VLMs by adding streaming region insertion for visual
Chain-of-Thought reasoning. During CoT, the model repeatedly predicts a region,
extracts its visual embedding, and reinserts a region token into the text
sequence, enabling step-by-step spatial reasoning with dynamically refreshed
visual cues.

## Installation

```bash
./environment_setup.sh ENV
```

Creates a conda env named `ENV` with everything needed for both the demo and
the Omni3D evaluation: torch 2.3.0 + cu121, flash-attn, the vendored
`3rd_party/cubercnn/`, plus PyTorch3D / Detectron2 built from source.

## Quick Demo

`demo/detect3d.py` is a minimal standalone (non-gradio) script that runs the
model on a single image with user-supplied intrinsics. Two modes:

**detect** — open-set 3D detection by category. The model streams paired 2D /
3D boxes for every instance of `<query>` it finds in the image:

```bash
python demo/detect3d.py --model-path /path/to/gr3d-8b-det3d detect --query chair
```

Output (3-panel: 2D / 3D rendered / top-down):

![detect mode example](assets/demo_detect_chair.jpg)

**region** — region-prompted 3D box prediction. Give it a 2D bbox in
normalized **[0, 1000]** coordinates (Qwen-VL convention); the model conditions
on that region (via the `<mask>` token paired with a `Mask("bbox", ...)` media)
and returns the 3D box of whatever's inside — the category is inferred from the
region:

```bash
python demo/detect3d.py --model-path /path/to/gr3d-8b-det3d \
    region --bbox 336,255,507,509
```

(The bbox above corresponds to the backpack on the second chair in the demo image:
absolute pixels `245,135,370,270` on a 730×530 image → `336,255,507,509` in [0, 1000].)

![region mode example](assets/demo_region_backpack.jpg)

Defaults: `--image demo/demo_image.jpg`, `--K "[[529.5,0,365],[0,529.5,265],[0,0,1]]"`.
Visualizations land in `demo/out/visualize/<mode>/<image_id>.jpg`.

## Omni3D 3D Detection Evaluation

The `cotdet3d_*@all@gt` evaluation tasks reproduce 3D detection metrics on the
Omni3D test splits (KITTI, SUN RGB-D, ARKitScenes, Objectron, nuScenes, Hypersim).

### 1. Point at your Omni3D data

Follow the official Omni3D data prep instructions to download the per-dataset
JSON annotations and raw images:
[facebookresearch/omni3d → DATA.md](https://github.com/facebookresearch/omni3d/blob/main/DATA.md).

Once prepared, point the eval at the root either via env var:

```bash
export OMNI3D_DATA_ROOT=/path/to/your/omni3d_data
```

…or by editing the default in `configs/eval/omni3d.yaml`. The expected layout
matches the one produced by DATA.md:

```
$OMNI3D_DATA_ROOT/
├── Omni3D/
│   ├── KITTI_test.json
│   ├── SUNRGBD_test.json
│   └── ...
├── KITTI_object/...        # raw images (file_path inside each JSON resolves here)
├── SUNRGBD/...
└── ...
```

### 2. Run

```bash
bash scripts/v1_5/eval/cotdet3d.sh KITTI@all@gt /path/to/checkpoint
```

The script splits the first arg as `<DATASET>@<MODE>@<ORACLE_2D>`, runs distributed
inference (stage 1, `llava/eval/model_cotdet3d.py`) and then scoring via
`Omni3DEvaluationHelper` (stage 2, `llava/eval/eval_ovmono3d.py`). Results land in
`runs/eval/<MODEL_NAME>/cotdet3d_fixed/gt_all/`.

Per-image visualizations are written to
`runs/eval/<MODEL_NAME>/cotdet3d_fixed/gt_all/visualize/<DATASET>/<image_id>.jpg`
(three-panel: 2D boxes on the raw image, 3D cuboids rendered back into the image,
top-down view). Example from the KITTI run:

![Example evaluation visualization](assets/4948.jpg)

## Citation

```bibtex
@inproceedings{gr3d,
  title={Grounded 3D-Aware Spatial Vision-Language Modeling},
  author={Cheng, An-Chieh and Fu, Yang and Ji, Yatai and Zhu, Ligeng and Zhan, Guanqi and Zhang, Zhuoyang and Yang, Zhaojing and Han, Song and Lu, Yao and Molchanov, Pavlo and Murali, Vidya Nariyambut and Kautz, Jan and Wang, Xiaolong and Yin, Hongxu and Liu, Sifei},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2026}
}

@inproceedings{cheng2026sr3d,
  title={3D Aware Region Prompted Vision Language Model},
  author={An-Chieh Cheng and Yang Fu and Yukang Chen and Zhijian Liu and Xiaolong Li and Subhashree Radhakrishnan and Song Han and Yao Lu and Jan Kautz and Pavlo Molchanov and Hongxu Yin and Xiaolong Wang and Sifei Liu},
  booktitle={International Conference on Learning Representations},
  year={2026},
}

@inproceedings{cheng2024spatialrgpt,
  title={SpatialRGPT: Grounded Spatial Reasoning in Vision-Language Models},
  author={Cheng, An-Chieh and Yin, Hongxu and Fu, Yang and Guo, Qiushan and Yang, Ruihan and Kautz, Jan and Wang, Xiaolong and Liu, Sifei},
  booktitle={NeurIPS},
  year={2024}
}
```

## Acknowledgements

This project is built upon several great open-source efforts:

- [NVILA](https://github.com/NVlabs/VILA) — model architecture and training scaffolding
- [Omni3D](https://github.com/facebookresearch/omni3d) — 3D detection benchmark, annotations, and Cube R-CNN evaluator
- [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) — region-prompt input convention ([0, 1000] normalized bbox)
- [VST](https://github.com/Yangr116/VST) — region-token VLM design
- [OVMono3D](https://uva-computer-vision-lab.github.io/ovmono3d/) — open-vocabulary 3D detection eval setup
- [DetAny3D](https://github.com/OpenDriveLab/DetAny3D) — promptable 3D detection priors
