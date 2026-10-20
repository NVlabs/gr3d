# Grounded 3D-Aware Spatial Vision-Language Modeling (CVPR'26)
[![website](https://img.shields.io/badge/website-6DE1D2?style=for-the-badge&logo=safari&labelColor=555555)](https://www.anjiecheng.me/gr3d)
[![Arxiv](https://img.shields.io/badge/Arxiv-F75A5A?style=for-the-badge&logo=arxiv&labelColor=555555)]()
[![Huggingface](https://img.shields.io/badge/Huggingface-FFD63A?style=for-the-badge&logo=huggingface&labelColor=555555)]()
<!-- [![License](https://img.shields.io/badge/-Apache%202.0-6de198?style=for-the-badge&logo=apache&labelColor=555555)](https://opensource.org/licenses/Apache-2.0) -->

<div align="center">
  <video src="https://www.anjiecheng.me/assets/GR3D/teaser_1.mp4" autoplay loop muted playsinline width="900"></video>
</div>

## Method

<div align="center">
  <img src="assets/method.png" alt="GR3D method overview" width="900">
</div>

GR3D builds on Region-VLMs by adding streaming region insertion for visual
Chain-of-Thought reasoning. During CoT, the model repeatedly predicts a region,
extracts its visual embedding, and reinserts a region token into the text
sequence, enabling step-by-step spatial reasoning with dynamically refreshed
visual cues.

## Installation
Creates a conda env named `ENV` with everything needed for both the demo and
the Omni3D evaluation: torch 2.3.0 + cu121, flash-attn, the vendored
`3rd_party/cubercnn/`, plus PyTorch3D / Detectron2 built from source.
```bash
./environment_setup.sh ENV
```

## Quick Demo

`demo/detect3d.py` runs the model on a single image with user-supplied
intrinsics. Defaults: `--image demo/demo_image.jpg`,
`--K "[[529.5,0,365],[0,529.5,265],[0,0,1]]"`.
Outputs land in `demo/out/visualize/<mode>/<image_id>.jpg`.

| Mode | Input | Behavior | Example |
| --- | --- | --- | --- |
| **`detect`** | `--query <category>` | Open-set 3D detection: streams paired 2D / 3D boxes for every instance of the category. | `python demo/detect3d.py --model-path /path/to/gr3d-8b-det3d detect --query chair` |
| **`region`** | `--bbox x1,y1,x2,y2` in normalized **[0, 1000]** (Qwen-VL convention) | Region-prompted: returns the 3D box of whatever is inside the bbox; the category is inferred. | `python demo/detect3d.py --model-path /path/to/gr3d-8b-det3d region --bbox 336,255,507,509` |

Visualization is a 3-panel image (2D boxes / 3D cuboids re-rendered / top-down view):

<table>
<tr>
  <td width="50%" align="center"><b>detect</b> — <code>--query chair</code></td>
  <td width="50%" align="center"><b>region</b> — <code>--bbox 336,255,507,509</code> (backpack)</td>
</tr>
<tr>
  <td width="50%"><img src="assets/demo_detect_chair.jpg" alt="detect mode example" width="100%"></td>
  <td width="50%"><img src="assets/demo_region_backpack.jpg" alt="region mode example" width="100%"></td>
</tr>
</table>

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

…or by editing the default in `scripts/v1_5/eval/omni3d.yaml`. The expected layout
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

KITTI image `002479.png`, with GR3D prediction overlays and a top-down visualization.
Credit: Andreas Geiger, Philip Lenz, Christoph Stiller, and Raquel Urtasun / the KITTI project.
This visualization is licensed separately under
[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/), for noncommercial use.
See [KITTI's source terms](https://www.cvlibs.net/datasets/kitti/) and [image notices](IMAGE_NOTICES.md).

### Reference numbers

| Dataset     |   AP3D | AP3D@15 | AP3D@25 | AP3D@50 |   AR3D |
| ----------- | -----: | ------: | ------: | ------: | -----: |
| KITTI       | 15.188 |  22.768 |  14.969 |   3.834 | 36.162 |
| SUNRGBD     | 32.218 |  44.526 |  34.073 |  10.052 | 43.118 |
| ARKitScenes | 51.427 |  65.909 |  55.890 |  24.487 | 64.774 |
| Objectron   | 54.504 |  72.545 |  60.015 |  22.339 | 69.127 |
| nuScenes    | 17.294 |  24.229 |  17.185 |   5.959 | 32.002 |
| Hypersim    | 11.205 |  17.108 |  11.975 |   1.559 | 18.240 |
| **Overall** | **26.06** | **36.07** | **27.68** | **9.11** | **37.38** |

## Citation

```bibtex
@inproceedings{cheng2026gr3d,
  title={Grounded 3D-Aware Spatial Vision-Language Modeling},
  author={Cheng, An-Chieh and Fu, Yang and Ji, Yatai and Zhu, Ligeng and Zhan, Guanqi and Zhang, Zhuoyang and Yang, Zhaojing and Han, Song and Lu, Yao and Molchanov, Pavlo and Murali, Vidya Nariyambut and Kautz, Jan and Wang, Xiaolong and Yin, Hongxu and Liu, Sifei},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2026}
}

@inproceedings{cheng2026sr3d,
  title={3D Aware Region Prompted Vision Language Model},
  author={Cheng, An-Chieh and Fu, Yang and Chen, Yukang and Liu, Zhijian and Li, Xiaolong and Radhakrishnan, Subhashree and Han, Song and Lu, Yao and Kautz, Jan and Molchanov, Pavlo and Yin, Hongxu and Wang, Xiaolong and Liu, Sifei},
  booktitle={International Conference on Learning Representations},
  year={2026}
}

@inproceedings{cheng2024spatialrgpt,
  title={SpatialRGPT: Grounded Spatial Reasoning in Vision-Language Models},
  author={Cheng, An-Chieh and Yin, Hongxu and Fu, Yang and Guo, Qiushan and Yang, Ruihan and Kautz, Jan and Wang, Xiaolong and Liu, Sifei},
  booktitle={Advances in Neural Information Processing Systems},
  year={2024}
}
```

## Contributing

This project is not allowing contributions at this time.

## License

GR3D source code is released under the [Apache License 2.0](LICENSE). Per-component
third-party notices and license texts are provided in
[third_party_dependency.LICENSE](third_party_dependency.LICENSE).

Example photographs retain their original dataset terms. Their sources,
attributions, and modifications are documented in [IMAGE_NOTICES.md](IMAGE_NOTICES.md).

## Acknowledgements

This project is built upon several great open-source efforts. Its primary
basis is [SR-3D](https://github.com/AnjieCheng/SR-3D), which is itself
derived from [NVILA](https://github.com/NVlabs/VILA); the GR3D model
weights are directly loadable by SR-3D. Other projects whose code or
ideas are incorporated include:
[Omni3D](https://github.com/facebookresearch/omni3d),
[OVMono3D](https://uva-computer-vision-lab.github.io/ovmono3d/),
[EmbodiedScan](https://github.com/OpenRobotLab/EmbodiedScan),
[Qwen3-VL](https://github.com/QwenLM/Qwen3-VL),
[VST](https://github.com/Yangr116/VST), and
[DetAny3D](https://github.com/OpenDriveLab/DetAny3D).
