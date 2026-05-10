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

## Omni3D 3D Detection Evaluation

The `cotdet3d_*@all@gt` evaluation tasks reproduce 3D detection metrics on the
Omni3D test splits (KITTI, SUN RGB-D, ARKitScenes, Objectron, nuScenes, Hypersim).

### 1. Install evaluation dependencies

`bash environment_setup.sh gr3d` already installs everything needed for the eval
path: the vendored `3rd_party/cubercnn/` plus PyTorch3D and Detectron2 (built
from source against the pinned `torch==2.3.0+cu121`).

### 2. Point at your Omni3D data

Either set the env var:

```bash
export OMNI3D_DATA_ROOT=/path/to/your/omni3d_data
```

…or edit the default in `configs/eval/omni3d.yaml`. The expected layout is:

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

### 3. Run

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
