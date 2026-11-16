# 🌟 LangSplat: End-to-End Custom Scene Reproduction

> **Reproduced by**: Guang Yang  
> **Target paper**: *[CVPR 2024 Highlight] LangSplat: 3D Language Gaussian Splatting* (Minghan Qin, Wanhua Li, et al.)  
> **Verified GPU**: NVIDIA GeForce RTX 3090  
> **Source footage**: Smartphone video of a dense tabletop scene  
> **Evidence note**: Hardware and output figures below are taken from [`metrics/experiment_audit.json`](metrics/experiment_audit.json); artifact timestamps and stage records are taken from [`metrics/cloud_forensic_timeline.json`](metrics/cloud_forensic_timeline.json). These JSON files do not establish total cloud cost, full machine uptime, per-stage GPU/RAM usage, or image-quality scores.  
> 🌐 **Interactive Viewer**: Launch [`index.html`](index.html) in any browser for an interactive, side-by-side square grounding explorer.


This directory contains the reproduction materials, audit records, and open-vocabulary 3D querying results from a custom smartphone-captured scene.

---

## 📸 Visual Showcase & 3D Object Localization

The images below show the scene and example language-query results included in this repository. They are presented as qualitative results; the two metrics JSON files do not provide quantitative localization accuracy or confidence scores.

### 1. Scene Overview & Original Frame

| Original captured frame (desk setup) |
| :---: |
| <img src="results/00_original.png" width="480px" alt="Original Scene"/> |
| *The scene includes a toy duck, roast duck, frog, peanuts, red panda doll, kebab plush, chili plush, and boba tea.* |

---

### 2. Multi-Object Query Gallery

| Query: `a toy duck` | Query: `a roast duck food` | Query: `a red panda plush toy doll` |
| :---: | :---: | :---: |
| <img src="results/01_a_toy_duck.png" width="280px"/> | <img src="results/02_a_roast_duck_food.png" width="280px"/> | <img src="results/05_a_red_panda_plush_toy_doll.png" width="280px"/> |
| Toy duck query result | Roast duck query result | Red panda query result |

| Query: `a green frog toy` | Query: `peanuts` | Query: `a plastic bubble milk tea model` |
| :---: | :---: | :---: |
| <img src="results/03_a_green_frog_toy.png" width="280px"/> | <img src="results/04_peanuts.png" width="280px"/> | <img src="results/08_a_plastic_bubble_milk_tea_model.png" width="280px"/> |
| Frog query result | Peanuts query result | Boba tea query result |

| Query: `a chinese Kebab plush toy` | Query: `a red chili pepper plush toy` |
| :---: | :---: |
| <img src="results/06_a_chinese_Kebab_plush_toy.png" width="280px"/> | <img src="results/07_a_red_chili_pepper_plush_toy.png" width="280px"/> |
| Kebab plush query result | Chili plush query result |

---

### 3. Coarse- and Fine-Grained Query Examples

| Coarse query: `duck` | Fine query: `a toy duck` | Fine query: `a roast duck food` |
| :---: | :---: | :---: |
| <img src="results/09_duck.png" width="280px"/> | <img src="results/01_a_toy_duck.png" width="280px"/> | <img src="results/02_a_roast_duck_food.png" width="280px"/> |
| Duck query result | Toy duck query result | Roast duck query result |

| Coarse query: `chili` | More specific query: `red chili` | Fine query: `a red chili pepper plush toy` |
| :---: | :---: | :---: |
| <img src="results/11_chili.png" width="280px"/> | <img src="results/12_red_chili.png" width="280px"/> | <img src="results/07_a_red_chili_pepper_plush_toy.png" width="280px"/> |
| Chili query result | Red chili query result | Chili plush query result |

---

## 📊 Audited Metrics & Timestamp Evidence

### Values recorded in `experiment_audit.json`

| Metric | Recorded value |
| :--- | :--- |
| GPU | NVIDIA GeForce RTX 3090 |
| VRAM | 23.56 GB |
| CUDA version | 11.8 |
| PyTorch version | `2.0.0+cu118` |
| Dataset image count | 168 |
| Image dimensions (field labeled `WxH`) | `900 x 1600` |
| Trained 3DGS point count | 615,250 |
| Point-cloud checkpoint | `point_cloud/iteration_30000/point_cloud.ply` |

### Timing evidence in `cloud_forensic_timeline.json`

| Stage/artifact record | Recorded evidence | Interpretation |
| :--- | :--- | :--- |
| Video frame extraction | 168 files; 6.5 seconds between first and last file timestamps | File-timestamp span, not necessarily process runtime |
| COLMAP SfM | 2026-11-16 03:36:57–04:16:28; 39.51 minutes recorded | Stage duration explicitly recorded in the JSON |
| RGB 3DGS | Checkpoint timestamp: 2026-11-16 04:40:29 | No training start time or duration is recorded |
| SAM/CLIP distillation artifacts | 168 files; 1.0-second timestamp span | Artifact timestamp span; not a reliable measure of compute duration |
| Autoencoder 3D projection artifacts | 168 files; 0-second timestamp span | Artifact timestamp span; not a reliable measure of compute duration |
| LangSplat rendering artifacts | 168 files; 45.4-second timestamp span | Recorded timestamp span for the artifact set |
| Overall observed artifact span | 2026-11-16 02:05:03 (first extracted frame) to 06:24:54 (last rendering artifact): about 4 h 19 min 51 sec | Span between these recorded file timestamps; not verified machine uptime or active compute time |

The JSON evidence does **not** contain the initial SfM point count, PSNR, L1 loss, per-stage GPU or RAM peaks, total GPU compute time, billed machine uptime, or experiment cost. Those figures are therefore not reported here as verified metrics.

---

## 📂 Directory Structure

```text
custom_scene_reproduction/
├── README.md
├── LangSplat_Reproduction.ipynb
├── TECHNICAL_REPORT.md
├── metrics/
│   ├── experiment_audit.json
│   └── cloud_forensic_timeline.json
└── results/
    ├── 00_original.png
    ├── 01_a_toy_duck.png
    ├── 02_a_roast_duck_food.png
    ├── 03_a_green_frog_toy.png
    ├── 04_peanuts.png
    ├── 05_a_red_panda_plush_toy_doll.png
    ├── 06_a_chinese_Kebab_plush_toy.png
    ├── 07_a_red_chili_pepper_plush_toy.png
    ├── 08_a_plastic_bubble_milk_tea_model.png
    ├── 09_duck.png
    ├── 10_frog.png
    ├── 11_chili.png
    └── 12_red_chili.png
```

---

## 🚀 How to Run the Reproduction Notebook

Open [`LangSplat_Reproduction.ipynb`](LangSplat_Reproduction.ipynb) in JupyterLab, VS Code, or Google Colab. Review the notebook's environment and data-path settings before running it; hardware availability and dependency versions may differ from the audited run.
