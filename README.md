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

The JSON evidence does **not** contain the initial SfM point count, per-stage GPU or RAM peaks, total billed machine uptime, or experiment cost. For binary-extracted TensorBoard training curves and step durations, refer to [`metrics/tfevents_verified_metrics.json`](metrics/tfevents_verified_metrics.json) (recording **11.15 min** for base 3DGS to reach **29.92 dB PSNR**, **18.53 min** for 100-epoch autoencoder training, and **12.41 min** for 30k LangSplat feature field training).

---

## 🔄 Automated SOP Pipeline for New Scenes

For evaluating new scenes, this repository includes an end-to-end automated Standard Operating Procedure (SOP) with automated benchmarking and markdown report generation.

### Pipeline Architecture

```mermaid
flowchart TD
    A[New Phone Video .mov] -->|Step 1: 2 FPS + 1600p| B[Extracted & Resized Frames]
    B -->|Step 2: Headless 4-thread| C[COLMAP SfM Sparse Points & Poses]
    C -->|Step 3: 30k Iters + CUDA Patch| D[Base RGB 3DGS Model]
    B -->|Step 4: ViT-H + ViT-B-16| E[SAM & OpenCLIP 512D Features]
    E -->|Step 5: 100 Epochs| F[Autoencoder 3D Projected Features]
    D & F -->|Step 6: 30k Iters| G[LangSplat 3D Language Gaussians]
    G -->|Step 7| H[Multi-View Novel Rendering]
    H -->|Step 8: Relevancy Scoring| I[Open-Vocabulary 3D Query Heatmaps]
    G & I -->|Auto-Generated| J[experiment_report.md & benchmark_summary.json]
```

### Two Ways to Run:

#### Option A: One-Click CLI Benchmark Profiler (`auto_pipeline.py`)
Run the entire 8-stage pipeline from a single terminal command. It automatically instruments elapsed time, peak GPU VRAM, stdout logs, and generates `{scene}_experiment_report.md` upon completion:
```bash
python auto_pipeline.py \
  --video /path/to/video.mov \
  --scene my_new_scene \
  --work_dir /root/autodl-tmp \
  --fps 2 \
  --max_dim 1600
```
*(Tip: append `--dry_run` to test argument validation and logging paths without launching heavy CUDA compute.)*

#### Option B: Step-by-Step Interactive Notebook (`New_Scene_Automated_Pipeline.ipynb`)
Open [`New_Scene_Automated_Pipeline.ipynb`](New_Scene_Automated_Pipeline.ipynb) to inspect intermediate outputs, check point clouds after each step, and visualize the auto-generated markdown report directly inside Jupyter.

---

## 📂 Directory Structure

```text
custom_scene_reproduction/
├── README.md
├── index.html                           # Side-by-side square query visualizer
├── auto_pipeline.py                     # One-click CLI pipeline & profiling harness
├── New_Scene_Automated_Pipeline.ipynb   # Interactive pipeline notebook with embedded flowchart
├── LangSplat_Reproduction.ipynb         # Historical execution notebook for current scene
├── TECHNICAL_REPORT.md                  # Comprehensive 9-challenge engineering troubleshooting report
├── metrics/
│   ├── experiment_audit.json            # Hardware specs and checkpoint point counts
│   ├── cloud_forensic_timeline.json     # Filesystem timestamp forensics
│   └── tfevents_verified_metrics.json   # TensorBoard binary protobuf verified metrics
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
