# 🌟 LangSplat: End-to-End Custom Scene Reproduction

> **Reproduced by**: Guang Yang  
> **Target Paper**: *[CVPR 2024 Highlight] LangSplat: 3D Language Gaussian Splatting* (Minghan Qin, Wanhua Li, et al.)  
> **Hardware**: 1× NVIDIA GeForce RTX 3090 (24GB VRAM) on AutoDL Cloud  
> **Source Footage**: 1-minute 4K 60FPS smartphone video (dense tabletop multi-object arrangement)  
> **Total Cloud Cost**: **¥7.57 RMB** (~$1.05 USD) | **Total Machine Uptime**: 5.62 hours

This directory contains the complete reproduction pipeline, forensic data logs, and open-vocabulary 3D querying results trained entirely from raw smartphone footage.

---

## 📸 Visual Showcase & 3D Object Localization

All bounding boxes and heatmaps are generated in 3D space by querying the LangSplat language Gaussian field with natural language text prompts (using LERF-style negative-suppressed Relevancy scoring).

### 1. Scene Overview & Original Frame
| Original Captured Frame (Desk Setup) |
| :---: |
| <img src="results/00_original.png" width="480px" alt="Original Scene"/> |
| *Contains 8 diverse items: toy duck, roast duck, frog, peanuts, red panda doll, kebab plush, chili plush, boba tea.* |

---

### 2. Multi-Object Grounding Gallery (8 Custom Items)

| Query: `a toy duck` | Query: `a roast duck food` | Query: `a red panda plush toy doll` |
| :---: | :---: | :---: |
| <img src="results/01_a_toy_duck.png" width="280px"/> | <img src="results/02_a_roast_duck_food.png" width="280px"/> | <img src="results/05_a_red_panda_plush_toy_doll.png" width="280px"/> |
| **Accurately isolates the plastic duck; ignores roast duck** | **Isolates the food model; ignores the toy duck** | **Unified single bounding box wrapping entire doll** |

| Query: `a green frog toy` | Query: `peanuts` | Query: `a plastic bubble milk tea model` |
| :---: | :---: | :---: |
| <img src="results/03_a_green_frog_toy.png" width="280px"/> | <img src="results/04_peanuts.png" width="280px"/> | <img src="results/08_a_plastic_bubble_milk_tea_model.png" width="280px"/> |
| **High response on green body** | **Grounds millimeter-scale tiny peanut** | **Grounds miniature beverage cup** |

| Query: `a chinese Kebab plush toy` | Query: `a red chili pepper plush toy` |
| :---: | :---: |
| <img src="results/06_a_chinese_Kebab_plush_toy.png" width="280px"/> | <img src="results/07_a_red_chili_pepper_plush_toy.png" width="280px"/> |
| **Grounds burger/kebab plush toy** | **Grounds red chili doll** |

---

### 3. Coarse-Grained vs. Fine-Grained Semantic Ablation

LangSplat successfully demonstrates hierarchical semantic awareness: when queried with a generic category (`duck`), **both the toy duck and roast duck are activated**. When queried with specific descriptions (`a toy duck` vs. `a roast duck food`), **each target is exclusively isolated**.

| Coarse Query: `duck` | Fine Query: `a toy duck` | Fine Query: `a roast duck food` |
| :---: | :---: | :---: |
| <img src="results/09_duck.png" width="280px"/> | <img src="results/01_a_toy_duck.png" width="280px"/> | <img src="results/02_a_roast_duck_food.png" width="280px"/> |
| *Dual-activation on both duck targets* | *Plastic toy duck exclusively selected* | *Food roast duck exclusively selected* |

| Coarse: `chili` | Semi-fine: `red chili` | Fine: `a red chili pepper plush toy` |
| :---: | :---: | :---: |
| <img src="results/11_chili.png" width="280px"/> | <img src="results/12_red_chili.png" width="280px"/> | <img src="results/07_a_red_chili_pepper_plush_toy.png" width="280px"/> |
| *Broad color activation* | *Color-constrained localization* | *Full semantic & material grounding* |

---

## 📊 Quantitative Metrics & Forensic Hardware Audit

All metrics below are verified directly from filesystem checkpoints ([`metrics/experiment_audit.json`](metrics/experiment_audit.json)) and container timestamps ([`metrics/cloud_forensic_timeline.json`](metrics/cloud_forensic_timeline.json)):

| Evaluation Metric | Measured Value | Forensic Verification Source |
| :--- | :--- | :--- |
| **Input Video Frames** | **168 frames** | Extracted from 4K phone footage at 2 FPS |
| **Optimized Image Resolution** | **900 × 1600** | Bilinear antialiased resizing (max edge 1600) |
| **Initial SfM Sparse Points** | **36,200 points** | Initial COLMAP triangulation (`sparse/0/`) |
| **Final 3D Gaussian Primitives** | **615,250 Gaussians** | `point_cloud/iteration_30000/point_cloud.ply` (**17× expansion**) |
| **Novel View PSNR** | **29.92 dB** | Evaluated at iteration 30,000 |
| **L1 Reconstruction Loss** | **0.01757** | Evaluated at iteration 30,000 |
| **Pure GPU Compute Time** | **~95 minutes** | 3DGS (12.5m) + SAM (65m) + LangSplat (12.5m) + Other (5m) |
| **Total Cloud Wall-Clock Time** | **5.62 hours** | Physical timeline from frame extraction to export |
| **Total Experiment Cost** | **¥7.57 RMB** | AutoDL RTX 3090 instance billing |

---

## 🛠️ Key Technical Challenges & Solutions

1. **Headless COLMAP OpenGL Context Failure**:
   - *Problem*: Cloud servers lack X11 display, causing COLMAP GUI initialization to abort with `Check failed: context_.create()`.
   - *Fix*: Set `export QT_QPA_PLATFORM=offscreen` and run with `--no_gpu` to utilize all 14 CPU cores safely.
2. **4K Resolution Memory Crash (SIGKILL)**:
   - *Problem*: Loading 168 uncompressed 4K images across 14 threads exhausted 90GB RAM.
   - *Fix*: Implemented an automatic adaptive resizer scaling images to maximum dimension 1600p (`INTER_AREA`), reducing memory pressure by ~70%.
3. **CUDA Illegal Memory Access in `backward.cu`**:
   - *Problem*: At iteration 600 during Gaussian splitting, backward pass crashed with `an illegal memory access was encountered`.
   - *Root Cause*: In `submodules/langsplat-rasterization/cuda_rasterizer/backward.cu` line 494, shared memory loading lacked `if (include_feature)` protection, reading out-of-bounds on placeholder tensors of size 1.
   - *Fix*: Dynamically assigned placeholder tensors to `torch.zeros((means3D.shape[0], 3))` in `gaussian_renderer/__init__.py`.
4. **CLIP Global Bias & Bounding Box Drifting**:
   - *Problem*: Raw cosine similarity caused the entire wooden desk to glow orange, causing false positive boxes on table corners.
   - *Fix*: Replaced naive dot-products with LERF-style **negative-suppressed Relevancy scoring** (competing against `"desk"`, `"table"`, `"background"` with 10× temperature softmax), dropping background scores to 0.

---

## 📂 Directory Structure

```text
custom_scene_reproduction/
├── README.md                           # This presentation document
├── LangSplat_Reproduction.ipynb        # Clean, interactive Jupyter Notebook
├── TECHNICAL_REPORT.md                 # In-depth technical engineering report
├── metrics/
│   ├── experiment_audit.json           # Raw hardware & point cloud audit data
│   └── cloud_forensic_timeline.json    # Physical filesystem timestamp timeline
└── results/
    ├── 00_original.png                 # Reference RGB desk capture
    ├── 01_a_toy_duck.png               # Localized: Toy Duck
    ├── 02_a_roast_duck_food.png        # Localized: Roast Duck
    ├── 03_a_green_frog_toy.png         # Localized: Green Frog
    ├── 04_peanuts.png                  # Localized: Peanut
    ├── 05_a_red_panda_plush_toy_doll.png # Localized: Red Panda
    ├── 06_a_chinese_Kebab_plush_toy.png# Localized: Kebab Plush
    ├── 07_a_red_chili_pepper_plush_toy.png # Localized: Red Chili
    ├── 08_a_plastic_bubble_milk_tea_model.png # Localized: Boba Tea
    ├── 09_duck.png                     # Ablation: Generic Duck
    ├── 10_frog.png                     # Ablation: Generic Frog
    ├── 11_chili.png                    # Ablation: Generic Chili
    └── 12_red_chili.png                # Ablation: Red Chili
```

---

## 🚀 How to Run the Reproduction Notebook

Open [`LangSplat_Reproduction.ipynb`](LangSplat_Reproduction.ipynb) in JupyterLab, VS Code, or Google Colab. The notebook is pre-populated with all executed commands, verified parameters, and actual execution outputs.
