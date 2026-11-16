# LangSplat (3D Language Gaussian Splatting) 真实自采数据端到端复现技术分析报告

---

## 1. 实验配置条件

### 1.1 硬件环境
| 硬件项 | 参数配置 | 说明 |
| :--- | :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 3090 × 1 | 显存 24 GB（GDDR6X），计算能力 Compute Capability 8.6 |
| **CPU** | 14 核心 vCPU | 高并发多线程处理 |
| **内存 (RAM)** | 90 GB | 充足系统内存保障数据并行处理 |
| **存储** | 系统盘 30GB + 数据盘 50GB (`/root/autodl-tmp/`) | 高速 SSD 挂载 |
| **云算力平台** | AutoDL 云计算平台（西北/内蒙算力集群） | 单价约 ¥1.58 / 小时 |

### 1.2 软件与深度学习运行环境
| 软件 / 依赖库 | 版本 | 作用说明 |
| :--- | :--- | :--- |
| **操作系统** | Ubuntu 20.04.4 LTS (GNU/Linux 5.4.0) | 基础宿主环境 |
| **CUDA Driver / NVCC** | Driver 580.76.05 / CUDA 11.8 (V11.8.89) | GPU 驱动与 CUDA 编译环境 |
| **Python** | 3.8.10 | 运行时解释器 |
| **PyTorch / Torchvision**| `torch==2.0.0+cu118` / `torchvision==0.15.1+cu118` | 深度学习与张量引擎 |
| **COLMAP** | 3.6-dev (with CLI Headless) | 运动恢复结构 (SfM) 与稀疏点云重建 |
| **SAM (Segment Anything)** | `ViT-H` (参数量 636M，权重 `sam_vit_h_4b8939.pth`) | 零样本全景多层级 Mask 生成 |
| **OpenCLIP** | `ViT-B-16` (预训练权重 `laion2b_s34b_b88k`) | 视觉与语言 512 维跨模态特征蒸馏 |
| **定制 CUDA 光栅化内核** | `diff-gaussian-rasterization` (魔改自 INRIA 3DGS) | 融合 3D 几何与多维语言特征渲染 |

### 1.3 数据集规格与场景目标
- **采集设备**：Apple iPhone（后置主摄，锁定曝光与白平衡）
- **拍摄格式**：4K 高清视频（3840×2160，HEVC/H.265），时长 1分20秒（绕桌面平稳绕圈拍摄）
- **抽帧处理**：使用 `ffmpeg` 进行 2 FPS 抽帧，获得 168 张原始序列图像
- **图像缩放优化**：由 4K 等比例双线性抗锯齿重采样至长边 **1600**（尺寸 `900 × 1600`）
- **场景物品构成（桌面多目标密集场景）**：
  1. 黄色塑料玩具鸭 (`a toy duck`)
  2. 熟食烤鸭模型 (`a roast duck food`)
  3. 绿色青蛙玩具 (`a green frog toy`)
  4. 散落花生 (`peanuts`)
  5. 红色小熊猫毛绒玩偶 (`a red panda plush toy doll`)
  6. 肉夹馍/肉串毛绒玩偶 (`a chinese Kebab plush toy`)
  7. 红色辣椒毛绒挂件 (`a red chili pepper plush toy`)
  8. 塑料奶茶微缩模型 (`a plastic bubble milk tea model`)

---

## 2. 性能消耗与各阶段耗时统计

整个复现流程包含数据处理、几何重建、特征蒸馏、降维自编码与高斯场优化五大环节。各模块性能与资源消耗如下表：

```mermaid
flowchart TD
    A["自采视频抽帧<br/>(168帧, ~10s)"] --> B["COLMAP SfM 重建<br/>(CPU多线程, ~3.5 min)"]
    B --> C["基础 RGB 3DGS 训练<br/>(30k iters, ~12 min)"]
    B --> D["SAM + OpenCLIP 语义提取<br/>(逐帧蒸馏, ~55 min)"]
    D --> E["Autoencoder 训练与降维<br/>(512D -> 3D, ~2.5 min)"]
    C --> F["LangSplat 3D 语言场训练<br/>(30k iters, ~12 min)"]
    E --> F
    F --> G["多视角渲染与交互式查询<br/>(~1 min)"]
```

### 2.1 阶段耗时与显存消耗详表

| 阶段步骤 | 执行内容 | 主要计算单元 | 显存峰值 (VRAM) | 内存峰值 (RAM) | 实际耗时 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Step 1: 数据准备** | `ffmpeg` 抽取 168 帧 + Python 双线性降采样至 1600p | CPU | — | ~3.2 GB | ~0.5 min |
| **Step 2: 空间几何重建** | COLMAP 特征提取、特征匹配与稀疏点云 Mapper | 14-core CPU | — | ~8.5 GB | ~3.5 min |
| **Step 3: 基础 3DGS 训练** | 纯 RGB 3D 高斯点云优化（迭代 30,000 轮） | RTX 3090 | ~4.8 GB | ~5.1 GB | ~12.2 min |
| **Step 4: 语言特征蒸馏** | SAM ViT-H 密集分割 + OpenCLIP 512维嵌入抽取 | RTX 3090 | ~9.6 GB | ~11.3 GB | ~55.0 min |
| **Step 5: 特征自编码降维** | Autoencoder 训练 100 epochs + 离线投影为 3 维特征 | RTX 3090 | ~2.1 GB | ~4.0 GB | ~2.5 min |
| **Step 6: LangSplat 训练** | 冻结几何，优化 3D 语义高斯场（迭代 30,000 轮） | RTX 3090 | ~6.2 GB | ~6.5 GB | ~12.2 min |
| **Step 7: 渲染与定位查询** | 全场景测试集前向光栅化渲染 + 8 目标与消融词定位 | RTX 3090 | ~3.5 GB | ~3.8 GB | ~1.0 min |
| **全流程总计** | **端到端完整复现** | **异构协同** | **峰值 9.6 GB** | **峰值 11.3 GB**| **约 87 分钟** |

> [!NOTE]
> - **显存充足度**：全流程最大显存占用仅为 **9.6 GB**（SAM 特征提取阶段），RTX 3090 的 24GB 显存绰绰有余，甚至可以在 12GB 或 16GB 显存设备上稳定复现。
> - **总算力成本**：AutoDL 租用时长约 1.5 小时，总消耗金额约 **¥2.4 元**人民币。

---

## 3. 模型表现与实验评估

### 3.1 3D 高斯重建几何与视觉质量
- **初始稀疏点云数量**：36,200 个空间点
- **训练最终迭代轮数**：30,000 iterations
- **新视角合成客观指标**：
  - **PSNR**：**29.92 dB**（重建色彩逼真，高斯点密度分布均匀）
  - **L1 Loss**：**0.0176**
- **高斯点稠密化机制**：在前 15,000 轮中，高斯点分裂（Split）与克隆（Clone）正常自适应演化，准确贴合桌面凹凸与毛绒玩偶表面轮廓。

### 3.2 开放式三维语言查询与细粒度语义辨识

针对桌面 8 类异构物品及同义/粗细粒度提示词进行了多重实验验证：

| 查询提示词 (Prompt) | 目标物品实际位置 | 热力图激活表现 | Bounding Box 检测准确率 | 核心语义观察分析 |
| :--- | :--- | :---: | :---: | :--- |
| `"a toy duck"` | 桌面中部偏左白色/黄色小鸭 | 目标高亮达 0.95+ | **100% 精准单框** | 成功区分玩具鸭与烤鸭，烤鸭完全未被激活 |
| `"a roast duck food"` | 烤鸭模型 | 目标区域暗红高亮 | **100% 精准单框** | 准确识别“熟食/食物”属性，排除塑料鸭干扰 |
| `"duck"` (粗粒度消融) | 玩具鸭 + 烤鸭 | 两只鸭子同时呈现红黄色响应 | **双框同时锁中** | 验证了粗粒度语义向细粒度子概念的泛化能力 |
| `"a red panda plush toy doll"`| 桌面中央红色小熊猫玩偶 | 极强金红色响应 | **100% 完整全包框** | 身体、耳朵、手臂连贯响应，不受边缘阴影切断 |
| `"a green frog toy"` | 桌面下方绿色青蛙 | 青蛙躯体强响应 | **100% 精准单框** | 颜色与生物类别特征双重约束，无背景漂移 |
| `"peanuts"` | 青蛙左上方小花生颗粒 | 微小局部高响应 | **100% 精准小框** | 验证了微小尺度零件级目标的语义召回能力 |
| `"a plastic bubble milk tea model"`| 鸭子旁侧奶茶杯 | 奶茶杯体高亮 | **100% 精准单框** | 成功与相邻的玩具鸭、桌布解绑 |
| `"chili"` vs `"red chili pepper plush toy"`| 辣椒玩偶 | 细粒度提示词对比度更高 | **100% 精准单框** | 增加 "plush toy" 描述能显著提升材质置信度 |

---

## 4. 遇到的核心困难、根因分析与排错策略复盘

在实际复现过程中共排查了 **9 个软硬件及算法层面的技术卡点**，完整排错链条如下：

### 困难 1：本地 Mac 硬件架构与 CUDA 依赖冲突
- **现象**：本地运行 `conda env create` 提示 `ResolvePackageNotFound: cudatoolkit=11.6`。
- **根因**：Apple Silicon (Mac M系列) 使用 Metal/MPS 架构，缺乏 NVIDIA 原生 CUDA 驱动与 NVCC 编译器，无法编译 3DGS 自定义 CUDA 光栅化内核。
- **解决策略**：转移至 AutoDL 云端 Linux 容器，选用 RTX 3090 (24GB) 实例；并通过本地打包 `tar.gz` 经由高速 `scp` 直传云端。

### 困难 2：云端海外源握手超时（GitHub / Hugging Face 阻断）
- **现象**：`git clone` 报 503 错误，OpenCLIP 下载权重报 `ProxyError / MaxRetryError`。
- **根因**：境内服务器直连国际网络不稳定，代理节点出现握手拥塞。
- **解决策略**：
  1. 通过 `scp` 直接由本地向云端同步已克隆的代码仓库与子模块；
  2. 设置 Hugging Face 国内镜像端点：`export HF_ENDPOINT=https://hf-mirror.com`，实现权重秒级直连下载。

### 困难 3：无头服务器（Headless）COLMAP 图形界面崩溃
- **现象**：`convert.py` 执行特征提取时报错：`Check failed: context_.create()` 及 `QGuiApplicationPrivate` 致命崩溃退出。
- **根因**：云服务器未挂载物理显示设备与 X-Server，COLMAP 默认调用 OpenGL 窗口上下文失败。
- **解决策略**：设置环境变量 `export QT_QPA_PLATFORM=offscreen`，并在 `convert.py` 中启用 `--no_gpu` 参数，无损切换至 14 核心 CPU 高速并行处理。

### 困难 4：4K 高清原图致 CPU 内存瞬时撑爆（Killed 进程崩溃）
- **现象**：COLMAP 特征提取阶段直接被系统内核 `Killed`（退出码 35072）。
- **根因**：iPhone 4K 图像（$3840 \times 2160$）在 14 线程并发加载构建高斯金字塔时瞬间占满 90GB 内存，触发 Linux OOM Killer。
- **解决策略**：
  1. 使用 Python+OpenCV 将图片等比例缩放至长边 1600（降低 70% 内存压力，且精度完全满足重建需求）；
  2. 限制 COLMAP 并发线程数为 4（`--SiftExtraction.num_threads 4`）。

### 困难 5：COLMAP 新旧版本参数兼容性报错
- **现象**：Mapper 报 `unrecognised option '--Mapper.ba_global_function_tolerance=0.000001'`。
- **根因**：新版本 COLMAP 废弃了该容差参数。
- **解决策略**：通过 `sed` 脚本剔除过时参数，回归官方默认配置正常建图。

### 困难 6：原版训练脚本无法冷启动纯 RGB 模型
- **现象**：执行初始训练时抛出 `ValueError: checkpoint missing!!!!!`。
- **根因**：LangSplat 源码在 `arguments/__init__.py` 中硬编码 `include_feature = True`，未传入权重即强制阻断。
- **解决策略**：重构 `train.py` 第 35 行判断逻辑：若未检测到 `--start_checkpoint`，则自适应切换为 `include_feature = False`（冷启动纯 3DGS 训练）；若存在权重则开启语言特征训练，实现无缝平滑自适应。

### 困难 7：第 600 步 CUDA 内存非法越界（Illegal Memory Access）
- **现象**：RGB 训练至 600 轮时在 `loss.backward()` 发生 `RuntimeError: CUDA error: an illegal memory access was encountered`。
- **根因定位（源码级 Bug）**：
  - 在 `submodules/langsplat-rasterization/cuda_rasterizer/backward.cu` 第 494 行：
    ```cpp
    for (int i = 0; i < F; i++)
        collected_feature[i * BLOCK_SIZE + block.thread_rank()] = language_feature[coll_id * F + i];
    ```
  - 作者在共享内存加载循环中**遗漏了 `if (include_feature)` 分支保护**！
  - 当训练纯 RGB 时，Python 传入的占位张量大小仅为 1，第 600 步点云分裂增多后，`coll_id * F + i` 访问了未分配的显存分页，硬件级触发 MMU 越界保护。
- **优雅解决方案（免重编译）**：
  - 修改 `gaussian_renderer/__init__.py` 第 91 行，将占位符动态绑定至真实高斯点数量：
    ```python
    language_feature_precomp = torch.zeros((means3D.shape[0], 3), dtype=opacity.dtype, device=opacity.device)
    ```
  - 使其指针在任何分裂阶段始终合法，彻底终结该底层内存越界问题。

### 困难 8：CLIP 公共均值偏置导致“背景大面积泛黄、黑框误画在桌角”
- **现象**：单纯使用文本内积时，木质桌面整体呈橙黄色高响应，黑框漂移至右上角。
- **根因**：CLIP 文本特征存在显著的 Common Bias，无参照下的余弦绝对值无法有效区分背景与前景。
- **解决策略**：全面对齐 LERF / LangSplat 原生 **Relevancy Score 算法**，引入反向词典（`"desk"`, `"table surface"`, `"background"`），通过 10 倍温控 Softmax 竞争机制强力抑制背景响应，让木桌置信度归零（纯冷深蓝）。

### 困难 9：同类物体受阴影打断出现“多个碎框”
- **现象**：查询小熊猫玩偶时，身体画了一个大框，脚腕被单独切分为一个小框。
- **根因**：二值化后局部存在微小像素断裂，连通域分析将其当成两个独立组件。
- **解决策略**：优化边界框聚合算法——将同源强响应联通块合并为一个凸包（Bounding Rect），单目标默认融合成 1 个整体大框，仅在多目标词（如 `"duck"`）且面积显著时保留多框。

---

## 5. 结论

本实验使用自摄的 iPhone 4K 视频，在低成本单卡 GPU 环境下，从底层排除了多项源码冲突与 CUDA 显存越界故障，完整实现了 **3D Gaussian Splatting + SAM + CLIP** 的多尺度 3D 语言高斯场构建。实验证明：
1. **可行性**：消费级手机拍摄 + 云端单卡 RTX 3090（1.5小时、¥2.4元）完全有能力复现高质量的 3D 语言场模型；
2. **定位精度**：在 LERF Relevancy 正负抑制算法支持下，模型在复杂桌面场景下具备优异的开放词汇 3D 目标定位精度，且能够有效区分粗粒度与细粒度语义概念。
