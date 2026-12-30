# GeoAI 遥感深度学习实战与全国 10240m 格网通用下载工具

本仓库记录基于开源框架 **[GeoAI (`geoai-py`)](https://opengeoai.org)** 与《GeoAI 与 Python》体系构建的遥感深度学习流程化代码，包含两大核心部分：

1. **通用多源遥感影像下载工具（不限于洪涝）**：基于全国 10240m 标准等积格网（`EPSG:6933`，10m 分辨率，`1024×1024` 像元），一键检索、预览并硬对齐下载 Sentinel-1、Sentinel-2、Landsat、DEM、WorldCover 及任意 STAC 数据集。
2. **SAR 洪涝语义分割端到端流程**：从影像在线查看与轨道核对、按格网裁剪下载、6 通道 SAR 特征构建、防空间泄漏划分、GPU 混合精度训练，到定量精度评估、洪涝矢量化与 Leafmap 交互分屏对比。

---

## 📁 仓库文件说明

| 文件 | 说明 |
| :--- | :--- |
| `national_grid_downloader.ipynb` | **全国 10240m 标准格网通用多源下载工具**（支持 `s1` / `s2` / `landsat` / `dem` / `worldcover` / `custom`，含地图选区预览、断点续传台账与下载结果叠图验收） |
| `geoai_sar_flood_workflow.ipynb` | **SAR 洪涝语义分割 6 阶段端到端完整流程 Notebook**（整合影像查看、下载、预处理、切块质检、训练、预测评估与分屏对比） |
| `ch05_interactive_mapping.ipynb` | 第 5 章 Leafmap 交互式地图实践（云端 S2 多景叠加、S1 轨道检查与本地灾前/灾后分屏拉帘对比） |
| `step00_image_download.py` | 分步脚本 0：按矢量格网（`grid.shp`）通过 Planetary Computer STAC 裁剪下载 Sentinel-1 RTC / Sentinel-2 L2A |
| `step01_prepare_sar_tiles.py` | 分步脚本 1：重投影对齐 6 通道 SAR 切片（`preVV, preVH, eventVV, eventVH, deltaVV, deltaVH`），体验 Lee 滤波与双极化指数 |
| `step02_validate_and_split.py` | 分步脚本 2：训练前自动质检（`validate_training_dataset`）、150m 缓冲区防空间泄漏划分与仅训练集波段归一化统计 |
| `step03_train_model.py` | 分步脚本 3：6 通道 SAR `UNet + ResNet34` 混合精度训练（`ignore_index=255`） |
| `step04_predict_eval_vector.py` | 分步脚本 4：验证集批量推理、混淆矩阵评估（OA / Kappa / IoU / F1）、洪涝区矢量化与面积统计 |
| `split_and_stats.json` | 空间划分下标与训练集 6 通道 SAR 归一化统计参数 |
| `GeoAI.pptx` | 组会汇报演示文稿 |

> 注：大体积遥感影像（`*.tif`）、矢量数据（`*.shp`/`*.geojson`）与模型权重（`*.pth`）已通过 `.gitignore` 过滤，不纳入 Git 仓库。

---

## 🛠️ 环境配置

推荐使用 **Python 3.12** 与支持 CUDA 的 PyTorch（以下以 CUDA 12.8 为例）：

```bash
# 1. 创建并激活 Conda 环境
conda create -n geoai312 python=3.12 pip -y
conda activate geoai312

# 2. 安装 GPU 版 PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. 安装 GeoAI 及常用可视化/下载依赖
pip install geoai-py

# 4. 验证环境与 GPU
geoai doctor
```

在 VS Code 中打开 `.ipynb` 文件后，点击右上角 **Select Kernel** 选择 `geoai312` 内核即可直接运行。

---

## 🚀 快速开始

### 场景 1：通用多源遥感影像标准下载（`national_grid_downloader.ipynb`）

1. 在第 1 节配置区修改：
   - `SENSOR`：选择 `"s1"` / `"s2"` / `"landsat"` / `"dem"` / `"worldcover"` / `"custom"`；
   - 区域 4 选 1：`COUNTY`（县名）/ `PROVINCE`（省名）/ `GRID_IDS`（格网编号）/ `AOI_PATH`（研究区矢量）；
   - `TIME_RANGE`、`MAX_CLOUD`、`MAX_GRIDS`（首次测试建议设 `2`，正式全下设为 `None`）。
2. 运行第 2～4 节，在地图上确认格网范围并查看可用轨道与日期；
3. 在第 5 节填入 `TARGET_GROUP`（S1 填具体轨道如 `"ASC_T40"`，其余保持 `"ALL"`）运行，即可按 **`EPSG:6933`、`10m`、`1024×1024`** 硬对齐下载入库，并自动生成 `download_manifest.csv` 台账。

### 场景 2：SAR 洪涝语义分割全流程（`geoai_sar_flood_workflow.ipynb`）

- 在第 0 节配置本地 SAR 影像与人工标签路径（编码约定：`0 = 洪涝`、`1 = 非洪涝`、`255 = 忽略/非目标区`）；
- 从上到下依次运行即可完成 **在线预览 → 下载 → 6 通道对齐 → 切块质检与空间划分 → GPU 训练 → 推理评估与矢量化**。

---

## 📊 基准实验结果（抚顺 24 景人工样本）

采用严格的**东西空间分块隔离**（12 景东片训练 / 12 景西片独立验证，150m 缓冲区，忽略 `255` 像元），6 通道 SAR `UNet + ResNet34`（30 Epochs，混合精度 AMP）基准结果如下：

| 指标 | 数值 |
| :--- | :---: |
| **Overall Accuracy (OA)** | **82.76%** |
| **Cohen's Kappa** | **0.4151** |
| **Mean F1** | **0.7004** |
| **Mean IoU** | **0.5745** |
| 洪涝 (`class=0`) Precision / Recall / F1 / IoU | `76.62%` / `37.68%` / `50.51%` / `33.79%` |
| 非洪涝 (`class=1`) Precision / Recall / F1 / IoU | `83.56%` / `96.50%` / `89.56%` / `81.10%` |

---

## 📚 参考资料

- GeoAI 官方仓库与文档：<https://github.com/opengeos/geoai> | <https://opengeoai.org>
- Wu, Q. (2026). *GeoAI with Python: A Practical Guide to Open-Source Geospatial AI*. <https://book.opengeoai.org>
