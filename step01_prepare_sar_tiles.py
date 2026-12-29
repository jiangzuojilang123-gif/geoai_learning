from pathlib import Path
import shutil
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
import geoai

# === 1. 路径配置 ===
SAR_SOURCE = Path(r"C:\Users\sdauz\Documents\ChatGPT\洪涝论文\SNIC_run\source.tif")
MASK_SRC_DIR = Path(r"D:\洪水语义分割\伪样本\验证样本\Fushun_24_manual_crop40\masks")

WORK_DIR = Path(r"D:\洪水语义分割\geoai_learning")
IMG_DIR = WORK_DIR / "dataset" / "images"
MSK_DIR = WORK_DIR / "dataset" / "masks"
SAR_DEMO_DIR = WORK_DIR / "sar_demo"

for d in (IMG_DIR, MSK_DIR, SAR_DEMO_DIR):
    d.mkdir(parents=True, exist_ok=True)

BAND_NAMES = ["preVV", "preVH", "eventVV", "eventVH", "deltaVV", "deltaVH"]

# === 2. 按 24 张人工标签网格，重投影裁剪 6 通道 SAR 切片 ===
mask_files = sorted(MASK_SRC_DIR.glob("*.tif"))
print(f"找到 {len(mask_files)} 张人工标签，开始对齐裁剪 SAR 影像...")

with rasterio.open(SAR_SOURCE) as sar_src:
    for msk_path in mask_files:
        with rasterio.open(msk_path) as msk_src:
            # 用 WarpedVRT 将 SAR (EPSG:6933) 实时对齐到当前 mask 的 CRS 和 256x256 网格
            with WarpedVRT(
                sar_src,
                crs=msk_src.crs,
                transform=msk_src.transform,
                width=msk_src.width,
                height=msk_src.height,
                src_nodata=sar_src.nodata,
                nodata=-9999.0,
                resampling=Resampling.bilinear,
            ) as vrt:
                # 读取 preVV(1), preVH(2), eventVV(5), eventVH(6)
                v4 = vrt.read([1, 2, 5, 6]).astype(np.float32)

            # 计算灾后-灾前差值 deltaVV, deltaVH
            valid = np.isfinite(v4).all(axis=0) & (v4 > -9000).all(axis=0)
            delta = v4[2:4] - v4[0:2]
            feat6 = np.concatenate([v4, delta], axis=0)
            feat6[:, ~valid] = -9999.0

            # 保存 6 通道 SAR 切片
            profile = msk_src.profile.copy()
            profile.update(
                count=6,
                dtype="float32",
                nodata=-9999.0,
                compress="lzw",
            )
            out_img = IMG_DIR / msk_path.name
            with rasterio.open(out_img, "w", **profile) as dst:
                dst.write(feat6)
                dst.descriptions = tuple(BAND_NAMES)

        # 复制同名标签到 dataset/masks
        shutil.copy2(msk_path, MSK_DIR / msk_path.name)

print(f"切片生成完成！\n  影像目录: {IMG_DIR}\n  标签目录: {MSK_DIR}")

# === 3. 体验 GeoAI 内置的 SAR 专用工具（取第 1 张切片演示） ===
sample_tif = sorted(IMG_DIR.glob("*.tif"))[0]
print(f"\n使用样本 {sample_tif.name} 体验 GeoAI SAR 工具...")

# 3.1 相干斑滤波（对第 3 波段 eventVV 做 5x5 Lee 滤波）
filtered_path = SAR_DEMO_DIR / f"{sample_tif.stem}_eventVV_lee.tif"
geoai.speckle_filter(
    image=str(sample_tif),
    band=3,               # 第 3 波段 = eventVV
    method="lee",
    window_size=5,
    is_db=True,           # 你的 SAR 数值是 dB
    nodata=-9999.0,
    output_path=str(filtered_path),
)
print("  [1/3] Lee 滤波完成:", filtered_path.name)

# 3.2 计算双极化 SAR 指数（eventVV 与 eventVH 的比值/差值）
idx_path = SAR_DEMO_DIR / f"{sample_tif.stem}_vv_vh_ratio.tif"
geoai.calculate_sar_indices(
    vv=str(sample_tif),
    vv_band=3,            # eventVV
    vh_band=4,            # eventVH
    index="vv_vh_ratio",
    is_db=True,
    nodata=-9999.0,
    output_path=str(idx_path),
)
print("  [2/3] 双极化指数计算完成:", idx_path.name)

# 3.3 GeoAI 传统 SAR 洪水提取基线（对比 preVV 和 eventVV）
baseline_path = SAR_DEMO_DIR / f"{sample_tif.stem}_sar_flood_baseline.tif"
result = geoai.detect_sar_flood(
    during_flood_path=str(sample_tif),
    pre_flood_path=str(sample_tif),
    band=3,               # 灾后 eventVV（注意：pre_flood_path 这里演示用同文件，下面会说明）
    is_db=True,
    speckle_method="lee",
    nodata=-9999.0,
    output_path=str(baseline_path),
    verbose=True,
)
print("  [3/3] 传统 SAR 洪水基线输出:", baseline_path.name)
print("  返回统计:", {k: v for k, v in result.items() if not isinstance(v, (list, dict))})