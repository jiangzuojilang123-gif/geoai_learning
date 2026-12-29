import json
from pathlib import Path
import geoai

WORK_DIR = Path(r"D:\洪水语义分割\geoai_learning")
IMG_DIR = WORK_DIR / "dataset" / "images"
MSK_DIR = WORK_DIR / "dataset" / "masks"
SPLIT_DIR = WORK_DIR / "splits"
SPLIT_DIR.mkdir(parents=True, exist_ok=True)

# === 1. 训练前数据集自动质检 ===
print("=== [1/3] 运行 geoai.validate_training_dataset() ===")
report = geoai.validate_training_dataset(
    images_dir=IMG_DIR,
    labels_dir=MSK_DIR,
    check_crs=True,
    check_transform=True,
    max_nodata_fraction=0.8,   # 你的人工标签里有较多 255（非耕地/范围外），放宽告警阈值
)
print("是否通过质检 (ok/valid):", report.get("ok", report.get("valid")))
print("错误列表:", report.get("errors", []))
print("告警数量:", len(report.get("warnings", [])))
if report.get("warnings"):
    print("前 3 条告警:", report["warnings"][:3])
if "summary" in report:
    print("摘要信息:", json.dumps(report["summary"], ensure_ascii=False, indent=2, default=str))

# === 2. 防空间泄漏的训练 / 验证集划分 ===
print("\n=== [2/3] 运行 geoai.spatial_train_val_test_split() ===")
all_images = sorted(IMG_DIR.glob("*.tif"))
all_masks = sorted(MSK_DIR.glob("*.tif"))

split_res = geoai.spatial_train_val_test_split(
    tile_paths=[str(p) for p in all_images],
    split_ratios=(0.75, 0.25, 0.0),   # 24 张样本 -> 约 18 训练 / 6 验证
    method="block",                   # 按空间分块划分
    buffer_distance=150.0,            # 150 米缓冲区防空间泄漏（单位与 EPSG:32651 一致：米）
    stratify_masks=[str(p) for p in all_masks],
    seed=42,
    output_dir=SPLIT_DIR,
    copy_mode="json",                 # 只保存 splits.json，不重复拷贝文件
)

train_paths = split_res["train"]
val_paths = split_res["val"]
excluded_paths = split_res["excluded"]
print(f"训练集: {len(train_paths)} 张 | 验证集: {len(val_paths)} 张 | 缓冲区排除: {len(excluded_paths)} 张")
print("验证集文件名:", [Path(p).name for p in val_paths])

# 将路径转为排序后的下标（第 3 课 train_segmentation_model 直接接收 train_indices / val_indices）
name_to_idx = {p.name: i for i, p in enumerate(all_images)}
train_indices = [name_to_idx[Path(p).name] for p in train_paths]
val_indices = [name_to_idx[Path(p).name] for p in val_paths]

# === 3. 仅使用训练集计算 6 通道 SAR 归一化统计量 ===
print("\n=== [3/3] 运行 geoai.compute_channel_stats()（仅训练集） ===")
stats = geoai.compute_channel_stats(
    images_source=train_paths,
    num_channels=6,
    nodata=-9999.0,
)
band_names = ["preVV", "preVH", "eventVV", "eventVH", "deltaVV", "deltaVH"]
for i, name in enumerate(band_names):
    print(
        f"  {name:8s} | mean={stats['means'][i]:7.3f} | std={stats['stds'][i]:6.3f} "
        f"| min={stats['mins'][i]:7.2f} | max={stats['maxs'][i]:7.2f}"
    )

# 保存划分下标与归一化统计量，供第 3 课训练直接读取
meta_path = WORK_DIR / "split_and_stats.json"
meta_path.write_text(
    json.dumps(
        {
            "band_names": band_names,
            "train_indices": train_indices,
            "val_indices": val_indices,
            "train_files": [Path(p).name for p in train_paths],
            "val_files": [Path(p).name for p in val_paths],
            "stats": stats,
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)
print(f"\n已保存划分与归一化配置到: {meta_path}")