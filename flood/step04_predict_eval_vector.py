import json
from pathlib import Path
import numpy as np
import rasterio
import geoai

WORK_DIR = Path(r"D:\洪水语义分割\geoai_learning")
IMG_DIR = WORK_DIR / "dataset" / "images"
MSK_DIR = WORK_DIR / "dataset" / "masks"
MODEL_PATH = WORK_DIR / "models" / "unet_resnet34_6ch" / "best_model.pth"

PRED_DIR = WORK_DIR / "predictions" / "val_unet"
PROB_DIR = WORK_DIR / "predictions" / "val_unet_prob"
VEC_DIR = WORK_DIR / "predictions" / "val_vectors"
for d in (PRED_DIR, PROB_DIR, VEC_DIR):
    d.mkdir(parents=True, exist_ok=True)

meta = json.loads((WORK_DIR / "split_and_stats.json").read_text(encoding="utf-8"))
val_files = meta["val_files"]
means = meta["stats"]["means"]
stds = meta["stats"]["stds"]

# === 1. 在 12 张验证集上批量推理 ===
print(f"=== [1/3] 对 {len(val_files)} 张验证集进行语义分割推理 ===")
y_true_list, y_pred_list = [], []

for fname in val_files:
    img_path = IMG_DIR / fname
    msk_path = MSK_DIR / fname
    pred_path = PRED_DIR / fname
    prob_path = PROB_DIR / fname

    geoai.semantic_segmentation(
        input_path=str(img_path),
        output_path=str(pred_path),
        model_path=str(MODEL_PATH),
        architecture="unet",
        encoder_name="resnet34",
        num_channels=6,
        num_classes=2,
        window_size=256,
        overlap=0,
        batch_size=4,
        probability_path=str(prob_path),  # 同时输出概率图
        channel_means=means,
        channel_stds=stds,
        quiet=True,
    )

    with rasterio.open(msk_path) as gt_src, rasterio.open(pred_path) as pr_src:
        y_true_list.append(gt_src.read(1))
        y_pred_list.append(pr_src.read(1))

print("推理完成！预测栅格保存在:", PRED_DIR)

# === 2. 汇总 12 张验证集做定量精度评估（忽略 255） ===
print("\n=== [2/3] 运行 geoai.compute_confusion_matrix_report() ===")
y_true_all = np.stack(y_true_list, axis=0)
y_pred_all = np.stack(y_pred_list, axis=0)

report = geoai.compute_confusion_matrix_report(
    ground_truth=y_true_all,
    prediction=y_pred_all,
    num_classes=2,
    class_names=["flood", "normal"],
    ignore_index=255,
    boundary_tolerance=2,  # 2 像元（20 米）容差内的边界 F1
)

print(f"总体精度 (OA):       {report['overall_accuracy']:.4f}")
print(f"Cohen's Kappa:       {report['cohen_kappa']:.4f}")
print(f"Mean F1:             {report['mean_f1']:.4f}")
print(f"Mean IoU:            {report['mean_iou']:.4f}")
if report.get("mean_boundary_f1") is not None:
    print(f"Mean Boundary F1:    {report['mean_boundary_f1']:.4f}")

print("\n各类别详细指标:")
for cname, m in report["per_class"].items():
    prec = m.get("users_accuracy", m.get("precision", 0.0))
    rec = m.get("producers_accuracy", m.get("recall", 0.0))
    print(
        f"  {cname:8s} | IoU={m['iou']:.4f} | F1={m['f1']:.4f} "
        f"| User's Acc(Precision)={prec:.4f} | Producer's Acc(Recall)={rec:.4f}"
    )

# 保存评估报告
report_path = WORK_DIR / "predictions" / "val_metrics_report.json"
report_path.write_text(
    json.dumps(report, ensure_ascii=False, indent=2, default=str),
    encoding="utf-8",
)
print(f"\n完整评估报告已保存: {report_path}")

# === 3. 后处理：将第 1 张验证预测结果的“洪涝(0)”转为矢量并算面积 ===
print("\n=== [3/3] 运行 geoai.raster_to_vector()（仅提取 class=0 洪涝区） ===")
sample_pred = PRED_DIR / val_files[0]
out_geojson = VEC_DIR / f"{sample_pred.stem}_flood.geojson"

gdf = geoai.raster_to_vector(
    raster_path=str(sample_pred),
    output_path=str(out_geojson),
    class_values=[0],          # 你的编码中 0=洪涝
    min_area=500.0,            # 过滤小于 500 m²（5 个 10m 像元）的碎斑
    simplify_tolerance=5.0,    # 5 米轻度平滑简化
    output_format="geojson",
)

flood_area_ha = gdf.geometry.area.sum() / 10000.0 if len(gdf) > 0 else 0.0
print(f"样本 {sample_pred.name} 提取洪涝多边形数量: {len(gdf)} 个")
print(f"预测洪涝总面积: {flood_area_ha:.2f} 公顷")
print(f"矢量文件已保存: {out_geojson}（可直接拖进 QGIS / ArcGIS 查看）")