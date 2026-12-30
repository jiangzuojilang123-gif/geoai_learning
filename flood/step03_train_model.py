import json
from pathlib import Path
import geoai

WORK_DIR = Path(r"D:\洪水语义分割\geoai_learning")
IMG_DIR = WORK_DIR / "dataset" / "images"
MSK_DIR = WORK_DIR / "dataset" / "masks"
MODEL_DIR = WORK_DIR / "models" / "unet_resnet34_6ch"

# 读取第 2 课保存的空间划分与归一化统计量
meta = json.loads((WORK_DIR / "split_and_stats.json").read_text(encoding="utf-8"))
train_indices = meta["train_indices"]
val_indices = meta["val_indices"]
means = meta["stats"]["means"]
stds = meta["stats"]["stds"]

print(f"开始训练 6 通道 SAR UNet-ResNet34 | 训练集 {len(train_indices)} 张 | 验证集 {len(val_indices)} 张")

geoai.train_segmentation_model(
    images_dir=str(IMG_DIR),
    labels_dir=str(MSK_DIR),
    output_dir=str(MODEL_DIR),
    architecture="unet",            # 可后续尝试: "unetplusplus", "deeplabv3plus", "fpn"
    encoder_name="resnet34",
    encoder_weights="imagenet",     # 预训练权重（会自动适配 6 通道输入）
    num_channels=6,
    num_classes=2,                  # 0=洪涝, 1=非洪涝
    ignore_index=255,               # 忽略 255 待判/范围外像元
    train_indices=train_indices,
    val_indices=val_indices,
    channel_means=means,
    channel_stds=stds,
    batch_size=4,
    num_epochs=30,
    learning_rate=1e-3,
    weight_decay=1e-4,
    early_stopping_patience=10,
    monitor="val_iou",              # 按验证集 IoU 保存最佳权重
    save_best_only=True,
    plot_curves=True,               # 自动绘制 loss / IoU 训练曲线图
    use_amp=True,                   # RTX 4060 混合精度加速
    num_workers=0,                  # Windows 推荐设 0
    seed=42,
    verbose=True,
)

print(f"\n训练完成！模型与曲线已保存到: {MODEL_DIR}")