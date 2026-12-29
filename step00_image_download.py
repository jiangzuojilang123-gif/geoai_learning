from pathlib import Path
import geopandas as gpd
import geoai

# === 1. 路径与时间范围配置 ===
GRID_SHP = Path(r"D:\洪水语义分割\geoai_learning\image\grid.shp")
OUT_S1_DIR = Path(r"D:\洪水语义分割\geoai_learning\downloaded_s1_rtc")
OUT_S2_DIR = Path(r"D:\洪水语义分割\geoai_learning\downloaded_s2_l2a")

# 你的格网在河南（EPSG:32650），这里默认按 2021-07 洪涝时间段示例；可按需修改
TIME_RANGE = "2021-07-01/2021-07-31"
DOWNLOAD_S2 = False  # 如需同时下载 Sentinel-2 光学影像用于目视标注，改为 True

# === 2. 读取格网，获取原生 CRS 和 WGS84 外接框 ===
gdf = gpd.read_file(GRID_SHP)
native_crs = str(gdf.crs)  # EPSG:32650
bbox_wgs84 = gdf.to_crs("EPSG:4326").total_bounds.tolist()  # [minx, miny, maxx, maxy]

print(f"格网文件: {GRID_SHP}")
print(f"原生 CRS: {native_crs}")
print(f"WGS84 BBox: {[round(v, 5) for v in bbox_wgs84]}")

# === 3. 检索 Sentinel-1 RTC（SAR，用于模型识别） ===
s1_items = geoai.stac_search(
    endpoint="planetary_computer",
    collection="sentinel-1-rtc",
    bbox=bbox_wgs84,
    time_range=TIME_RANGE,
    max_items=20,
)
print(f"\n在 {TIME_RANGE} 内找到 {len(s1_items)} 景 Sentinel-1 RTC 影像：")
for i, item in enumerate(s1_items):
    dt = item.datetime.strftime("%Y-%m-%d %H:%M") if item.datetime else "unknown"
    orbit = item.properties.get("sat:orbit_state", "?")
    print(f"  [{i}] {item.id} | 日期: {dt} | 轨道: {orbit}")

# === 4. 按 grid.shp 范围裁剪并重投影到 EPSG:32650 (10m) 下载 ===
if s1_items:
    # 这里先下载前 2 景做演示；如果想全部下载，把 s1_items[:2] 改成 s1_items
    target_items = s1_items[:2]
    print(f"\n开始按格网裁剪下载前 {len(target_items)} 景 Sentinel-1 (VV, VH)...")
    downloaded_s1 = geoai.stac_download_aoi(
        items=target_items,
        aoi=str(GRID_SHP),
        aoi_crs=native_crs,
        output_dir=str(OUT_S1_DIR),
        assets=["vv", "vh"],
        endpoint="planetary_computer",
        dst_crs=native_crs,       # 直接重投影到和 grid.shp 一致的 EPSG:32650
        resolution=10.0,          # 统一 10 米分辨率
        clip_to_aoi=True,         # 严格裁剪到格网范围
        cog=True,                 # 保存为云优化 GeoTIFF
        skip_existing=True,
    )
    print("Sentinel-1 下载完成！文件位置：")
    for item_id, files in downloaded_s1.items():
        print(f"  {item_id}: {files}")

# === 5. 可选：同时下载低云量 Sentinel-2 L2A（光学，仅用于标注） ===
if DOWNLOAD_S2:
    s2_items = geoai.stac_search(
        endpoint="planetary_computer",
        collection="sentinel-2-l2a",
        bbox=bbox_wgs84,
        time_range=TIME_RANGE,
        query={"eo:cloud_cover": {"lt": 20}},
        max_items=10,
    )
    print(f"\n找到 {len(s2_items)} 景云量 < 20% 的 Sentinel-2 L2A 影像")
    if s2_items:
        geoai.stac_download_aoi(
            items=s2_items[:1],
            aoi=str(GRID_SHP),
            aoi_crs=native_crs,
            output_dir=str(OUT_S2_DIR),
            assets=["B02", "B03", "B04", "B08", "B11", "B12"],
            endpoint="planetary_computer",
            dst_crs=native_crs,
            resolution=10.0,
            clip_to_aoi=True,
            cog=True,
        )
        print("Sentinel-2 下载完成！保存在:", OUT_S2_DIR)