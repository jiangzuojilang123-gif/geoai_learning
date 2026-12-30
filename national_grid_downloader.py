"""课题组通用工具：基于全国 10240m 标准格网 (EPSG:6933) 的多源遥感影像标准下载与对齐脚本。

适用范围：不限于特定任务（洪涝、农田、植被、水体、城市、变化检测等均可直接复用）。

核心特性：
1. 多数据源统一预设（--sensor）：
   - s1         : Sentinel-1 RTC (vv, vh，自动按轨道分组，默认线性转 dB)
   - s2         : Sentinel-2 L2A (10 波段反射率 + SCL，支持 --max-cloud 过滤)
   - landsat    : Landsat C2 L2 (blue/green/red/nir08/swir16/swir22，支持 --max-cloud)
   - dem        : Copernicus DEM GLO-30 (静态高程，双线性对齐到 10m 格网)
   - worldcover : ESA WorldCover 10m 土地覆盖 (离散类别自动最近邻重采样)
   - custom     : 任意 STAC collection + 自定义 --assets 与 --endpoint
2. 全国统一硬对齐网格：
   - 全部输出强制锁定到 EPSG:6933、10m 分辨率、1024×1024 像元、
     Affine(10, 0, X_Min, 0, -10, Y_Max)，跨景同日自动拼接。
3. 灵活筛选与断点续传：
   - 支持 --county / --province / --grid-ids / --aoi 筛选格网；
   - 支持 --list-only 先查清单再下载；已存在文件自动跳过并写入 download_manifest.csv。

使用示例：
  # 1) 查看某县可用 Sentinel-2 低云量影像（不下载）
  python national_grid_downloader.py --sensor s2 --county 卫辉市 --time-range 2021-07-01/2021-07-31 --max-cloud 20 --max-grids 2 --list-only

  # 2) 下载某县 Sentinel-2（只下红绿蓝近红 4 波段）
  python national_grid_downloader.py --sensor s2 --county 卫辉市 --time-range 2021-07-20/2021-07-31 --assets B02,B03,B04,B08 --max-cloud 20 --max-grids 2

  # 3) 查看某县 Sentinel-1 轨道与日期，并按指定轨道下载（自动转 dB）
  python national_grid_downloader.py --sensor s1 --county 卫辉市 --time-range 2021-07-01/2021-07-31 --max-grids 2 --list-only
  python national_grid_downloader.py --sensor s1 --county 卫辉市 --time-range 2021-07-10/2021-07-31 --orbit ASC_T40 --max-grids 2

  # 4) 下载静态 DEM 或 WorldCover 土地覆盖（自动对齐到同一 1024×1024 格网）
  python national_grid_downloader.py --sensor dem --county 卫辉市 --max-grids 2
  python national_grid_downloader.py --sensor worldcover --county 卫辉市 --max-grids 2
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from shapely.geometry import box
import geoai

# === 默认路径配置（课题组可按本地盘符统一修改） ===
DEFAULT_GRID_DIR = Path(r"D:\洪水语义分割\全国10240米标准格网")
DEFAULT_GRID_ATTR_CSV = DEFAULT_GRID_DIR / "全国格网属性.csv"
DEFAULT_COUNTY_MAP_CSV = DEFAULT_GRID_DIR / "格网县域对应表.csv"
DEFAULT_GRID_GPKG = DEFAULT_GRID_DIR / "全国10240米标准格网.gpkg"
DEFAULT_DATALAKE_DIR = Path(r"D:\洪水语义分割\National_10240m_DataLake")

TARGET_CRS = "EPSG:6933"
PIXEL_SIZE = 10.0
TILE_PIXELS = 1024

# 离散分类波段（强制使用最近邻重采样，避免类别值被插值破坏）
DISCRETE_ASSETS = {"SCL", "map", "qa_pixel", "QA_PIXEL", "classification"}

# 内置多源传感器预设
SENSOR_PRESETS: Dict[str, Dict[str, Any]] = {
    "s1": {
        "collection": "sentinel-1-rtc",
        "assets": ["vv", "vh"],
        "dtype": "float32",
        "nodata": -9999.0,
        "group_by_orbit": True,
        "static": False,
        "to_db_default": True,
        "supports_cloud": False,
    },
    "s2": {
        "collection": "sentinel-2-l2a",
        "assets": ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12", "SCL"],
        "dtype": "float32",
        "nodata": -9999.0,
        "group_by_orbit": False,
        "static": False,
        "to_db_default": False,
        "supports_cloud": True,
    },
    "landsat": {
        "collection": "landsat-c2-l2",
        "assets": ["blue", "green", "red", "nir08", "swir16", "swir22"],
        "dtype": "float32",
        "nodata": -9999.0,
        "group_by_orbit": False,
        "static": False,
        "to_db_default": False,
        "supports_cloud": True,
    },
    "dem": {
        "collection": "cop-dem-glo-30",
        "assets": ["data"],
        "dtype": "float32",
        "nodata": -9999.0,
        "group_by_orbit": False,
        "static": True,
        "to_db_default": False,
        "supports_cloud": False,
    },
    "worldcover": {
        "collection": "esa-worldcover",
        "assets": ["map"],
        "dtype": "uint8",
        "nodata": 0,
        "group_by_orbit": False,
        "static": False,
        "to_db_default": False,
        "supports_cloud": False,
    },
}


def select_grids(
    county: Optional[str] = None,
    province: Optional[str] = None,
    grid_ids: Optional[Sequence[str]] = None,
    aoi_path: Optional[Path] = None,
    max_grids: Optional[int] = None,
    grid_attr_csv: Path = DEFAULT_GRID_ATTR_CSV,
    county_map_csv: Path = DEFAULT_COUNTY_MAP_CSV,
    grid_gpkg: Path = DEFAULT_GRID_GPKG,
) -> pd.DataFrame:
    """按省名、县名、Grid_ID 列表或 AOI 矢量筛选全国 10240m 标准格网。"""
    target_ids: Optional[set[str]] = None

    if grid_ids:
        target_ids = {g.strip() for g in grid_ids if g.strip()}
    elif county or province:
        cmap = pd.read_csv(county_map_csv, dtype=str)
        mask = pd.Series(True, index=cmap.index)
        if province:
            mask &= cmap["省名"].str.contains(province, na=False)
        if county:
            mask &= cmap["县名"].str.contains(county, na=False)
        target_ids = set(cmap.loc[mask, "Grid_ID"].unique())
        if not target_ids:
            raise ValueError(f"未在 {county_map_csv.name} 中找到匹配格网（province={province}, county={county}）。")
    elif aoi_path:
        aoi = gpd.read_file(aoi_path).to_crs(TARGET_CRS)
        grids = gpd.read_file(grid_gpkg, bbox=tuple(aoi.total_bounds))
        joined = gpd.sjoin(grids[["Grid_ID", "geometry"]], aoi[["geometry"]], predicate="intersects")
        target_ids = set(joined["Grid_ID"].unique())
        if not target_ids:
            raise ValueError(f"AOI {aoi_path} 未与全国 10240m 标准格网相交。")
    else:
        raise ValueError("请至少指定 --county、--province、--grid-ids 或 --aoi 之一。")

    attrs = pd.read_csv(grid_attr_csv)
    selected = attrs[attrs["Grid_ID"].isin(target_ids)].sort_values("Grid_ID").reset_index(drop=True)
    if max_grids is not None and max_grids > 0:
        selected = selected.head(max_grids).reset_index(drop=True)
    return selected


def grids_union_bbox_wgs84(grids_df: pd.DataFrame) -> List[float]:
    """计算所选格网集合的 WGS84 并集外接框 [min_lon, min_lat, max_lon, max_lat]。"""
    geoms = [box(r.X_Min, r.Y_Min, r.X_Max, r.Y_Max) for r in grids_df.itertuples()]
    gdf = gpd.GeoDataFrame(geometry=geoms, crs=TARGET_CRS).to_crs("EPSG:4326")
    return gdf.total_bounds.tolist()


def get_orbit_tag(item) -> str:
    """生成 SAR 标准化轨道标签，如 ASC_T40 / DESC_T105。"""
    state = str(item.properties.get("sat:orbit_state", "UNK")).upper()
    prefix = "ASC" if state.startswith("ASC") else ("DESC" if state.startswith("DESC") else state[:4])
    rel = item.properties.get("sat:relative_orbit", "0")
    return f"{prefix}_T{rel}"


def search_stac_grouped(
    collection: str,
    bbox_wgs84: List[float],
    endpoint: str = "planetary_computer",
    time_range: Optional[str] = None,
    max_cloud: Optional[float] = None,
    group_by_orbit: bool = False,
    static: bool = False,
    max_items: int = 100,
) -> Dict[str, Dict[str, list]]:
    """统一 STAC 检索并按 [分组键(轨道或ALL)][日期或static] 组织结果。"""
    query = {"eo:cloud_cover": {"lt": max_cloud}} if max_cloud is not None else None
    items = geoai.stac_search(
        endpoint=endpoint,
        collection=collection,
        bbox=bbox_wgs84,
        time_range=None if static else time_range,
        query=query,
        max_items=max_items,
    )
    grouped: Dict[str, Dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for it in items:
        gkey = get_orbit_tag(it) if group_by_orbit else "ALL"
        if static:
            dkey = "static"
        else:
            dkey = it.datetime.strftime("%Y%m%d") if it.datetime else "unknown"
        grouped[gkey][dkey].append(it)
    return grouped


def _read_aligned_band(
    items_group: list,
    asset_key: str,
    x_min: float,
    y_max: float,
    out_dtype: str,
    nodata_val: float,
    to_db: bool = False,
) -> np.ndarray:
    """将 1 或多景 STAC 资产实时重投影并拼接到精确 1024×1024 EPSG:6933 网格。"""
    dst_transform = from_origin(x_min, y_max, PIXEL_SIZE, PIXEL_SIZE)
    is_discrete = asset_key in DISCRETE_ASSETS or out_dtype.startswith("uint") or out_dtype.startswith("int")
    resampling = Resampling.nearest if is_discrete else Resampling.bilinear

    merged = np.full((TILE_PIXELS, TILE_PIXELS), np.nan, dtype=np.float32)

    for item in items_group:
        if asset_key not in item.assets:
            continue
        href = item.assets[asset_key].href
        with rasterio.open(href) as src:
            src_nd = src.nodata
            with WarpedVRT(
                src,
                crs=TARGET_CRS,
                transform=dst_transform,
                width=TILE_PIXELS,
                height=TILE_PIXELS,
                resampling=resampling,
                src_nodata=src_nd,
                nodata=np.nan if not is_discrete else src_nd,
            ) as vrt:
                arr = vrt.read(1).astype(np.float32)

        if is_discrete:
            valid = np.isfinite(arr)
            if src_nd is not None:
                valid &= arr != float(src_nd)
        else:
            valid = np.isfinite(arr)
            if src_nd is not None:
                valid &= arr != float(src_nd)
            if to_db:
                valid &= arr > 1e-6

        fill = np.isnan(merged) & valid
        merged[fill] = arr[fill]

    if to_db and not is_discrete:
        out = np.full((TILE_PIXELS, TILE_PIXELS), nodata_val, dtype=np.float32)
        ok = np.isfinite(merged) & (merged > 1e-6)
        out[ok] = (10.0 * np.log10(merged[ok])).astype(np.float32)
        return out

    if is_discrete:
        out = np.full((TILE_PIXELS, TILE_PIXELS), nodata_val, dtype=np.dtype(out_dtype))
        ok = np.isfinite(merged)
        out[ok] = np.rint(merged[ok]).astype(np.dtype(out_dtype))
        return out

    out = np.full((TILE_PIXELS, TILE_PIXELS), nodata_val, dtype=np.dtype(out_dtype))
    ok = np.isfinite(merged)
    out[ok] = merged[ok].astype(np.dtype(out_dtype))
    return out


def append_manifest(manifest_path: Path, row: dict) -> None:
    """向通用下载台账 CSV 追加记录。"""
    exists = manifest_path.exists()
    fieldnames = [
        "timestamp",
        "sensor",
        "collection",
        "grid_id",
        "group_key",
        "date_key",
        "bands",
        "valid_fraction",
        "crs",
        "width",
        "height",
        "output_path",
    ]
    with manifest_path.open("a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def download_aligned_dataset(
    grids_df: pd.DataFrame,
    grouped_items: Dict[str, Dict[str, list]],
    sensor_name: str,
    collection: str,
    assets: Sequence[str],
    out_dtype: str,
    nodata_val: float,
    datalake_dir: Path = DEFAULT_DATALAKE_DIR,
    group_key: str = "ALL",
    dates_filter: Optional[Sequence[str]] = None,
    to_db: bool = False,
    min_valid_fraction: float = 0.05,
    skip_existing: bool = True,
) -> List[Path]:
    """按严格 1024×1024 EPSG:6933 标准格网批量流式下载并入库。"""
    if group_key not in grouped_items:
        raise ValueError(f"未找到分组 {group_key}，可选分组: {list(grouped_items.keys())}")

    date_map = grouped_items[group_key]
    target_dates = sorted(date_map.keys())
    if dates_filter:
        wanted = {d.replace("-", "").strip() for d in dates_filter}
        target_dates = [d for d in target_dates if d in wanted]

    manifest_path = datalake_dir / "download_manifest.csv"
    saved_paths: List[Path] = []
    band_labels = [f"{a}_dB" if (to_db and a not in DISCRETE_ASSETS) else a for a in assets]

    for row in grids_df.itertuples():
        gid = row.Grid_ID
        x_min, y_max = float(row.X_Min), float(row.Y_Max)
        dst_transform = from_origin(x_min, y_max, PIXEL_SIZE, PIXEL_SIZE)

        sub_dir = datalake_dir / sensor_name / gid
        if group_key != "ALL":
            sub_dir = sub_dir / group_key
        sub_dir.mkdir(parents=True, exist_ok=True)

        for dkey in target_dates:
            fname = f"{sensor_name}.tif" if dkey == "static" else f"{dkey}.tif"
            out_tif = sub_dir / fname
            if skip_existing and out_tif.exists():
                print(f"  [跳过已存在] {sensor_name} | {gid} | {group_key} | {dkey}")
                saved_paths.append(out_tif)
                continue

            items_day = date_map[dkey]
            bands_data = [
                _read_aligned_band(items_day, a, x_min, y_max, out_dtype, nodata_val, to_db=to_db)
                for a in assets
            ]
            stack = np.stack(bands_data, axis=0)

            # 计算首波段有效像元覆盖率
            first_band = stack[0]
            valid_mask = first_band != nodata_val
            valid_frac = float(valid_mask.mean())
            if valid_frac < min_valid_fraction:
                print(f"  [跳过低覆盖] {sensor_name} | {gid} | {dkey} (有效像元 {valid_frac:.1%})")
                continue

            profile = {
                "driver": "GTiff",
                "height": TILE_PIXELS,
                "width": TILE_PIXELS,
                "count": len(assets),
                "dtype": out_dtype,
                "crs": TARGET_CRS,
                "transform": dst_transform,
                "nodata": nodata_val,
                "compress": "lzw",
                "tiled": True,
                "blockxsize": 256,
                "blockysize": 256,
            }
            with rasterio.open(out_tif, "w", **profile) as dst:
                dst.write(stack)
                dst.descriptions = tuple(band_labels)

            append_manifest(
                manifest_path,
                {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "sensor": sensor_name,
                    "collection": collection,
                    "grid_id": gid,
                    "group_key": group_key,
                    "date_key": dkey,
                    "bands": ",".join(band_labels),
                    "valid_fraction": round(valid_frac, 4),
                    "crs": TARGET_CRS,
                    "width": TILE_PIXELS,
                    "height": TILE_PIXELS,
                    "output_path": str(out_tif),
                },
            )
            print(f"  [已入库] {sensor_name} | {gid} | {dkey} | 覆盖率 {valid_frac:.1%} -> {out_tif}")
            saved_paths.append(out_tif)

    return saved_paths


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="全国 10240m 标准格网通用多源遥感影像下载与对齐工具 (GeoAI)")
    p.add_argument(
        "--sensor",
        type=str,
        required=True,
        choices=["s1", "s2", "landsat", "dem", "worldcover", "custom"],
        help="数据源预设：s1 / s2 / landsat / dem / worldcover / custom",
    )
    p.add_argument("--collection", type=str, default=None, help="当 --sensor custom 时指定 STAC collection 名称")
    p.add_argument("--assets", type=str, default=None, help="逗号分隔的波段资产名（覆盖预设默认值）")
    p.add_argument("--endpoint", type=str, default="planetary_computer", help="STAC 端点（planetary_computer / earth_search / URL）")
    p.add_argument("--province", type=str, default=None, help="按省名筛选格网")
    p.add_argument("--county", type=str, default=None, help="按县名筛选格网")
    p.add_argument("--grid-ids", type=str, default=None, help="逗号分隔的 Grid_ID")
    p.add_argument("--aoi", type=Path, default=None, help="按研究区矢量文件空间相交筛选格网")
    p.add_argument("--max-grids", type=int, default=None, help="最多处理前 N 个格网（建议先设 2 测试）")
    p.add_argument("--time-range", type=str, default=None, help="时间范围（静态 DEM 可省略），如 2021-07-01/2021-07-31")
    p.add_argument("--max-cloud", type=float, default=None, help="光学影像最大云量百分比（如 20）")
    p.add_argument("--orbit", type=str, default=None, help="SAR 轨道标签（如 ASC_T40），--sensor s1 下载时必填")
    p.add_argument("--dates", type=str, default=None, help="可选：仅下载指定日期（逗号分隔，如 20210715,20210727）")
    p.add_argument("--no-db", action="store_true", help="针对 s1：保留线性 γ0 值，不转为 dB")
    p.add_argument("--list-only", action="store_true", help="仅检索并打印可用分组与日期，不执行下载")
    p.add_argument("--datalake-dir", type=Path, default=DEFAULT_DATALAKE_DIR, help="数据湖输出根目录")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.sensor == "custom":
        if not args.collection or not args.assets:
            raise SystemExit("--sensor custom 时必须同时指定 --collection 和 --assets。")
        preset = {
            "collection": args.collection,
            "assets": [a.strip() for a in args.assets.split(",") if a.strip()],
            "dtype": "float32",
            "nodata": -9999.0,
            "group_by_orbit": False,
            "static": args.time_range is None,
            "to_db_default": False,
            "supports_cloud": args.max_cloud is not None,
        }
    else:
        preset = SENSOR_PRESETS[args.sensor].copy()
        if args.assets:
            preset["assets"] = [a.strip() for a in args.assets.split(",") if a.strip()]
        if not preset["static"] and not args.time_range and args.sensor != "worldcover":
            raise SystemExit(f"--sensor {args.sensor} 需要指定 --time-range（例如 2021-07-01/2021-07-31）。")

    gids = args.grid_ids.split(",") if args.grid_ids else None
    grids_df = select_grids(
        county=args.county,
        province=args.province,
        grid_ids=gids,
        aoi_path=args.aoi,
        max_grids=args.max_grids,
    )
    print(f"已选定 {len(grids_df)} 个全国 10240m 标准格网: {grids_df['Grid_ID'].tolist()[:8]}" + (" ..." if len(grids_df) > 8 else ""))

    bbox_wgs84 = grids_union_bbox_wgs84(grids_df)
    print(f"并集 WGS84 BBox: {[round(v, 4) for v in bbox_wgs84]}")

    grouped = search_stac_grouped(
        collection=preset["collection"],
        bbox_wgs84=bbox_wgs84,
        endpoint=args.endpoint,
        time_range=args.time_range,
        max_cloud=args.max_cloud if preset["supports_cloud"] else None,
        group_by_orbit=preset["group_by_orbit"],
        static=preset["static"],
    )

    print(f"\n数据源 [{args.sensor}] ({preset['collection']}) 检索结果：")
    if not grouped:
        print("  未检索到符合条件的影像。")
        return

    for gkey, dmap in sorted(grouped.items()):
        dates_sorted = sorted(dmap.keys())
        print(f"  分组 {gkey:<10s} | 共 {len(dates_sorted):2d} 期: {', '.join(dates_sorted[:12])}" + (" ..." if len(dates_sorted) > 12 else ""))

    if args.list_only:
        print("\n（--list-only 模式：检索完成，未执行下载。）")
        return

    group_key = args.orbit if preset["group_by_orbit"] else "ALL"
    if preset["group_by_orbit"] and not group_key:
        raise SystemExit("\n下载 Sentinel-1 时请通过 --orbit 指定一个具体轨道（如 --orbit ASC_T40），避免混轨！")

    to_db = preset["to_db_default"] and (not args.no_db)
    dates_filter = args.dates.split(",") if args.dates else None

    print(f"\n开始按严格 1024×1024 EPSG:6933 网格下载 [{args.sensor}] 波段 {preset['assets']} ...")
    download_aligned_dataset(
        grids_df=grids_df,
        grouped_items=grouped,
        sensor_name=args.sensor,
        collection=preset["collection"],
        assets=preset["assets"],
        out_dtype=preset["dtype"],
        nodata_val=preset["nodata"],
        datalake_dir=args.datalake_dir,
        group_key=group_key,
        dates_filter=dates_filter,
        to_db=to_db,
    )


if __name__ == "__main__":
    main()
