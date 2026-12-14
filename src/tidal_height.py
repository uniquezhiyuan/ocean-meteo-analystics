import csv
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# 目标潮汐观测站点
TARGET_STATIONS = {
    "鰂鱼涌",
    "石壁",
    "尖鼻咀",
    "大庙湾",
    "大埔滘",
    "大澳",
    "横澜岛",
}

# 项目路径配置（脚本位于 src/tidal_height.py）
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = PROJECT_ROOT / "data" / "tidal_height"
OUTPUT_DIR = PROJECT_ROOT / "data"


def format_datetime(date_str: str, time_str: str) -> str | None:
    """
    将类似 '2025/1/1' 和 '0:05' 的日期时间快速标准化为 '2025-01-01 00:05:00'
    """
    date_str = date_str.strip().replace("-", "/")
    time_str = time_str.strip()
    if not date_str or not time_str:
        return None

    date_parts = date_str.split("/")
    time_parts = time_str.split(":")
    if len(date_parts) != 3 or len(time_parts) < 2:
        return None

    try:
        year = int(date_parts[0])
        month = int(date_parts[1])
        day = int(date_parts[2])
        hour = int(time_parts[0])
        minute = int(time_parts[1])
        second = int(time_parts[2]) if len(time_parts) >= 3 else 0
        return f"{year:04d}-{month:02d}-{day:02d} {hour:02d}:{minute:02d}:{second:02d}"
    except ValueError:
        return None


def process_single_zip(zip_path: Path) -> tuple[str, dict[str, dict[str, str]], int]:
    """
    处理单个月份的 ZIP 压缩包，返回 (文件名, {站名: {时间戳: 潮高}}, 处理的CSV数量)
    使用字典 {时间戳: 潮高} 自动去除相邻快照 CSV 中的重复观测记录。
    """
    station_records: dict[str, dict[str, str]] = {s: {} for s in TARGET_STATIONS}
    csv_count = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            if not member.lower().endswith(".csv"):
                continue
            csv_count += 1

            raw_bytes = zf.read(member)
            try:
                text = raw_bytes.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = raw_bytes.decode("gb18030", errors="ignore")

            lines = text.splitlines()
            if len(lines) < 2:
                continue

            # 兼容逗号或制表符分隔
            delimiter = "\t" if "\t" in lines[0] and "," not in lines[0] else ","
            reader = csv.reader(lines[1:], delimiter=delimiter)

            for row in reader:
                if len(row) < 4:
                    continue

                station = row[0].strip()
                if station not in TARGET_STATIONS:
                    continue

                height_str = row[3].strip()
                # 过滤空值或传感器缺测标记（如 '---', 'N/A'）
                try:
                    float(height_str)
                except ValueError:
                    continue

                dt_str = format_datetime(row[1], row[2])
                if dt_str:
                    station_records[station][dt_str] = height_str

    return zip_path.name, station_records, csv_count


def main() -> None:
    zip_files = sorted(INPUT_DIR.glob("*.zip"))
    if not zip_files:
        print(f"未在 {INPUT_DIR} 找到任何 .zip 文件。")
        return

    print(f"共找到 {len(zip_files)} 个 ZIP 文件，开始并行解析...")

    # 汇总全年数据：{站名: {时间戳: 潮高}}
    all_station_data: dict[str, dict[str, str]] = {s: {} for s in TARGET_STATIONS}
    total_csvs = 0

    with ProcessPoolExecutor() as executor:
        futures = {executor.submit(process_single_zip, zp): zp for zp in zip_files}
        for future in as_completed(futures):
            zip_name, partial_data, csv_count = future.result()
            total_csvs += csv_count
            for station, records in partial_data.items():
                all_station_data[station].update(records)
            print(f"已完成: {zip_name} (解析 {csv_count} 个 CSV)")

    print(f"\n全部 ZIP 解析完成，共扫描 {total_csvs} 个 CSV 文件。开始导出站点文件...")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for station, records in all_station_data.items():
        output_file = OUTPUT_DIR / f"{station}.csv"
        # ISO 格式 'YYYY-MM-DD HH:MM:SS' 按字符串排序即严格按时间先后排序
        sorted_items = sorted(records.items(), key=lambda x: x[0])

        # 使用 utf-8-sig 编码，确保 Windows Excel 直接双击打开不乱码
        with open(output_file, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["时间", "高度（米）"])
            writer.writerows(sorted_items)

        print(f"已保存: {output_file} (有效去重记录 {len(sorted_items)} 条)")


if __name__ == "__main__":
    main()