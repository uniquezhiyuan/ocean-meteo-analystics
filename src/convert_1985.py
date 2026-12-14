# 香港海图基准面 → 香港主水平基准面（HKPD）
# 香港主水平基准面（HKPD） → 1985国家高程基准
# $$H_{\text{1985}} = H_{\text{CD}} - 1.055\text{ m}$$

import csv
from pathlib import Path

# 基准面换算参数（单位：米）
# 香港海图基准面(CD) -> 香港主水平基准面(HKPD)：减 0.146 m
# 香港主水平基准面(HKPD) -> 1985国家高程基准：减 0.909 m (0.88 + 0.029)
CD_TO_HKPD_OFFSET = 0.146
HKPD_TO_CN85_OFFSET = 0.909
CD_TO_CN85_OFFSET = CD_TO_HKPD_OFFSET + HKPD_TO_CN85_OFFSET  # 1.055 m

# 项目路径配置（脚本位于 src/convert_datum.py）
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
INPUT_FILE = DATA_DIR / "大庙湾.csv"
OUTPUT_FILE = DATA_DIR / "大庙湾-1985高程.csv"


def convert_tidal_height_datum(
    input_path: Path,
    output_path: Path,
    offset: float = CD_TO_CN85_OFFSET,
) -> None:
    if not input_path.exists():
        print(f"未找到输入文件: {input_path}")
        return

    converted_rows: list[tuple[str, str]] = []
    skipped = 0

    with open(input_path, "r", encoding="utf-8-sig", newline="") as fin:
        reader = csv.reader(fin)
        header = next(reader, None)  # 跳过表头
        if header is None:
            print("输入文件为空。")
            return

        for row in reader:
            if len(row) < 2:
                skipped += 1
                continue

            dt_str = row[0].strip()
            height_str = row[1].strip()
            try:
                height_cd = float(height_str)
            except ValueError:
                skipped += 1
                continue

            height_cn85 = height_cd - offset
            # 保留 3 位小数，避免浮点数精度尾巴（如 0.8150000000000001）
            converted_rows.append((dt_str, f"{height_cn85:.3f}"))

    with open(output_path, "w", encoding="utf-8-sig", newline="") as fout:
        writer = csv.writer(fout)
        writer.writerow(["时间", "高度（米，1985国家高程）"])
        writer.writerows(converted_rows)

    print(f"转换完成！共处理 {len(converted_rows)} 条记录（跳过异常行 {skipped} 条）。")
    print(f"换算公式: H_1985 = H_CD - {offset:.3f} m")
    print(f"输出文件: {output_path}")

    if converted_rows:
        heights = [float(r[1]) for r in converted_rows]
        print(
            f"1985国家高程潮位范围: {min(heights):.3f} m ~ {max(heights):.3f} m"
        )
        print("前 3 条数据预览:")
        for r in converted_rows[:3]:
            print(f"  {r[0]}, {r[1]}")


if __name__ == "__main__":
    convert_tidal_height_datum(INPUT_FILE, OUTPUT_FILE)