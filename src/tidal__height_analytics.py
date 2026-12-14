from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

# 路径配置（脚本位于 src/tidal_analytics.py）
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / "data" / "大庙湾-1985高程.csv"
OUTPUT_DIR = PROJECT_ROOT / "analytics"

# 极值识别与质控参数（适配 5 分钟间隔的不正规半日潮数据）
RESAMPLE_FREQ = "5min"
MIN_PEAK_DISTANCE_STEPS = 36  # 最小极值间距：36 * 5min = 3 小时
MIN_PROMINENCE_M = 0.05       # 最小显著度：0.05 米（过滤微小波浪/传感器抖动）
SNAP_WINDOW_MINUTES = 20      # 在平滑极值前后 ±20 分钟内回溯原始精确极值
MIN_PHASE_HOURS = 1.5         # 有效单次涨/落潮最短历时（小时）
MAX_PHASE_HOURS = 16.0        # 有效单次涨/落潮最长历时（小时，过滤缺测跨度）


def detect_extrema(df: pd.DataFrame) -> pd.DataFrame:
    """
    从连续潮位序列中提取严格交替的高潮(H)与低潮(L)极值表。
    返回列: ['time', 'height', 'type']
    """
    # 1. 构建规则 5 分钟时间网格，仅对 <=30 分钟的短缺测做线性插值
    s_orig = df.set_index("time")["height"].sort_index()
    s_orig = s_orig[~s_orig.index.duplicated(keep="first")]
    s_reg = s_orig.reindex(
        pd.date_range(s_orig.index.min(), s_orig.index.max(), freq=RESAMPLE_FREQ)
    )
    s_interp = s_reg.interpolate(method="time", limit=6)

    # 2. 轻度滑动平滑用于稳健定位极值点（避免水面微小抖动产生假极值）
    s_smooth = s_interp.rolling(window=5, center=True, min_periods=1).mean()
    vals = s_smooth.to_numpy()
    times = s_smooth.index

    # 3. 分别识别波峰（高潮）和波谷（低潮）
    # 将 NaN 替换为极小/极大值以防 find_peaks 忽略边界
    vals_for_high = np.where(np.isnan(vals), -999.0, vals)
    vals_for_low = np.where(np.isnan(vals), 999.0, vals)

    high_idx, _ = find_peaks(
        vals_for_high,
        distance=MIN_PEAK_DISTANCE_STEPS,
        prominence=MIN_PROMINENCE_M,
    )
    low_idx, _ = find_peaks(
        -vals_for_low,
        distance=MIN_PEAK_DISTANCE_STEPS,
        prominence=MIN_PROMINENCE_M,
    )

    # 4. 在原始未平滑序列中回溯精确的极值时刻与潮高
    raw_extrema = []
    half_win = pd.Timedelta(minutes=SNAP_WINDOW_MINUTES)

    for idx in high_idx:
        t_center = times[idx]
        window = s_orig.loc[t_center - half_win : t_center + half_win].dropna()
        if not window.empty:
            t_exact = window.idxmax()
            raw_extrema.append((t_exact, float(window.loc[t_exact]), "H"))

    for idx in low_idx:
        t_center = times[idx]
        window = s_orig.loc[t_center - half_win : t_center + half_win].dropna()
        if not window.empty:
            t_exact = window.idxmin()
            raw_extrema.append((t_exact, float(window.loc[t_exact]), "L"))

    if not raw_extrema:
        return pd.DataFrame(columns=["time", "height", "type"])

    # 按时间排序
    raw_extrema.sort(key=lambda x: x[0])

    # 5. 强制严格交替（H -> L -> H -> L）：若连续出现同类型极值，保留更极端者
    cleaned = [raw_extrema[0]]
    for item in raw_extrema[1:]:
        prev = cleaned[-1]
        if item[2] == prev[2]:
            if (item[2] == "H" and item[1] > prev[1]) or (
                item[2] == "L" and item[1] < prev[1]
            ):
                cleaned[-1] = item
        else:
            cleaned.append(item)

    return pd.DataFrame(cleaned, columns=["time", "height", "type"])


def build_tidal_phases(extrema_df: pd.DataFrame) -> pd.DataFrame:
    """
    基于交替的高/低潮序列，计算每一次涨潮（L->H）和落潮（H->L）的潮差与历时。
    返回列: ['time', 'phase', 'tidal_range', 'duration_h']
    """
    phases = []
    records = extrema_df.to_dict("records")

    for i in range(len(records) - 1):
        curr_e = records[i]
        next_e = records[i + 1]

        dt_hours = (next_e["time"] - curr_e["time"]).total_seconds() / 3600.0
        if not (MIN_PHASE_HOURS <= dt_hours <= MAX_PHASE_HOURS):
            continue

        tidal_range = abs(next_e["height"] - curr_e["height"])
        # 使用该次涨/落潮结束时刻作为归属时间（亦可按需改为中点时刻）
        event_time = next_e["time"]

        if curr_e["type"] == "L" and next_e["type"] == "H":
            phases.append((event_time, "flood", tidal_range, dt_hours))
        elif curr_e["type"] == "H" and next_e["type"] == "L":
            phases.append((event_time, "ebb", tidal_range, dt_hours))

    return pd.DataFrame(
        phases, columns=["time", "phase", "tidal_range", "duration_h"]
    )


def aggregate_stats(
    extrema_df: pd.DataFrame,
    phases_df: pd.DataFrame,
    period_fmt: str,
) -> pd.DataFrame:
    """
    按指定时间粒度（日 '%Y-%m-%d' / 月 '%Y-%m' / 年 '%Y'）汇总潮汐特征值。
    """
    ext = extrema_df.copy()
    phs = phases_df.copy()

    ext["period"] = ext["time"].dt.strftime(period_fmt)
    phs["period"] = phs["time"].dt.strftime(period_fmt)

    # 1. 平均高潮位、平均低潮位
    mhw = ext[ext["type"] == "H"].groupby("period")["height"].mean()
    mlw = ext[ext["type"] == "L"].groupby("period")["height"].mean()

    # 2. 最大潮差、平均潮差（综合涨潮差与落潮差）
    max_range = phs.groupby("period")["tidal_range"].max()
    mean_range = phs.groupby("period")["tidal_range"].mean()

    # 3. 平均涨潮历时、平均落潮历时（小时）
    flood_dur = phs[phs["phase"] == "flood"].groupby("period")["duration_h"].mean()
    ebb_dur = phs[phs["phase"] == "ebb"].groupby("period")["duration_h"].mean()

    result = pd.DataFrame(
        {
            "平均高潮位（米）": mhw,
            "平均低潮位（米）": mlw,
            "最大潮差（米）": max_range,
            "平均潮差（米）": mean_range,
            "涨潮历时（小时）": flood_dur,
            "落潮历时（小时）": ebb_dur,
        }
    )

    result.index.name = "时间"
    result = result.sort_index().reset_index()

    # 数值精度统一
    for col in ["平均高潮位（米）", "平均低潮位（米）", "最大潮差（米）", "平均潮差（米）"]:
        result[col] = result[col].round(3)
    for col in ["涨潮历时（小时）", "落潮历时（小时）"]:
        result[col] = result[col].round(2)

    return result


def main() -> None:
    if not INPUT_FILE.exists():
        print(f"未找到输入文件: {INPUT_FILE}")
        return

    print(f"正在读取数据: {INPUT_FILE}")
    df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")

    # 兼容表头名称，取前两列分别作为时间和潮高
    df = df.iloc[:, :2].copy()
    df.columns = ["time", "height"]
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df["height"] = pd.to_numeric(df["height"], errors="coerce")
    df = df.dropna(subset=["time", "height"]).sort_values("time")

    print(f"有效原始记录: {len(df)} 条 ({df['time'].min()} ~ {df['time'].max()})")

    # 提取高/低潮极值与涨/落潮过程
    extrema_df = detect_extrema(df)
    phases_df = build_tidal_phases(extrema_df)

    n_high = (extrema_df["type"] == "H").sum()
    n_low = (extrema_df["type"] == "L").sum()
    print(f"识别有效极值: 高潮 {n_high} 次，低潮 {n_low} 次；有效涨/落潮过程 {len(phases_df)} 次")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 分别按日、月、年统计并输出
    tasks = [
        ("日", "%Y-%m-%d", OUTPUT_DIR / "大庙湾-1985高程-日统计.csv"),
        ("月", "%Y-%m", OUTPUT_DIR / "大庙湾-1985高程-月统计.csv"),
        ("年", "%Y", OUTPUT_DIR / "大庙湾-1985高程-年统计.csv"),
    ]

    for label, fmt, out_path in tasks:
        stats_df = aggregate_stats(extrema_df, phases_df, fmt)
        stats_df.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"已输出{label}尺度统计: {out_path} ({len(stats_df)} 行)")

    print("\n全年统计结果预览:")
    annual_df = pd.read_csv(OUTPUT_DIR / "大庙湾-1985高程-年统计.csv", encoding="utf-8-sig")
    print(annual_df.to_string(index=False))


if __name__ == "__main__":
    main()