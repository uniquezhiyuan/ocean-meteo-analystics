from pathlib import Path
import numpy as np
import pandas as pd

# ================= 路径与气象判据参数 =================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / "data" / "22.60N114.49E20m-temp.csv"
OUTPUT_DIR = PROJECT_ROOT / "analytics"

# 完整观测年判定阈值（每年至少 8000 小时有效记录，避免首尾不完整年份拉低“年最小降雨量”）
MIN_HOURS_PER_COMPLETE_YEAR = 8000

# 降雨日判定阈值（气象常规：日降水量 ≥ 0.1 mm 记为 1 个雨日）
RAIN_DAY_THRESHOLD_MM = 0.1

# 雾判据参数：
# 1) 优先检测 WMO 天气现象代码 45（雾）、48（冻雾/雾凇）
# 2) 若数据集中不含 45/48（如部分再分析格点数据），自动切换为露点温差+高湿判据
WMO_FOG_CODES = {45, 48}
DEWPOINT_DIFF_THRESHOLD_C = 1.0   # 气温与露点温差 T - Td <= 1.0 ℃
FOG_RH_MIN_PCT = 95.0             # 相对湿度 >= 95%
FOG_EXCLUDE_HEAVY_RAIN_MM = 0.5   # 剔除明显降水时段（小时雨量 < 0.5 mm），区分纯雾与雨雾


def load_climate_csv(file_path: Path) -> pd.DataFrame:
    """多编码兼容读取逐小时气象数据，按列位置映射避免表头符号乱码"""
    df = None
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin1"):
        try:
            df = pd.read_csv(file_path, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    if df is None:
        raise RuntimeError(f"无法解码文件: {file_path}")

    if df.shape[1] < 6:
        raise ValueError("输入 CSV 至少需包含 6 列：时间、气温、相对湿度、露点温度、降水量、WMO天气代码。")

    df = df.iloc[:, :6].copy()
    df.columns = ["time", "temp", "rh", "dew_point", "precip", "wmo_code"]

    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    for col in ("temp", "rh", "dew_point", "precip", "wmo_code"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["time"]).sort_values("time").drop_duplicates(subset=["time"]).reset_index(drop=True)
    df["year"] = df["time"].dt.year
    df["month"] = df["time"].dt.month
    df["hour"] = df["time"].dt.hour
    df["date"] = df["time"].dt.date
    return df


def find_max_consecutive_days(dates: pd.Series, flags: pd.Series) -> tuple[int, str, str]:
    """计算最长连续满足条件的天数及其起止日期"""
    s = pd.Series(flags.to_numpy(dtype=bool), index=pd.to_datetime(dates)).sort_index()
    max_len = 0
    best_start = None
    best_end = None

    curr_len = 0
    curr_start = None
    prev_date = None

    for dt, is_hit in s.items():
        if is_hit:
            if curr_len == 0 or (prev_date is not None and (dt - prev_date).days != 1):
                curr_len = 1
                curr_start = dt
            else:
                curr_len += 1
            if curr_len > max_len:
                max_len = curr_len
                best_start = curr_start
                best_end = dt
        else:
            curr_len = 0
            curr_start = None
        prev_date = dt

    if max_len == 0 or best_start is None or best_end is None:
        return 0, "—", "—"
    return max_len, best_start.strftime("%Y.%m.%d"), best_end.strftime("%Y.%m.%d")


def format_date_span(start_str: str, end_str: str) -> str:
    if start_str == "—" or end_str == "—":
        return "—"
    if start_str[:4] == end_str[:4]:
        return f"{start_str}~{end_str[5:]}"
    return f"{start_str}~{end_str}"


def determine_fog_flag(df: pd.DataFrame) -> tuple[pd.Series, str]:
    """
    雾况双判据识别：
    优先使用 WMO 天气代码（45/48）；若数据中无 45/48 记录，则自动采用气温-露点温差与高湿判据。
    """
    wmo_fog = df["wmo_code"].isin(WMO_FOG_CODES)
    if int(wmo_fog.sum()) > 0:
        criterion = "WMO天气现象代码判据（code=45/48）"
        return wmo_fog, criterion

    dew_diff = df["temp"] - df["dew_point"]
    dew_fog = (
        dew_diff.notna()
        & (dew_diff <= DEWPOINT_DIFF_THRESHOLD_C)
        & (df["rh"] >= FOG_RH_MIN_PCT)
        & (df["precip"].fillna(0) < FOG_EXCLUDE_HEAVY_RAIN_MM)
    )
    criterion = (
        f"气温-露点温差与高湿判据（T-Td≤{DEWPOINT_DIFF_THRESHOLD_C}℃、"
        f"RH≥{FOG_RH_MIN_PCT:.0f}%且小时降水量<{FOG_EXCLUDE_HEAVY_RAIN_MM}mm；原WMO代码列无45/48雾记录）"
    )
    return dew_fog, criterion


def extract_fog_events(df: pd.DataFrame, fog_flag: pd.Series) -> pd.DataFrame:
    """提取连续成雾过程（起雾时刻、消散时刻、持续小时数）"""
    sub = df[["time", "hour"]].copy()
    sub["is_fog"] = fog_flag.to_numpy(dtype=bool)
    sub["dt_h"] = sub["time"].diff().dt.total_seconds().div(3600.0).fillna(1.0)

    events = []
    in_event = False
    start_t = None
    end_t = None
    dur_h = 0

    for row in sub.itertuples(index=False):
        if row.is_fog:
            if not in_event or row.dt_h > 1.5:
                if in_event:
                    events.append((start_t, end_t, dur_h))
                in_event = True
                start_t = row.time
                end_t = row.time
                dur_h = 1
            else:
                end_t = row.time
                dur_h += 1
        else:
            if in_event:
                events.append((start_t, end_t, dur_h))
                in_event = False

    if in_event:
        events.append((start_t, end_t, dur_h))

    if not events:
        return pd.DataFrame(columns=["start_time", "end_time", "duration_h", "start_hour", "dissipate_hour"])

    ev_df = pd.DataFrame(events, columns=["start_time", "end_time", "duration_h"])
    ev_df["start_hour"] = ev_df["start_time"].dt.hour
    # 消散时刻取最后成雾小时的下一整点
    ev_df["dissipate_hour"] = (ev_df["end_time"] + pd.Timedelta(hours=1)).dt.hour
    return ev_df


def analyze_climate(df: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame, str]:
    """执行全量统计分析，返回核心指标字典、逐月表、逐年表及报告文本"""
    total_days = df["date"].nunique()
    eff_years = total_days / 365.25

    # 识别完整观测年
    year_counts = df.groupby("year")["time"].count()
    complete_years = sorted(year_counts[year_counts >= MIN_HOURS_PER_COMPLETE_YEAR].index.tolist())
    if not complete_years:
        complete_years = sorted(year_counts.index.tolist())

    # ---------------- 1. 气温 ----------------
    idx_tmax = df["temp"].idxmax()
    idx_tmin = df["temp"].idxmin()
    t_max_val = float(df.loc[idx_tmax, "temp"])
    t_max_ym = df.loc[idx_tmax, "time"].strftime("%Y.%m")
    t_max_ymd = df.loc[idx_tmax, "time"].strftime("%Y.%m.%d")

    t_min_val = float(df.loc[idx_tmin, "temp"])
    t_min_ym = df.loc[idx_tmin, "time"].strftime("%Y.%m")
    t_min_ymd = df.loc[idx_tmin, "time"].strftime("%Y.%m.%d")
    t_mean_val = float(df["temp"].mean())

    monthly_temp_mean = df.groupby("month")["temp"].mean()
    warmest_m = int(monthly_temp_mean.idxmax())
    coldest_m = int(monthly_temp_mean.idxmin())

    # ---------------- 2. 降水 ----------------
    total_precip = float(df["precip"].sum())
    p_apr_sep = float(df[df["month"].isin([4, 5, 6, 7, 8, 9])]["precip"].sum())
    p_jun_aug = float(df[df["month"].isin([6, 7, 8])]["precip"].sum())
    p_oct_mar = float(df[df["month"].isin([10, 11, 12, 1, 2, 3])]["precip"].sum())

    pct_apr_sep = (p_apr_sep / total_precip * 100.0) if total_precip > 0 else 0.0
    pct_jun_aug = (p_jun_aug / total_precip * 100.0) if total_precip > 0 else 0.0
    pct_oct_mar = (p_oct_mar / total_precip * 100.0) if total_precip > 0 else 0.0

    # 按完整年统计年均、年最大、年最小降雨量
    annual_precip_all = df.groupby("year")["precip"].sum()
    annual_precip_comp = annual_precip_all.loc[complete_years]

    ann_p_mean = float(annual_precip_comp.mean())
    ann_p_max = float(annual_precip_comp.max())
    ann_p_max_yr = int(annual_precip_comp.idxmax())
    ann_p_min = float(annual_precip_comp.min())
    ann_p_min_yr = int(annual_precip_comp.idxmin())

    # 月最大降雨量
    ym_precip = df.groupby(df["time"].dt.strftime("%Y.%m"))["precip"].sum()
    mon_p_max = float(ym_precip.max())
    mon_p_max_ym = str(ym_precip.idxmax())

    # 日降水量与分级雨日
    daily = (
        df.groupby("date")
        .agg(
            precip_sum=("precip", "sum"),
            temp_mean=("temp", "mean"),
            temp_max=("temp", "max"),
            temp_min=("temp", "min"),
            rh_mean=("rh", "mean"),
            rh_min=("rh", "min"),
        )
        .reset_index()
    )
    daily["year"] = pd.to_datetime(daily["date"]).dt.year
    daily["month"] = pd.to_datetime(daily["date"]).dt.month

    idx_day_pmax = daily["precip_sum"].idxmax()
    day_p_max = float(daily.loc[idx_day_pmax, "precip_sum"])
    day_p_max_ymd = pd.to_datetime(daily.loc[idx_day_pmax, "date"]).strftime("%Y.%m.%d")

    # 仅使用完整年计算年均分级降雨日数（若无完整年则按总等效年折算）
    daily_comp = daily[daily["year"].isin(complete_years)]
    n_comp_yrs = len(complete_years)
    days_rain_01 = float((daily_comp["precip_sum"] >= RAIN_DAY_THRESHOLD_MM).sum() / n_comp_yrs)
    days_rain_10 = float((daily_comp["precip_sum"] >= 10.0).sum() / n_comp_yrs)
    days_rain_25 = float((daily_comp["precip_sum"] >= 25.0).sum() / n_comp_yrs)
    days_rain_50 = float((daily_comp["precip_sum"] >= 50.0).sum() / n_comp_yrs)
    days_rain_100 = float((daily_comp["precip_sum"] >= 100.0).sum() / n_comp_yrs)

    max_consec_rain, rain_s, rain_e = find_max_consecutive_days(
        daily["date"], daily["precip_sum"] >= RAIN_DAY_THRESHOLD_MM
    )

    # ---------------- 3. 雾况 ----------------
    fog_flag, fog_criterion = determine_fog_flag(df)
    df["is_fog"] = fog_flag

    daily_fog = df.groupby("date")["is_fog"].agg(fog_hours="sum", is_fog_day="any").reset_index()
    daily_fog["year"] = pd.to_datetime(daily_fog["date"]).dt.year
    daily_fog["month"] = pd.to_datetime(daily_fog["date"]).dt.month

    # 按全期各月出现年数求月均雾日，再累加得年均雾日
    months_per_cal_month = df.groupby("month")["year"].nunique()
    fog_days_by_month_total = daily_fog.groupby("month")["is_fog_day"].sum().reindex(range(1, 13), fill_value=0)
    fog_days_by_month_mean = (fog_days_by_month_total / months_per_cal_month).fillna(0.0)

    ann_fog_days = float(fog_days_by_month_mean.sum())
    max_fog_month = int(fog_days_by_month_mean.idxmax()) if ann_fog_days > 0 else 0
    max_fog_month_days = float(fog_days_by_month_mean.max()) if ann_fog_days > 0 else 0.0
    fog_feb_may_pct = (
        float(fog_days_by_month_mean.loc[[2, 3, 4, 5]].sum() / ann_fog_days * 100.0)
        if ann_fog_days > 0
        else 0.0
    )

    max_consec_fog, fog_s, fog_e = find_max_consecutive_days(daily_fog["date"], daily_fog["is_fog_day"])

    fog_events = extract_fog_events(df, fog_flag)
    if not fog_events.empty:
        fog_avg_dur = float(fog_events["duration_h"].mean())
        fog_max_dur = float(fog_events["duration_h"].max())
        # 最常见起雾时刻与消散时刻（众数）
        common_start_h = int(fog_events["start_hour"].mode().iloc[0])
        common_end_h = int(fog_events["dissipate_hour"].mode().iloc[0])
        fog_day_avg_hours = float(daily_fog[daily_fog["is_fog_day"]]["fog_hours"].mean())
    else:
        fog_avg_dur = 0.0
        fog_max_dur = 0.0
        common_start_h = -1
        common_end_h = -1
        fog_day_avg_hours = 0.0

    # ---------------- 4. 相对湿度 ----------------
    rh_mean_val = float(df["rh"].mean())
    monthly_rh = df.groupby("month")["rh"].mean().reindex(range(1, 13))
    rh_mar_sep_min = float(monthly_rh.loc[[3, 4, 5, 6, 7, 8, 9]].min())
    rh_apr_may_mean = float(monthly_rh.loc[[4, 5]].mean())
    rh_peak_m = int(monthly_rh.idxmax())
    rh_peak_val = float(monthly_rh.max())
    rh_oct_feb_mean = float(monthly_rh.loc[[10, 11, 12, 1, 2]].mean())

    idx_rh_min = df["rh"].idxmin()
    rh_min_val = float(df.loc[idx_rh_min, "rh"])
    rh_min_ymd = df.loc[idx_rh_min, "time"].strftime("%Y.%m.%d")

    # ---------------- 5. 构建逐月统计表 ----------------
    monthly_rows = []
    for m in range(1, 13):
        sub_m = df[df["month"] == m]
        n_m_yrs = max(sub_m["year"].nunique(), 1)
        ym_sub_p = sub_m.groupby("year")["precip"].sum()
        d_sub = daily[daily["month"] == m]
        monthly_rows.append(
            {
                "月份": f"{m}月",
                "平均气温(℃)": round(float(sub_m["temp"].mean()), 2),
                "极端最高气温(℃)": round(float(sub_m["temp"].max()), 1),
                "极端最低气温(℃)": round(float(sub_m["temp"].min()), 1),
                "月均降水量(mm)": round(float(sub_m["precip"].sum() / n_m_yrs), 1),
                "降水占全年比例(%)": round(float(sub_m["precip"].sum() / total_precip * 100.0), 2) if total_precip > 0 else 0.0,
                "月最大降水量(mm)": round(float(ym_sub_p.max()), 1),
                "日最大降水量(mm)": round(float(d_sub["precip_sum"].max()), 1),
                "月均雨日≥0.1mm(d)": round(float((d_sub["precip_sum"] >= 0.1).sum() / n_m_yrs), 1),
                "月均大雨日≥25mm(d)": round(float((d_sub["precip_sum"] >= 25.0).sum() / n_m_yrs), 2),
                "月均暴雨日≥50mm(d)": round(float((d_sub["precip_sum"] >= 50.0).sum() / n_m_yrs), 2),
                "月均雾日数(d)": round(float(fog_days_by_month_mean.loc[m]), 2),
                "平均相对湿度(%)": round(float(monthly_rh.loc[m]), 1),
                "极端最小相对湿度(%)": round(float(sub_m["rh"].min()), 1),
            }
        )
    monthly_df = pd.DataFrame(monthly_rows)

    # ---------------- 6. 构建逐年统计表 ----------------
    yearly_rows = []
    for yr in sorted(df["year"].unique()):
        sub_y = df[df["year"] == yr]
        d_y = daily[daily["year"] == yr]
        f_y = daily_fog[daily_fog["year"] == yr]
        is_comp = "是" if yr in complete_years else "否(不完整年)"
        yearly_rows.append(
            {
                "年份": int(yr),
                "有效小时数": int(len(sub_y)),
                "是否完整年": is_comp,
                "年平均气温(℃)": round(float(sub_y["temp"].mean()), 2),
                "极端最高气温(℃)": round(float(sub_y["temp"].max()), 1),
                "极端最低气温(℃)": round(float(sub_y["temp"].min()), 1),
                "年降水量(mm)": round(float(sub_y["precip"].sum()), 1),
                "日最大降水量(mm)": round(float(d_y["precip_sum"].max()), 1),
                "降雨日数≥0.1mm(d)": int((d_y["precip_sum"] >= 0.1).sum()),
                "大雨日数≥25mm(d)": int((d_y["precip_sum"] >= 25.0).sum()),
                "暴雨日数≥50mm(d)": int((d_y["precip_sum"] >= 50.0).sum()),
                "雾日数(d)": int(f_y["is_fog_day"].sum()),
                "年平均相对湿度(%)": round(float(sub_y["rh"].mean()), 1),
                "极端最小相对湿度(%)": round(float(sub_y["rh"].min()), 1),
            }
        )
    yearly_df = pd.DataFrame(yearly_rows)

    # ---------------- 7. 核心汇总指标 ----------------
    t_start_s = df["time"].min().strftime("%Y.%m.%d")
    t_end_s = df["time"].max().strftime("%Y.%m.%d")
    comp_span = f"{complete_years[0]}—{complete_years[-1]}年（共{len(complete_years)}个完整年）"

    summary_dict = {
        "资料时段": f"{t_start_s}~{t_end_s}（完整年：{comp_span}）",
        "极端最高温度(℃)": f"{t_max_val:.1f}（{t_max_ym}，具体日期{t_max_ymd}）",
        "极端最低温度(℃)": f"{t_min_val:.1f}（{t_min_ym}，具体日期{t_min_ymd}）",
        "多年平均温度(℃)": f"{t_mean_val:.1f}",
        "最热月与均温": f"{warmest_m}月（{monthly_temp_mean.loc[warmest_m]:.1f}℃）",
        "最冷月与均温": f"{coldest_m}月（{monthly_temp_mean.loc[coldest_m]:.1f}℃）",
        "4~9月降水占比(%)": f"{pct_apr_sep:.1f}",
        "6~8月降水占比(%)": f"{pct_jun_aug:.1f}",
        "10月~翌年3月降水占比(%)": f"{pct_oct_mar:.1f}",
        "年平均降雨量(mm)": f"{ann_p_mean:.1f}（基于完整年）",
        "年最大降雨量(mm)": f"{ann_p_max:.1f}（{ann_p_max_yr}）",
        "年最小降雨量(mm)": f"{ann_p_min:.1f}（{ann_p_min_yr}）",
        "月最大降雨量(mm)": f"{mon_p_max:.1f}（{mon_p_max_ym}）",
        "日最大降雨量(mm)": f"{day_p_max:.1f}（{day_p_max_ymd}）",
        "年均降雨日数≥0.1mm(d)": f"{days_rain_01:.1f}",
        "年均中雨日数≥10mm(d)": f"{days_rain_10:.1f}",
        "年均大雨日数≥25mm(d)": f"{days_rain_25:.1f}",
        "年均暴雨日数≥50mm(d)": f"{days_rain_50:.1f}",
        "年均大暴雨日数≥100mm(d)": f"{days_rain_100:.1f}",
        "最长连续降雨日数(d)": f"{max_consec_rain}（{format_date_span(rain_s, rain_e)}）",
        "雾判据说明": fog_criterion,
        "年均雾日数(d)": f"{ann_fog_days:.1f}",
        "2~5月雾日占比(%)": f"{fog_feb_may_pct:.1f}",
        "最多雾日月份": f"{max_fog_month}月（月均{max_fog_month_days:.1f}d）" if max_fog_month > 0 else "无明显雾日",
        "最长连续雾日数(d)": f"{max_consec_fog}（{format_date_span(fog_s, fog_e)}）",
        "常见起雾/消散时刻": f"{common_start_h:02d}时左右起雾，{common_end_h:02d}时左右消散" if common_start_h >= 0 else "—",
        "单次雾过程平均延时(h)": f"{fog_avg_dur:.1f}（雾日均累计{fog_day_avg_hours:.1f}h）",
        "最长连续雾延时(h)": f"{fog_max_dur:.1f}",
        "年平均相对湿度(%)": f"{rh_mean_val:.1f}",
        "3~9月月均相对湿度下限(%)": f"{rh_mar_sep_min:.1f}",
        "4~5月平均相对湿度(%)": f"{rh_apr_may_mean:.1f}",
        "相对湿度最高月份": f"{rh_peak_m}月（{rh_peak_val:.1f}%）",
        "10月~翌年2月平均相对湿度(%)": f"{rh_oct_feb_mean:.1f}",
        "极端最小相对湿度(%)": f"{rh_min_val:.0f}（{rh_min_ymd}）",
    }

    # ---------------- 8. 生成模板化详尽文字描述 ----------------
    fog_time_desc = (
        f"本区雾多在凌晨至早晨（约{common_start_h:02d}时前后）出现，上午（约{common_end_h:02d}时前后）逐渐消散，"
        f"单次雾过程平均延时{fog_avg_dur:.1f}h（雾日平均累计{fog_day_avg_hours:.1f}h），最长延时{fog_max_dur:.1f}h。"
        if not fog_events.empty
        else "统计期内未识别出满足判据的明显持续成雾过程。"
    )

    report_text = f"""大鹏湾近10年（{t_start_s}~{t_end_s}）气象要素特征统计分析描述
（数据来源：22.60N114.49E20m-temp.csv；年总量及年均日数基于{comp_span}统计）

1.气温
极端最高温度：{t_max_val:.1f}℃（{t_max_ym}，具体日期{t_max_ymd}），极端最低温度：{t_min_val:.1f}℃（{t_min_ym}，具体日期{t_min_ymd}），多年平均温度：{t_mean_val:.1f}℃。年内气温季节变化明显，最热月为{warmest_m}月（月均温{monthly_temp_mean.loc[warmest_m]:.1f}℃），最冷月为{coldest_m}月（月均温{monthly_temp_mean.loc[coldest_m]:.1f}℃），整体属温暖湿润的亚热带海洋性季风气候。

2.降水
本地区降水主要集中在每年的4~9月份，约占全年降水总量的{pct_apr_sep:.1f}%；其中，6~8月份的降水量占{pct_jun_aug:.1f}%；10月至翌年3月降水相对较少，占全年的{pct_oct_mar:.1f}%。
年平均降雨量：{ann_p_mean:.1f}mm，年最大降雨量：{ann_p_max:.1f}mm（{ann_p_max_yr}），年最小降雨量：{ann_p_min:.1f}mm（{ann_p_min_yr}），月最大降雨量：{mon_p_max:.1f}mm（{mon_p_max_ym}），日最大降雨量：{day_p_max:.1f}mm（{day_p_max_ymd}）；年均降雨日数（≥0.1mm）：{days_rain_01:.1f}d，日降水量≥10mm日数：{days_rain_10:.1f}d，日降水量≥25mm日数：{days_rain_25:.1f}d，日降水量≥50mm日数：{days_rain_50:.1f}d，日降水量≥100mm日数：{days_rain_100:.1f}d，最长连续降雨日数：{max_consec_rain}d（{format_date_span(rain_s, rain_e)}）。

3.雾况
依据{fog_criterion}统计，当地雾日多集中在2~5月份（占全年雾日总数的{fog_feb_may_pct:.1f}%），其中{max_fog_month}月份最多（月均{max_fog_month_days:.1f}d）。全年平均雾日数约为{ann_fog_days:.1f}d，最长连续雾日{max_consec_fog}d（{format_date_span(fog_s, fog_e)}）。{fog_time_desc}

4.相对湿度
本区年平均相对湿度为{rh_mean_val:.1f}%。年内3~9月份的平均相对湿度相对较高，均在{rh_mar_sep_min:.1f}%以上；4~5月份平均达{rh_apr_may_mean:.1f}%（全年最高月为{rh_peak_m}月，月均{rh_peak_val:.1f}%）；10月至翌年2月相对较低（平均{rh_oct_feb_mean:.1f}%），极端最小相对湿度为{rh_min_val:.0f}%（{rh_min_ymd}）。
"""

    return summary_dict, monthly_df, yearly_df, report_text


def main() -> None:
    if not INPUT_FILE.exists():
        print(f"未找到输入文件: {INPUT_FILE}")
        return

    print(f"正在读取气象数据: {INPUT_FILE}")
    df = load_climate_csv(INPUT_FILE)
    print(f"有效逐小时记录: {len(df):,} 条 ({df['time'].min()} 至 {df['time'].max()})")

    summary_dict, monthly_df, yearly_df, report_text = analyze_climate(df)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_df = pd.DataFrame(list(summary_dict.items()), columns=["统计指标", "统计结果"])
    p_sum = OUTPUT_DIR / "表1_大鹏湾气候要素核心特征汇总表.csv"
    p_mon = OUTPUT_DIR / "表2_大鹏湾逐月气候特征统计表.csv"
    p_yr = OUTPUT_DIR / "表3_大鹏湾逐年气候特征统计表.csv"
    p_txt = OUTPUT_DIR / "大鹏湾气象要素特征描述报告.txt"

    summary_df.to_csv(p_sum, index=False, encoding="utf-8-sig")
    monthly_df.to_csv(p_mon, index=False, encoding="utf-8-sig")
    yearly_df.to_csv(p_yr, index=False, encoding="utf-8-sig")
    p_txt.write_text(report_text, encoding="utf-8")

    print(f"已导出汇总表: {p_sum}")
    print(f"已导出逐月表: {p_mon}")
    print(f"已导出逐年表: {p_yr}")
    print(f"已导出描述文本: {p_txt}\n")
    print("=" * 60)
    print(report_text)


if __name__ == "__main__":
    main()