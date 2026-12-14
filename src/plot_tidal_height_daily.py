from pathlib import Path
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

# 路径配置（脚本位于 src/plot_tidal_daily.py）
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / "analytics" / "大庙湾-1985高程-日统计.csv"
OUTPUT_FILE = PROJECT_ROOT / "analytics" / "大庙湾-1985高程-日统计图.png"


def configure_style() -> None:
    """配置现代简约风格与中文字体支持"""
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "PingFang SC",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False  # 正常显示负号
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.8


def plot_daily_tidal_stats(input_path: Path, output_path: Path) -> None:
    if not input_path.exists():
        print(f"未找到输入文件: {input_path}")
        return

    df = pd.read_csv(input_path, encoding="utf-8-sig")
    df["时间"] = pd.to_datetime(df["时间"], errors="coerce")
    df = df.dropna(subset=["时间"]).sort_values("时间")

    configure_style()

    # 现代海洋与大地低饱和高级配色
    colors = {
        "mhw": "#0F4C81",         # 深海蓝（平均高潮位）
        "mlw": "#3B82F6",         # 现代蔚蓝（平均低潮位）
        "envelope": "#93C5FD",    # 潮位包络填充色
        "max_range": "#E11D48",   # 玫红/珊瑚红（最大潮差）
        "mean_range": "#0D9488",  # 青碧色（平均潮差）
        "flood": "#F59E0B",       # 琥珀橙（涨潮历时）
        "ebb": "#7C3AED",         # 暮光紫（落潮历时）
    }

    fig, ax1 = plt.subplots(figsize=(16, 7.5), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax1.set_facecolor("#FAFCFF")

    # ================= 左侧纵轴：潮高与潮差（米） =================
    # 1. 高/低潮位包络带，增强层次感与可读性
    ax1.fill_between(
        df["时间"],
        df["平均低潮位（米）"],
        df["平均高潮位（米）"],
        color=colors["envelope"],
        alpha=0.18,
        label="潮位涨落区间",
        zorder=1,
    )

    l1, = ax1.plot(
        df["时间"],
        df["平均高潮位（米）"],
        color=colors["mhw"],
        linewidth=1.5,
        label="平均高潮位 (m)",
        zorder=4,
    )
    l2, = ax1.plot(
        df["时间"],
        df["平均低潮位（米）"],
        color=colors["mlw"],
        linewidth=1.4,
        label="平均低潮位 (m)",
        zorder=4,
    )
    l3, = ax1.plot(
        df["时间"],
        df["最大潮差（米）"],
        color=colors["max_range"],
        linewidth=1.2,
        alpha=0.88,
        label="最大潮差 (m)",
        zorder=3,
    )
    l4, = ax1.plot(
        df["时间"],
        df["平均潮差（米）"],
        color=colors["mean_range"],
        linewidth=1.2,
        alpha=0.90,
        label="平均潮差 (m)",
        zorder=3,
    )

    # 1985 国家高程零点参考线
    ax1.axhline(0, color="#64748B", linewidth=0.9, linestyle=":", alpha=0.7, zorder=2)

    ax1.set_ylabel(
        "潮位 / 潮差（米，1985国家高程基准）",
        fontsize=11.5,
        fontweight="bold",
        color="#1E293B",
        labelpad=10,
    )
    ax1.tick_params(axis="y", colors="#334155", labelsize=10)
    ax1.grid(axis="y", color="#E2E8F0", linestyle="--", linewidth=0.7, alpha=0.8, zorder=0)
    ax1.grid(axis="x", color="#E2E8F0", linestyle=":", linewidth=0.6, alpha=0.6, zorder=0)

    # ================= 右侧纵轴：涨/落潮历时（小时） =================
    ax2 = ax1.twinx()
    l5, = ax2.plot(
        df["时间"],
        df["涨潮历时（小时）"],
        color=colors["flood"],
        linewidth=1.15,
        linestyle="--",
        alpha=0.80,
        label="涨潮历时 (h)",
        zorder=2,
    )
    l6, = ax2.plot(
        df["时间"],
        df["落潮历时（小时）"],
        color=colors["ebb"],
        linewidth=1.15,
        linestyle="-.",
        alpha=0.75,
        label="落潮历时 (h)",
        zorder=2,
    )

    ax2.set_ylabel(
        "涨 / 落潮历时（小时）",
        fontsize=11.5,
        fontweight="bold",
        color="#475569",
        labelpad=10,
    )
    ax2.tick_params(axis="y", colors="#475569", labelsize=10)

    # 合理拉伸右轴范围，使历时曲线与左轴潮位曲线视觉分离、减少重叠
    dur_max = max(df["涨潮历时（小时）"].max(), df["落潮历时（小时）"].max())
    ax2.set_ylim(0, max(12.0, dur_max * 1.15))

    # ================= 横轴时间刻度与边框美化 =================
    ax1.set_xlabel("观测日期", fontsize=11.5, fontweight="bold", color="#1E293B", labelpad=8)
    ax1.xaxis.set_major_locator(mdates.MonthLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax1.tick_params(axis="x", colors="#334155", labelsize=10)
    ax1.set_xlim(df["时间"].min(), df["时间"].max())

    # 隐藏顶部边框，保留左右下三条轴线
    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color("#94A3B8")
    ax1.spines["left"].set_color("#94A3B8")
    ax1.spines["bottom"].set_color("#94A3B8")

    # ================= 标题与顶部居中统一图例 =================
    date_start = df["时间"].min().strftime("%Y-%m-%d")
    date_end = df["时间"].max().strftime("%Y-%m-%d")

    fig.suptitle(
        "大庙湾潮汐特征日统计变化趋势",
        fontsize=16.5,
        fontweight="bold",
        color="#0F172A",
        y=0.965,
    )
    ax1.set_title(
        f"基准面：1985国家高程基准  |  统计时段：{date_start} 至 {date_end}",
        fontsize=10.5,
        color="#64748B",
        pad=32,
    )

    # 合并左右轴图例，单行居中置于图表上方
    handles = [l1, l2, l3, l4, l5, l6]
    labels = [h.get_label() for h in handles]
    ax1.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.095),
        ncol=6,
        frameon=False,
        fontsize=10,
        handlelength=2.2,
        columnspacing=1.5,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    print(f"图表已生成并保存至: {output_path}")


if __name__ == "__main__":
    plot_daily_tidal_stats(INPUT_FILE, OUTPUT_FILE)