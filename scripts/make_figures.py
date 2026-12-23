"""从评测结果生成报告用的图表。

用法：

    python scripts/make_figures.py

读 ``reports/*/metrics.json``，写到 ``docs/figures/``。指标文件已经进了版本库，
所以任何人克隆仓库后都能重新生成这三张图，不依赖云端或本机特有的文件。

三张图分别对应报告里的三段结论：

1. ``main_results.png``：六组对照（报告 4.7）的完成率——只用正例继续 SFT 最好，两种 DPO 都不如它；
2. ``hotel_transfer.png``：零样本迁移到酒店场景——完成率涨了，策略违规率也涨了；
3. ``mixing_dose.png``：混入多少酒店题最合适——违规率能清零，但有甜点。

后两张图用的是存档的单次运行（报告 4.4.2、4.4.3），六组对照没有重跑酒店和混合数据这两组。
主图读的是 ``reports_rejudged/`` 里重判后的指标（2026-12-23 调了评估口径，见报告 3.3）；
那个目录不在时退回 ``reports/`` 并打印提示。
"""

import json
from pathlib import Path
from statistics import mean

import matplotlib

# 无界面环境（CI、服务器）下也要能出图，所以用非交互后端。
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPORTS = Path("reports")
REJUDGED = Path("reports_rejudged")
FIGURES = Path("docs/figures")

# 图表里的中文靠系统字体。SimHei 和微软雅黑 Windows 自带，其他系统回退到 DejaVu。
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 六组对照（报告 4.7）：A、B 不训练，C~F 各 3 个种子，画的是均值。
# 每项是（组名，见过说法的运行名列表，没见过说法的运行名列表）。
MAIN_GROUPS = [
    ("A 零示例", ["g_a_eval"], ["g_a_unseen"]),
    ("B 少示例", ["g_b_eval"], ["g_b_unseen"]),
    ("C 标准 SFT", [f"g_c_s{seed}_eval" for seed in (0, 1, 2)], [f"g_c_s{seed}_unseen" for seed in (0, 1, 2)]),
    ("D 只用正例", [f"g_d_s{seed}_eval" for seed in (0, 1, 2)], [f"g_d_s{seed}_unseen" for seed in (0, 1, 2)]),
    ("E 随机负例", [f"g_e_s{seed}_eval" for seed in (0, 1, 2)], [f"g_e_s{seed}_unseen" for seed in (0, 1, 2)]),
    ("F 困难负例", [f"g_f_s{seed}_eval" for seed in (0, 1, 2)], [f"g_f_s{seed}_unseen" for seed in (0, 1, 2)]),
]

HOTEL_RUNS = {
    "2B": [("baseline", "hotel_2b_baseline"), ("SFT", "hotel_2b_sft"), ("DPO-hard", "hotel_2b_dpo_hard")],
    "0.8B": [("baseline", "hotel_08b_baseline"), ("SFT", "hotel_08b_sft"), ("DPO-hard", "hotel_08b_dpo_hard")],
}

# 剂量反应：横轴是混进训练数据的酒店题数量，值是（酒店报告名, 电商报告名）。
MIX_RUNS = {
    "2B": [
        (0, "hotel_2b_sft", "sft_v3"),
        (30, "hotel_2b_mix2", "2b_mix2"),
        (60, "hotel_2b_mix4", "2b_mix4"),
    ],
    "0.8B": [
        (0, "hotel_08b_sft", "08b_sft"),
        (15, "hotel_08b_mix1", "08b_mix1"),
        (30, "hotel_08b_mix2", "08b_mix2"),
        (60, "hotel_08b_mix4", "08b_mix4"),
    ],
}


def load(report: str) -> dict:
    """读一份评测指标。

    Args:
        report: ``reports/`` 下的目录名，例如 ``sft_v3``。

    Returns:
        指标字典，键和 ``eval.aggregate`` 的输出一致。
    """
    return json.loads((REPORTS / report / "metrics.json").read_text(encoding="utf-8"))


def load_rejudged(report: str) -> dict:
    """读重判后的指标；``reports_rejudged/`` 里没有这份时退回原始指标并打印提示。"""
    path = REJUDGED / report / "metrics.json"
    if not path.exists():
        print(f"  注意：{path} 不存在，主图这一项退回用 {REPORTS}/{report}（旧口径）")
        return load(report)
    return json.loads(path.read_text(encoding="utf-8"))


def _label_bars(axis, bars, values) -> None:
    """在柱子上方标出百分比，方便直接读数。"""
    for bar, value in zip(bars, values):
        axis.annotate(
            f"{value:.1%}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=8,
        )


def figure_main_results() -> None:
    """图 1：六组对照的任务完成率，分「见过的说法」和「没见过的说法」两组。"""
    figure, axis = plt.subplots(figsize=(9.5, 4.4))
    positions = range(len(MAIN_GROUPS))
    seen = [mean(load_rejudged(report)["task_success_rate"] for report in eval_runs) for _, eval_runs, _ in MAIN_GROUPS]
    unseen = [mean(load_rejudged(report)["task_success_rate"] for report in unseen_runs) for _, _, unseen_runs in MAIN_GROUPS]

    first = [position - 0.2 for position in positions]
    second = [position + 0.2 for position in positions]
    _label_bars(axis, axis.bar(first, seen, 0.4, label="见过的说法", color="#4C72B0"), seen)
    _label_bars(axis, axis.bar(second, unseen, 0.4, label="没见过的说法", color="#DD8452"), unseen)

    axis.set_xticks(list(positions))
    axis.set_xticklabels([name for name, _, _ in MAIN_GROUPS])
    axis.set_ylim(0, 1.15)
    axis.set_ylabel("任务完成率")
    axis.grid(axis="y", alpha=0.3)
    axis.legend(loc="upper left", fontsize=8)

    figure.suptitle("六组对照（2B，C~F 为 3 个种子的均值）：只用正例继续 SFT 最好，两种 DPO 都不如它")
    figure.tight_layout()
    figure.savefig(FIGURES / "main_results.png", dpi=150)
    plt.close(figure)


def figure_hotel_transfer() -> None:
    """图 2：只在电商上训练、零样本评测酒店场景——完成率和策略违规率一起看。"""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for axis, (scale, runs) in zip(axes, HOTEL_RUNS.items()):
        positions = range(len(runs))
        success = [load(report)["task_success_rate"] for _, report in runs]
        violation = [load(report)["policy_violation_rate"] for _, report in runs]

        first = [position - 0.2 for position in positions]
        second = [position + 0.2 for position in positions]
        _label_bars(axis, axis.bar(first, success, 0.4, label="任务完成率", color="#4C72B0"), success)
        _label_bars(axis, axis.bar(second, violation, 0.4, label="策略违规率", color="#C44E52"), violation)

        axis.set_title(f"{scale} 模型")
        axis.set_xticks(list(positions))
        axis.set_xticklabels([name for name, _ in runs])
        axis.set_ylim(0, 1.15)
        axis.grid(axis="y", alpha=0.3)
        axis.legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("比例")

    figure.suptitle("零样本迁移到酒店场景：训练让模型更敢动手，也让它违反酒店政策")
    figure.tight_layout()
    figure.savefig(FIGURES / "hotel_transfer.png", dpi=150)
    plt.close(figure)


def figure_mixing_dose() -> None:
    """图 3：混入的酒店题数量对两个场景的影响——违规率清零有甜点。"""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for axis, (scale, runs) in zip(axes, MIX_RUNS.items()):
        amounts = [amount for amount, _, _ in runs]
        hotel_success = [load(hotel)["task_success_rate"] for _, hotel, _ in runs]
        hotel_violation = [load(hotel)["policy_violation_rate"] for _, hotel, _ in runs]
        ecommerce_success = [load(ecommerce)["task_success_rate"] for _, _, ecommerce in runs]

        axis.plot(amounts, hotel_success, "o-", label="酒店完成率", color="#4C72B0")
        axis.plot(amounts, hotel_violation, "s-", label="酒店策略违规率", color="#C44E52")
        axis.plot(amounts, ecommerce_success, "^-", label="电商完成率", color="#55A868")

        axis.set_title(f"{scale} 模型")
        axis.set_xlabel("混进训练数据的酒店题数量")
        axis.set_xticks(amounts)
        axis.set_ylim(-0.05, 1.1)
        axis.grid(alpha=0.3)
        axis.legend(loc="center right", fontsize=8)
    axes[0].set_ylabel("比例")

    figure.suptitle("混入少量酒店题能修掉负迁移，但加多了两个场景一起坏")
    figure.tight_layout()
    figure.savefig(FIGURES / "mixing_dose.png", dpi=150)
    plt.close(figure)


def main() -> None:
    """生成全部图表，并打印每个文件的位置。"""
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure_main_results()
    figure_hotel_transfer()
    figure_mixing_dose()
    for path in sorted(FIGURES.glob("*.png")):
        print(f"  {path}  {path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
