"""从评测结果生成报告用的图表。

用法：

    python scripts/make_figures.py

读取原始运行与封板重判指标。默认复现封板主图，可另行生成历史主图。

三张图分别对应报告里的三段结论：

1. ``main_results.png``：六组对照（报告 4.7）的完成率——只用正例继续 SFT 最好，两种 DPO 都不如它；
2. ``hotel_transfer.png``：零样本迁移到酒店场景——完成率涨了，策略违规率也涨了；
3. ``mixing_dose.png``：混入多少酒店题最合适——违规率能清零，但有甜点。

后两张图用的是存档的单次运行（报告 4.4.2、4.4.3），六组对照没有重跑酒店和混合数据这两组。
主图默认读 evidence/turn-scoped-v1。--historical 另存 12 月 23 日主图。
"""

import argparse
import json
from pathlib import Path
from statistics import mean


# 无界面环境（CI、服务器）下也要能出图，所以用非交互后端。


REPORTS = Path("reports")
REJUDGED = Path("evidence/turn-scoped-v1")
FIGURES = Path("docs/figures")

def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "SimHei", "Microsoft YaHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "Noto Sans CJK JP", "DejaVu Sans"
    ]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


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


def main_scores(snapshot=REJUDGED):
    """六组必须来自同一完整快照，缺文件或版本不一致直接报错。"""
    def score(name):
        data = json.loads((snapshot / name / "metrics.json").read_text(encoding="utf-8"))
        if not data.get("rejudged") or data.get("n_tasks") != 150:
            raise ValueError(f"{name} 不属于六组重判评测")
        if snapshot == REJUDGED and data.get("evaluation_version") != "turn-scoped-v1":
            raise ValueError(f"{name} 评估版本不匹配")
        return data["task_success_rate"]

    return [[mean(score(name) for name in group[index]) for group in MAIN_GROUPS] for index in (1, 2)]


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


def figure_main_results(historical=False) -> None:
    """历史主图独立写出，避免覆盖正文引用的封板图。"""
    snapshot = Path("evidence/reports_rejudged") if historical else REJUDGED
    seen, unseen = main_scores(snapshot)
    filename = "main_results_1223.png" if historical else "main_results.png"
    plt = _pyplot()
    figure, axis = plt.subplots(figsize=(9.5, 4.4))
    positions = range(len(MAIN_GROUPS))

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

    version = "12 月 23 日重判" if historical else "封板重判"
    figure.suptitle(f"六组对照（2B，{version}指标，C 至 F 为 3 个种子的均值）")
    figure.tight_layout()
    figure.savefig(FIGURES / filename, dpi=150)
    plt.close(figure)


def figure_hotel_transfer() -> None:
    """图 2：只在电商上训练、零样本评测酒店场景——完成率和策略违规率一起看。"""
    plt = _pyplot()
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
    plt = _pyplot()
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
    parser = argparse.ArgumentParser(description="复现六组对照与迁移图")
    parser.add_argument("--historical", action="store_true", help="仅输出 12 月 23 日版本主图")
    args = parser.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    if args.historical:
        figure_main_results(historical=True)
        print(FIGURES / "main_results_1223.png")
        return
    figure_main_results()
    figure_hotel_transfer()
    figure_mixing_dose()
    for path in sorted(FIGURES.glob("*.png")):
        print(f"  {path}  {path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
