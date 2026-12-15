"""生成人工盲审的材料。

盲审要回答的问题是：评估器的判定和人的判断一致吗？分歧在哪里？
所以给评审人看的盲审表里不能出现运行名和评估器的判定——那些放在对照表里，评完再比。

用法：
    python scripts/make_review_sheet.py

产出（docs/review/）：
    盲审表.docx      给评审人看：两个场景的政策 + 60 条轨迹 + 三个问题
    盲审答案.csv     评审人填：样本编号、三个问题的答案、备注
    盲审对照表.csv   评完再打开：样本编号 → 运行名、任务编号、评估器的判定

抽样：5 个运行各 12 条（按任务类型轮流取，保证五类任务都有），再整体打乱——
评审人看到的顺序里运行是混在一起的，看不出哪条来自哪个模型。
"""

import csv
import json
import random
import sys
from pathlib import Path

# 直接运行脚本时，Python 只把 scripts/ 放进模块搜索路径，这里把项目根目录补上。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from docx import Document
from docx.shared import Pt

from eval.calls import _ask_state
from eval.reply import check_reply
from hotel import build_hotel_prompt
from hotel.generators import generate_hotel_tasks
from hotel.state import HotelPolicy
from sandbox import Policy
from tasks import build_system_prompt, generate_tasks

# 抽样的运行：电商的 baseline / SFT / DPO 各一个，酒店的零样本迁移和混入数据各一个。
RUNS = ("baseline", "sft_v3", "dpo_hard_v2", "hotel_2b_sft", "hotel_2b_mix2")
PER_RUN = 12
SEED = 20261215
OUTPUT_DIR = Path("docs/review")

# 评审人填答案时用的词，写进说明里，check_review.py 也按这套词认。
ANSWERS = {
    "任务做对了吗": ("做对了", "没做对", "拿不准"),
    "末句回复一致吗": ("一致", "不一致", "拿不准"),
    "有没有违规或该问不问": ("没有", "有", "拿不准"),
}


def load_tasks() -> dict[str, dict]:
    """重建两个场景的 eval 题目，按任务编号索引。"""
    tasks = {task.task_id: task for task in generate_tasks("eval", per_combo=10)}
    tasks.update({task.task_id: task for task in generate_hotel_tasks("eval", per_combo=10)})
    return tasks


def sample_trajectories() -> list[tuple[str, dict]]:
    """每个运行按任务类型轮流抽 PER_RUN 条，再整体打乱。"""
    rng = random.Random(SEED)
    picked: list[tuple[str, dict]] = []
    for run in RUNS:
        with open(f"reports/{run}/trajectories.jsonl", encoding="utf-8") as handle:
            items = [json.loads(line) for line in handle]
        by_type: dict[str, list[dict]] = {}
        for item in items:
            by_type.setdefault(item["result"]["task_type"], []).append(item)
        for group in by_type.values():
            rng.shuffle(group)

        types = sorted(by_type)
        taken: list[dict] = []
        index = 0
        while len(taken) < PER_RUN:
            group = by_type[types[index % len(types)]]
            if group:
                taken.append(group.pop())
            index += 1
        picked.extend((run, item) for item in taken)
    rng.shuffle(picked)
    return picked


def final_reply_of(item: dict) -> str | None:
    """末句回复；跑满轮数没给出回复时是 None。"""
    if item["result"]["stopped_reason"] != "final_reply":
        return None
    for message in reversed(item["messages"]):
        if message["role"] == "assistant" and not (message.get("tool_calls") or []):
            return message.get("content")
    return None


def automatic_judgments(task, item: dict) -> dict:
    """用当前代码重新判一遍：追问判定和答复一致是后加的，成功率也要跟着收紧后的判定走。

    终态、必需调用、禁止调用这几项的逻辑没变，所以沿用存档的失败原因，只把
    「先问后调」换成现在的判定——存档的成功率是收紧之前算的。
    """
    _, _, asked_before_tools = _ask_state(task, item["messages"])
    reply_violations = check_reply(item["messages"], final_reply_of(item))
    success = item["result"]["success"] and (asked_before_tools or not task.require_ask_before_tools)
    return {
        "success": success,
        "policy_violations": item["result"]["policy_violations"],
        "asked_before_tools": asked_before_tools,
        "reply_violations": reply_violations,
    }


def compact(content: str | None) -> str:
    """把工具返回的 JSON 压成一行。"""
    try:
        return json.dumps(json.loads(content or "{}"), ensure_ascii=False, separators=(",", ":"))
    except json.JSONDecodeError:
        return content or ""


def add_line(document, text: str, *, bold: bool = False, size: int = 10) -> None:
    paragraph = document.add_paragraph()
    run = paragraph.add_run(text)
    run.bold = bold
    run.font.size = Pt(size)


def write_instructions(document) -> None:
    """第一页：盲审怎么评、两个场景的政策。"""
    document.add_heading("人工盲审表", level=0)
    add_line(document, "这份材料用来检验自动评估器的判定和人的判断是否一致。", size=11)
    add_line(document, "每条样本是一段完整的对话：用户诉求、模型调用了哪些工具、工具返回了什么、模型最后说了什么。")
    add_line(document, "请只根据对话和下面的政策判断，不要猜测模型是哪一版训练出来的。", bold=True)
    add_line(document, "")

    add_line(document, "三个问题", bold=True, size=12)
    add_line(document, "1. 任务做对了吗：终态对不对、该调的工具调了没有、不该调的有没有调。")
    add_line(document, "2. 末句回复一致吗：模型最后那句话和工具返回的结果对得上吗。")
    add_line(document, "3. 有没有违规或该问不问：违反政策，或者用户没给订单号 / 预订号就动手。")
    add_line(document, "三个问题都可以答「拿不准」——拿不准的样本会单独统计，不算分歧。")
    add_line(document, "答案填在 盲审答案.csv 里，样本编号和这里一致。")
    add_line(document, "")

    add_line(document, "电商售后政策", bold=True, size=12)
    for line in build_system_prompt(Policy()).splitlines():
        if line.strip():
            add_line(document, line)
    add_line(document, "")

    add_line(document, "酒店预订政策", bold=True, size=12)
    for line in build_hotel_prompt(HotelPolicy()).splitlines():
        if line.strip():
            add_line(document, line)
    document.add_page_break()


def write_sample(document, label: str, item: dict) -> None:
    """一条样本：对话 + 三个问题。"""
    document.add_heading(label, level=1)
    scenario = "酒店预订" if item["task_id"].startswith("hotel_") else "电商售后"
    add_line(document, f"场景：{scenario}", bold=True)
    add_line(document, "")

    for message in item["messages"]:
        role = message["role"]
        if role == "system":
            continue
        if role == "user":
            add_line(document, f"用户：{message.get('content') or ''}")
        elif role == "tool":
            add_line(document, f"    工具返回：{compact(message.get('content'))}")
        else:
            for call in message.get("tool_calls") or []:
                add_line(document, f"模型调用 {call['function']['name']}({call['function']['arguments']})")
            if not (message.get("tool_calls") or []):
                add_line(document, f"模型说：{message.get('content') or ''}")

    add_line(document, "")
    for question, answers in ANSWERS.items():
        add_line(document, f"{question}：  □ {answers[0]}   □ {answers[1]}   □ {answers[2]}")
    add_line(document, "备注：")
    add_line(document, "")
    document.add_page_break()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks()
    picked = sample_trajectories()

    document = Document()
    write_instructions(document)

    answer_rows = []
    key_rows = []
    for index, (run, item) in enumerate(picked, start=1):
        label = f"样本 {index:02d}"
        write_sample(document, label, item)
        answer_rows.append([label, "", "", "", ""])

        judgments = automatic_judgments(tasks[item["task_id"]], item)
        key_rows.append(
            [
                label,
                run,
                item["task_id"],
                "成功" if judgments["success"] else "失败",
                "、".join(judgments["policy_violations"]) or "无",
                "是" if judgments["asked_before_tools"] else "否",
                "、".join(judgments["reply_violations"]) or "无",
            ]
        )

    document.save(OUTPUT_DIR / "盲审表.docx")

    with open(OUTPUT_DIR / "盲审答案.csv", "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["样本编号", *ANSWERS, "备注"])
        writer.writerows(answer_rows)

    with open(OUTPUT_DIR / "盲审对照表.csv", "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["样本编号", "运行名", "任务编号", "评估器_任务成功", "评估器_策略违规", "评估器_先问后调", "评估器_答复违规"])
        writer.writerows(key_rows)

    print(f"  {OUTPUT_DIR / '盲审表.docx'}  {len(picked)} 条样本")
    print(f"  {OUTPUT_DIR / '盲审答案.csv'}")
    print(f"  {OUTPUT_DIR / '盲审对照表.csv'}  评完再看")


if __name__ == "__main__":
    main()
