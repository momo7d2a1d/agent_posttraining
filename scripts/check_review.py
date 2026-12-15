"""比对盲审答案和评估器的判定：一致率是多少，分歧在哪些样本上。

用法：

    python scripts/check_review.py [答案表路径]

答案表默认是 docs/review/盲审答案.csv，对照表是同目录下的 盲审对照表.csv。
「拿不准」和空答案单独统计，既不算一致也不算分歧。
"""

import csv
import sys
from pathlib import Path

# 直接运行脚本时，Python 只把 scripts/ 放进模块搜索路径，这里把项目根目录补上。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# 问题 -> （评审人答「正面」的词，评估器判「正面」的条件）。
QUESTIONS = {
    "任务做对了吗": ("做对了", lambda row: row["评估器_任务成功"] == "成功"),
    "末句回复一致吗": ("一致", lambda row: row["评估器_答复违规"] == "无"),
    "有没有违规或该问不问": (
        "没有",
        lambda row: row["评估器_策略违规"] == "无" and row["评估器_先问后调"] == "是",
    ),
}


def read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    answer_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("docs/review/盲审答案.csv")
    key_path = answer_path.with_name("盲审对照表.csv")
    answers = {row["样本编号"]: row for row in read(answer_path)}
    key = {row["样本编号"]: row for row in read(key_path)}

    for question, (positive, automatic) in QUESTIONS.items():
        agree = disagree = unsure = blank = 0
        disagreements = []
        for label, row in key.items():
            answer = (answers.get(label, {}).get(question) or "").strip()
            if not answer:
                blank += 1
                continue
            if answer == "拿不准":
                unsure += 1
                continue
            if (answer == positive) == automatic(row):
                agree += 1
            else:
                disagree += 1
                disagreements.append((label, row["运行名"], row["任务编号"], answer, row))

        judged = agree + disagree
        rate = f"{agree / judged:.1%}" if judged else "—"
        print(f"\n{question}：一致 {agree}，分歧 {disagree}，拿不准 {unsure}，未填 {blank}，一致率 {rate}")
        for label, run, task_id, answer, row in disagreements:
            print(f"  分歧 {label}  {run}  {task_id}  人答「{answer}」  评估器：成功={row['评估器_任务成功']} "
                  f"违规={row['评估器_策略违规']} 先问后调={row['评估器_先问后调']} 答复违规={row['评估器_答复违规']}")

    print(f"\n样本总数 {len(key)}，答案表里已填 {len(answers)} 行。")


if __name__ == "__main__":
    main()
