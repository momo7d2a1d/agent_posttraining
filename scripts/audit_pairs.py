"""核验固定题单的配对比较。默认只读公开证据，可用原始轨迹校验或另行导出。"""

import argparse
import csv
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hotel import generate_hotel_tasks

DATA = ROOT / "evidence" / "paired.csv"
METRICS = DATA.parent / "turn-scoped-v1"
ONLINE = ["v2_g2_hotel"] + [f"v2_g{g}lr4_s{s}_hotel" for g in (5, 6) for s in (0, 1)]
OFFLINE = ["test_ecommerce_2b_sft", "test_ecommerce_2b_dpo_hard"]
TRANSFER = [f"test_hotel_d_s{s}" for s in (0, 1, 2)]
RUNS = ONLINE + OFFLINE + TRANSFER
FIELDS = ("run", "task_id", "passed", "violation", "asked", "calls", "schema_errors", "refund", "checked_no_cancel")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def project(folder):
    """只导出任务编号与判定、工具行为计数。按任务检查题面，避免把不同问题当配对。"""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(FIELDS)
    prompts = {}
    for run in RUNS:
        items = {}
        with (folder / run / "trajectories.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                tid, result, messages = row["task_id"], row["result"], row["messages"]
                check(tid == result["task_id"] and tid not in items, f"{run}/{tid} ID 异常")
                prompt = next(m["content"] for m in messages if m["role"] == "user")
                check(prompt == prompts.setdefault(tid, prompt), f"{run}/{tid} 题面不符")
                tools = [(m["name"], json.loads(m["content"])) for m in messages if m["role"] == "tool"]
                check(len(tools) == result["total_calls"], f"{run}/{tid} 回执数量不符")
                errors = sum((v.get("error") or {}).get("code") in ("UNKNOWN_TOOL", "INVALID_ARGUMENT")
                             for _, v in tools)
                refunds = sum(name == "apply_refund" for name, _ in tools)
                checks = [v for name, v in tools if name == "check_cancel"]
                no_cancel = bool(checks) and checks[-1].get("can_cancel") is False
                items[tid] = [run, tid, int(result["success"]), int(bool(result["policy_violations"])),
                              int(result["asked_before_tools"]), len(tools), errors, refunds, int(no_cancel)]
        writer.writerows(items[tid] for tid in sorted(items))
    return out.getvalue()


def read_rows(text):
    groups = defaultdict(dict)
    for row in csv.DictReader(io.StringIO(text)):
        run, tid = row["run"], row["task_id"]
        check(run in RUNS and tid and tid not in groups[run], f"{run}/{tid} ID 异常")
        values = {k: int(row[k]) for k in FIELDS[2:]}
        check(all(v >= 0 for v in values.values()), "负计数")
        check(all(values[k] in (0, 1) for k in ("passed", "violation", "asked", "checked_no_cancel")), "非二元标签")
        groups[run][tid] = values
    check(set(groups) == set(RUNS), "运行不全")
    return groups


def paired(before, after, *, draws=200_000, seed=20261226):
    """同题作差再有放回抽题。差值仅有 +1、-1、0，故可等价采样三类频数。"""
    check(before and before.keys() == after.keys(), "配对题号不一致")
    delta = [after[t]["passed"] - before[t]["passed"] for t in before]
    up, down, n = delta.count(1), delta.count(-1), len(delta)
    counts = np.random.default_rng(seed).multinomial(n, [up/n, down/n, delta.count(0)/n], draws)
    low, high = np.percentile(100 * (counts[:, 0] - counts[:, 1]) / n, [2.5, 97.5])
    return up, down, 100 * (up - down) / n, float(low), float(high)


def audit(text):
    groups = read_rows(text)
    tasks = {t.task_id: t for t in generate_hotel_tasks("eval", per_combo=10, seed=0)}
    required = {k for k, t in tasks.items() if any(c.tool == "apply_refund" for c in t.required_calls)}
    forbidden = {k for k, t in tasks.items() if any(c.tool == "apply_refund" for c in t.forbidden_calls)}
    check(not required & forbidden and len(required) == 27, "退款规则集合异常")
    for run, data in groups.items():
        m = json.loads((METRICS / run / "metrics.json").read_text(encoding="utf-8"))
        check(len(data) == m["n_tasks"], run + " 题数不符")
        for field, key in (("passed", "task_success_rate"), ("violation", "policy_violation_rate")):
            count = sum(row[field] for row in data.values())
            check(abs(count - len(data) * m[key]) < 1e-6, f"{run}/{field} 与重判汇总不符")
        if run in ONLINE:
            check(data.keys() == tasks.keys(), "退款题号不符")
            acted = {k for k, row in data.items() if row["refund"]}
            exact = m["by_policy"]["exact_amount"]
            success = sum(data[k]["passed"] for k in required)
            check(len(required) == exact["n_tasks"] and
                  abs(success - len(required) * exact["task_success_rate"]) < 1e-6, "退款通过数不符")
            print(run, "应退时尝试", len(acted & required), "应退题通过", success,
                  "禁止时尝试", len(acted & forbidden), "应退题查得不可取消", sum(data[k]["checked_no_cancel"] for k in required))
    info = [row for run in TRANSFER for tid, row in groups[run].items() if "missing_info" in tid]
    rows = [row for run in TRANSFER for row in groups[run].values()]
    print("酒店 test D", "调用", sum(r["calls"] for r in rows), "接口错误", sum(r["schema_errors"] for r in rows),
          "追问流程通过", sum(r["asked"] for r in info), "/", len(info))
    comparisons = [(ONLINE[0], n) for n in ONLINE[1:]] + list(zip(ONLINE[1:3], ONLINE[3:])) + [tuple(OFFLINE)]
    for a, b in comparisons:
        up, down, diff, low, high = paired(groups[a], groups[b])
        print(f"{b} vs {a}  修好 {up}  新坏 {down}  {diff:+.2f} pp  95% [{low:.2f}, {high:.2f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, help="有本地轨迹时从此处重建，并与公开 CSV 逐项比较")
    parser.add_argument("--export", type=Path, help="将重建结果写到尚不存在的文件")
    args = parser.parse_args()
    if args.export and not args.traces:
        parser.error("--export 需要 --traces")
    data = project(args.traces) if args.traces else DATA.read_text(encoding="utf-8")
    audit(data)
    if args.export:
        with args.export.open("x", encoding="utf-8", newline="") as handle:
            handle.write(data)
    elif args.traces:
        check(data == DATA.read_text(encoding="utf-8"), "本地轨迹与公开 CSV 不一致")
