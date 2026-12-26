"""无需权重或私有轨迹即可核验的封板断言。"""
import json
from pathlib import Path
from statistics import mean, pstdev

import pytest

from scripts.audit_pairs import DATA, METRICS, ONLINE, audit, paired, read_rows

ROOT = Path(__file__).resolve().parents[1]


def snapshot(folder):
    return {p.parent.name: json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*/metrics.json")}


def test_versioned_snapshots():
    current = snapshot(METRICS)
    old = snapshot(ROOT / "evidence" / "reports_rejudged")
    assert len(old) == 78 and len(current) == 98
    assert sum(m["n_tasks"] for m in current.values()) == 18690
    assert all(m["evaluation_version"] == "turn-scoped-v1" for m in current.values())
    changes = {n: round((current[n]["task_success_rate"] - m["task_success_rate"]) * m["n_tasks"])
               for n, m in old.items() if current[n]["task_success_rate"] != m["task_success_rate"]}
    assert changes == {"g_a_eval": 1, "g_a_hotel": 3, "g_b_eval": 1,
                       "test_ecommerce_2b_baseline": 1, "test_hotel_2b_baseline": 1}
    for prefix, avg, sd in (("test_d_s", "96.9%", "3.0%"), ("test_hotel_d_s", "51.8%", "2.8%")):
        vals = [current[prefix + str(i)]["task_success_rate"] for i in range(3)]
        assert (f"{mean(vals):.1%}", f"{pstdev(vals):.1%}") == (avg, sd)


def test_paired_evidence():
    text = DATA.read_text(encoding="utf8")
    audit(text)
    runs = read_rows(text)
    for n, expected in zip(ONLINE[1:], [(8, 7, -4.67, 6), (7, 25, -19.33, -4.67),
                                       (7, 3, -1.33, 6.67), (9, 0, 2.67, 10)], strict=True):
        up, down, _, low, high = paired(runs[ONLINE[0]], runs[n])
        assert (up, down, round(low, 2), round(high, 2)) == expected
    with pytest.raises(ValueError):
        paired(runs[ONLINE[0]], {})
    with pytest.raises(ValueError):
        read_rows(text + text.splitlines()[1] + "\n")


def test_figure_inputs_agree_with_readme():
    from scripts.make_figures import main_scores

    seen, unseen = main_scores(ROOT / "evidence" / "turn-scoped-v1")
    assert [round(100 * x, 1) for x in seen] == [52, 60.7, 86.7, 97.8, 91.1, 94.4]
    assert [round(100 * x, 1) for x in unseen] == [56, 61.3, 85.8, 96.2, 88.4, 88.4]
    previous, _ = main_scores(ROOT / "evidence" / "reports_rejudged")
    assert [round(100 * x, 1) for x in previous[:2]] == [51.3, 60.0]
