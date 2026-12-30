"""Recompute the course paper's additional analyses from local records.

Run python -X utf8 report_checks.py from any directory. This read-only check
uses archived trajectories, not a fresh model run. Use drift_analysis.py for
the full round-5 verification and drift_demo.py --live for new inference.
"""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path

from world import Case
from drift_world import Revised, SEEDS
from drift_analysis import LABEL, commands, model_cost
from drift_demo import show
from test_drift import minimum_steps

ROOT = Path(__file__).resolve().parent
REF = ROOT / "reference"
RUN = REF / "run5"


def load(file):
    return json.loads(file.read_text(encoding="utf-8"))


def rows(file):
    with file.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def early(mode):
    counts = Counter()
    misses = []
    for i in (2, 3):
        folder = REF / f"run{i}" / mode
        groups = {name: {r["case"]["uid"]: r for r in rows(folder / f"test-{name}.jsonl")}
                  for name in ("base", "reminder", "memory")}
        base, hint, mem = groups.values()
        assert base.keys() == hint.keys() == mem.keys() and len(base) == 56
        for uid, item in mem.items():
            assert item["request"] == hint[uid]["request"] == base[uid]["request"]
            counts["n"] += 1
            for name, group in groups.items():
                counts[name] += int(group[uid]["ok"])
            if item["ok"] != hint[uid]["ok"]:
                counts["gains" if item["ok"] else "losses"] += 1
                if not item["ok"] and not any(t["advice"] for t in item["trace"]):
                    assert commands(item) == commands(base[uid])
                    misses.append(uid)
    return {"paired": dict(counts), "losses_without_advice": misses}


def ablation(mode):
    totals = Counter()
    per_seed = {}
    for seed in (41001, 41002):
        batch = list(rows(REF / "run4" / str(seed) / mode / "test.jsonl"))
        assert len(batch) == 56
        for group in batch:
            assert len({r["case"]["uid"] for r in group.values()}) == 1
        per_seed[str(seed)] = {arm: sum(r[arm]["ok"] for r in batch) for arm in batch[0]}
        totals.update(per_seed[str(seed)])
    return {"per_seed": per_seed, "total": dict(totals)}


def spot_check(archived):
    """Verify the six saved transcripts, without treating replay as new inference."""
    raw = (ROOT / "evidence" / "spotcheck5.txt").read_text(encoding="utf-8")
    normalized = lambda s: "\n".join(v.rstrip() for v in s.splitlines())
    assert raw.startswith("test-51001-025 ") and raw.count("与存档命令、反馈和判分一致 True") == len(LABEL)
    output = StringIO()
    with redirect_stdout(output):
        for arm in LABEL:
            show(arm, archived[arm])
            print("与存档命令、反馈和判分一致 True")
    assert normalized(output.getvalue()) in normalized(raw)
    moves = sum(len(archived[a]["trace"]) for a in LABEL)
    assert raw.rstrip().endswith(f"独立调用模型 {moves} 次")
    return moves


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so that all checks stay enabled.")
    bank = {c["uid"]: c for s in SEEDS for c in load(RUN / str(s) / "test_cases.json")}
    assert len(bank) == 96
    lengths = [minimum_steps(Revised, Case(**c)) for c in bank.values()]
    results = {
        "scenario_groups": Counter(c["group"] for c in bank.values()),
        "operations": Counter(c["op"] for c in bank.values()),
        "stock_operations": Counter(c["op"] for c in bank.values() if "stock" in c["faults"]),
        "max_shortest_feasible_steps": max(lengths),
        "acceptance_by_phase": {p: Counter() for p in ("acquire", "adapt", "rebuild")},
        "acceptance_total": Counter(),
    }
    for mode in ("numeric", "descriptive"):
        outcomes = {a: Counter() for a in LABEL}
        paired = Counter()
        advice = Counter()
        cost = {}
        seen = set()
        outcomes_by_case = {}
        for seed in SEEDS:
            folder = RUN / str(seed) / mode
            phases = {}
            for phase, counts in results["acceptance_by_phase"].items():
                path = folder / phase
                learn = load(path / "learning.json")
                phases[phase] = learn
                for trial in learn["rounds"]:
                    g = trial["gate"]
                    kind = ("rejected" if not g["accept"] else "gained" if g["gained"]
                            else "saved_steps" if g["saved"] > 0 else "tied")
                    if kind == "tied":
                        assert not g["lost"] and g["saved"] == 0
                    counts[kind] += 1
                    results["acceptance_total"][kind] += 1
            assert phases["adapt"]["final"] == phases["rebuild"]["final"]
            cost[str(seed)] = {p: model_cost(folder / p, phases[p]) for p in ("adapt", "rebuild")}
            if seed == 51001 and mode == "numeric":
                results["validation_example"] = {
                    p: [x["validation"]["solved"] for x in phases[p]["history"]]
                    for p in ("acquire", "adapt")}
                results["recovery_probes"] = [r["log"][-1] for r in phases["adapt"]["rounds"][0]["probes"]
                                               if r["id"] == "devB-51001-003"]
            for ex in rows(folder / "test.jsonl"):
                uid, variant, group = ex["id"], ex["variant"], ex["rows"]
                assert (uid, variant) not in seen
                seen.add((uid, variant))
                c = bank[uid]
                stock = "stock" in c["faults"]
                for arm, row in group.items():
                    for what in ("all", c["op"], "stock" if stock else "other"):
                        outcomes[arm][what + "_n"] += 1
                        outcomes[arm][what + "_ok"] += int(row["ok"])
                repair = group["repair"]
                frozen = group["frozen"]
                assert commands(group["reset"]) == commands(repair)
                notes = [t for t in repair["trace"] if t["advice"]]
                advice["requests"] += bool(notes)
                advice["steps"] += len(notes)
                advice["followed"] += sum(t["call"] == t["advice"] for t in notes)
                if not repair["ok"]:
                    advice["steps_on_failed_requests"] += len(notes)
                paired["gained"] += repair["ok"] and not frozen["ok"]
                paired["lost"] += frozen["ok"] and not repair["ok"]
                if stock:
                    key = "E27/0" if mode == "numeric" else "STALE_stock/0"
                    paired["repeated_stale_action"] += sum(
                        t["key"] == key and t["call"] == "inventory" for t in frozen["trace"]) >= 2
                outcomes_by_case.setdefault(uid, {})[variant] = repair["ok"]
                if (mode, uid, variant) == ("numeric", "test-51001-025", 0):
                    results["spotcheck_calls"] = spot_check(group)
        assert seen == {(uid, v) for uid in bank for v in (0, 1)}
        wording = Counter(("both" if x[0] and x[1] else "explicit_only" if x[0]
                           else "goal_only" if x[1] else "neither") for x in outcomes_by_case.values())
        results[mode] = {"runs2_3": early(mode), "run4": ablation(mode), "run5": outcomes,
                         "repair_vs_frozen": paired, "repair_advice": advice,
                         "paired_wording": wording, "cost_by_seed": cost}
    print(json.dumps(results, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
