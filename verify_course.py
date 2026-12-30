"""Offline verification from the repository root. No model, network or pip needed."""
import argparse
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
ORDER = ROOT / "rsi-agent-4b"
TOOLS = ROOT / "rsi-agent-bfcl"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def restore_web_files():
    # Large collections of evidence are stored in two archives for GitHub web uploads.
    packages = {'order-data.zip': '2a626c5bcfd1342197717b70a073d32c0755df6bd6d977c099c3a5af5e65d81c', 'bfcl-data.zip': 'acd986ffcc0710b00e5da0b407345a2d866c5c067a91a52357023dd206e2495b'}
    for filename, expected in packages.items():
        archive = ROOT / filename
        require(archive.is_file() and sha(archive) == expected, f"Missing or incorrect data file: {filename}")
        with zipfile.ZipFile(archive) as bundle:
            for item in bundle.infolist():
                rel = Path(item.filename)
                dest = ROOT / rel
                require(not rel.is_absolute() and '..' not in rel.parts and
                        dest.resolve().is_relative_to(ROOT) and not dest.is_symlink(),
                        f"Unexpected path in {filename}: {rel}")
                if dest.exists():
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                content = bundle.read(item)
                with dest.open("xb") as stream:
                    stream.write(content)
    print("RESTORED  Order and BFCL materials ready", flush=True)


def prepare():
    """Restore archives without replacing any divergent local evidence."""
    restore_web_files()
    index = read(ROOT / "archives.json")
    bundle = ROOT / "third_party/mpmath-1.3.0-source.zip"
    require(sha(bundle) == index["mpmath_zip_sha256"], "Dependency archive mismatch")
    with zipfile.ZipFile(bundle) as package:
        for name in package.namelist():
            dest = TOOLS / ".deps" / name
            require(name.startswith("mpmath/") and dest.resolve().is_relative_to(TOOLS / ".deps"),
                    "Unexpected dependency path")
            content = package.read(name)
            if dest.exists():
                require(dest.read_bytes() == content, f"Local dependency differs: {name}")
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("xb") as f:
                    f.write(content)
    for rel, spec in index["logs"].items():
        dest = ROOT / rel
        require(dest.name == "responses.jsonl" and dest.resolve().is_relative_to(TOOLS),
                "Unexpected archive path")
        source = dest.with_suffix(".jsonl.gz")
        require(sha(source) == spec["gzip_sha256"], f"Compressed log mismatch: {rel}")
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                part = Path(tmp) / dest.name
                with gzip.open(source, "rb") as inp, part.open("xb") as out:
                    shutil.copyfileobj(inp, out, 1024 * 1024)
                require(part.stat().st_size == spec["bytes"] and sha(part) == spec["sha256"],
                        f"Restored log mismatch: {rel}")
                part.rename(dest)
        require(sha(dest) == spec["sha256"], f"Local log differs, left untouched: {rel}")
    print(f"PREPARED  mpmath 1.3.0, {len(index['logs'])} logs checked", flush=True)


def run(folder, *args):
    label = f"{folder.name} / {' '.join(map(str, args))}"
    print("CHECK ", label, flush=True)
    result = subprocess.run([sys.executable, "-E", "-s", "-S", "-X", "utf8", *args],
                            cwd=folder, capture_output=True, encoding="utf8", errors="replace")
    if result.returncode:
        print(result.stdout[-2000:], result.stderr[-3000:], file=sys.stderr)
        raise RuntimeError(f"Failed: {label}")
    if args[0] == "-m":
        match = re.search(r"Ran (\d+) tests?", result.stderr)
        require(match and int(match[1]) > 0 and "OK" in result.stderr, "No tests detected")
        print(f"PASS   {match[1]} tests")
    return result.stdout


def check_order():
    run(ORDER, "-m", "unittest", "-q")
    with tempfile.TemporaryDirectory() as tmp:
        run(ORDER, "drift_analysis.py", "--output", tmp)
        result = read(Path(tmp) / "drift_results.json")
        require(result == read(ORDER / "drift_results.json"), "Order summary mismatch")
    metrics = json.loads(run(ORDER, "report_checks.py"))
    require(metrics == read(ORDER / "evidence/report_metrics.json"), "Paper metrics mismatch")
    print("ORDER ", result["accounting"])
    # Independently link training, retirement, validation and actual held-out policies.
    root = ORDER / "reference/run5"
    for mode, scores in result["results"].items():
        for seed in scores["seeds"]:
            folder = root / seed / mode
            initial, adapt, rebuild = [read(folder / phase / "learning.json")
                                       for phase in ("acquire", "adapt", "rebuild")]
            policies = read(folder / "policies.json")
            require(initial["history"][0]["memory"] == rebuild["history"][0]["memory"] == {},
                    "Expected empty initial experience")
            require(initial["final"] == adapt["history"][0]["memory"] == policies["frozen"],
                    "Acquired memory not inherited")
            require(adapt["pruned"] == policies["discard"] and adapt["final"] == policies["repair"]
                    and rebuild["final"] == policies["reset"], "Policy does not match training")
            require(adapt["retired"] and adapt["pruned"] ==
                    {k: v for k, v in initial["final"].items() if k not in adapt["retired"]},
                    "Retirement changed unrelated entries")
            for phase in (initial, adapt, rebuild):
                memory = dict(phase["pruned"])
                for r in phase["rounds"]:
                    if r["gate"]["accept"]:
                        require(r["gate"]["confirmed"] and not r["gate"]["lost"], "Invalid acceptance")
                        memory.update(r["candidate"])
                require(memory == phase["final"], "Cannot reconstruct memory from decisions")
            if mode == "numeric" and seed == "51001":
                for name, phase in (("acquire", initial), ("adapt", adapt)):
                    print(name, "validation", [h["validation"]["solved"] for h in phase["history"]])
                print("retired", adapt["retired"])
                for r in adapt["rounds"]:
                    print("proposed", r["candidate"], "gate", r["gate"])
        total = scores["pooled"]["total"]
        print(mode, {k: f"{v['ok']}/{v['n']}" for k, v in total.items()})


def check_skills():
    run(TOOLS, "-m", "unittest", "-q", "test_adapter", "test_v2", "test_resume",
        "test_v3", "test_v4", "test_v5", "test_v6")
    cases = read(TOOLS / "v4_cases.json")
    splits = read(TOOLS / "v4_design.json")["splits"]
    groups = [{cases[k]["pair_group"] for k in ids} for ids in splits.values()]
    require(all(a.isdisjoint(b) for a, b in itertools.combinations(groups, 2)), "V4 split overlap")
    expanded = {r["pair_group"] for r in read(TOOLS / "v5_cases.json").values()}
    require(not expanded.intersection(set.union(*groups)), "V4 / V5 pair overlap")
    for seed in (17, 29, 43):
        path = TOOLS / f"reference/v4-seed{seed}"
        run(TOOLS, "v4_verify.py", "--run", path)
        trace = read(path / "learning.json")
        history = trace["history"]
        require(not history[0]["library"], "Expected empty initial skill library")
        for i, e in enumerate(trace["events"], 1):
            before, after = history[i-1]["library"], history[i]["library"]
            if e.get("gate", {}).get("accept"):
                require(e["source_case"] in splits["learn"], "Skill source outside learning split")
                source = path / f"round-{i}/exploration" / (e["source_case"]+"-"+e["source_policy"]+".json")
                require(read(source)["recovery_success"], "Invalid source trajectory")
                change = e["change"]
                require(after == {**before, change["id"]: change["new"]}, "Library update mismatch")
                inherited = path / f"round-{i}/inherited-learning"
                require(any(read(inherited / (u + ".json"))["skill_used"] == change["id"]
                            for u in splits["learn"]), "Accepted skill never reused")
            else:
                require(before == after, "Rejected candidate changed library")
        require(history[-1]["library"] == trace["library"] == read(path / "frozen.json")["library"],
                "Frozen library mismatch")
        print(f"V4 seed {seed}", "validation", [h["validation"]["correct"] for h in history],
              "skills", [len(h["library"]) for h in history])
    for version in ("v4", "v5", "v6"):
        if version != "v4":
            run(TOOLS, version + "_verify.py")
        with tempfile.TemporaryDirectory() as tmp:
            run(TOOLS, version + "_analysis.py", "--out", tmp)
            name = version + "_results.json"
            actual = read(Path(tmp) / name)
            require(actual == read(TOOLS / name), f"{name} mismatch")
            if version == "v4":
                print("V4 recovery", {k: (v["recovered"], v["recoverable_n"])
                       for k, v in actual["runs"][0]["results"]["summary"].items()})
            else:
                print(version, "frozen skill recovery", {k: (v["passed"], v["n"])
                       for k, v in actual["local"]["recoverable_error"].items()},
                      "strict full tasks", {k: (v["strict_passed"], v["n"]) for k,v in actual["full"].items()})


def check_replication():
    """Compare the two archived live reruns with matching original conditions."""
    live = ROOT / "replication"
    run(ROOT, "order_demo.py", "--verify", live / "order")
    run(TOOLS, "v4_verify.py", "--run", live / "skills")
    ref = ORDER / "reference/run5/51001/numeric"
    for name in ("acquire/learning.json", "adapt/learning.json"):
        require(read(ref / name) == read(live / "order" / name), name)
    for name in ("learning_cases.json", "test_cases.json"):
        require(read(ref.parent / name) == read(live / "order" / name), name)
    with (ref / "test.jsonl").open(encoding="utf8") as f:
        original = {x["id"]: x["rows"] for x in map(json.loads, f) if x["variant"] == 0}
    def actions(row):
        return [(t["prompt_sha256"], t["key"], t["advice"], t["call"], t["feedback"])
                for t in row["trace"]]
    rows = read(live / "order/test.json")
    require(len(rows) == len(original) == 32, "Wrong order test size")
    for arm in ("frozen", "repair"):
        require({x[arm]["id"] for x in rows} == set(original), "Rerun task IDs differ")
        for x in rows:
            new = x[arm]
            old = original[new["id"]][arm]
            require(actions(old) == actions(new) and all(old[k] == new[k] for k in
                    ("ok", "qty_end", "writes", "verified", "steps")), "Rerun trajectory mismatch")
    print("Order repeat", read(live / "order/scores.json"))
    ref = TOOLS / "reference/v4-seed17"
    for name in ("learning.json", "frozen.json", "results.json", "protocol.json"):
        require(read(ref / name) == read(live / "skills" / name), name)
    def responses(folder):
        with (folder / "responses.jsonl").open(encoding="utf8") as f:
            return [(r["request"], r["response"]["raw"], r["cache_hit"]) for r in map(json.loads, f)]
    require(responses(ref) == responses(live / "skills"), "Rerun model outputs differ")
    test = [p.relative_to(ref) for p in ref.glob("test-*/*.json") if p.name != "summary.json"]
    require(len(test) == 45 and all(read(ref / f) == read(live / "skills" / f) for f in test),
            "Rerun skill test mismatch")
    print("MATCH  64 order trajectories and 45 skill test episodes from separate recorded reruns")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare", action="store_true", help="Restore logs and dependencies only")
    group.add_argument("--history", action="store_true", help="Also replay the earlier studies")
    args = parser.parse_args()
    print("Offline replay only. No model inference. Python", sys.version.split()[0], flush=True)
    prepare()
    if args.prepare:
        return
    check_order()
    check_skills()
    check_replication()
    if args.history:
        run(ORDER, "verify.py", "reference/run1")
        for seed in (2, 3):
            run(ORDER, "guided.py", "--verify", f"reference/run{seed}")
        run(ORDER, "multistep.py", "--verify", "reference/run4")
        for script in ("verify.py", "v2_verify.py", "v3_verify.py"):
            run(TOOLS, script)
    print("COURSE VERIFIED - offline replay, updates and reported metrics matched.")


if __name__ == "__main__":
    main()
