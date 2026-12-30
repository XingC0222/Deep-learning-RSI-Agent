"""Small live reproduction using the study's own fit, simulator and test policy.
One seed, numeric feedback, first wording, frozen and repair only.
Never reads the reference policies or model outputs during live execution.
"""
import argparse
import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "rsi-agent-4b"))
import drift as d
from multistep import Recorder, Playback
from experiment import save, load

SEED = 51001
MODE = "numeric"


def study(out, client):
    seen = d.exclusions()
    bank = {}
    for seed in d.SEEDS:
        bank[seed] = {p: d.cases(seed, p, seen) for p in ("devA", "valA", "devB", "valB")}
    tasks = bank[SEED]
    save(out / "learning_cases.json", {k: [asdict(c) for c in v] for k, v in tasks.items()})

    def fit(phase, suffix, world, memory):
        dev, val = tasks["dev" + suffix], tasks["val" + suffix]
        api = d.Interface(world, dev + val, MODE)
        return d.fit(out / phase, [c.uid for c in dev], [c.uid for c in val],
                     api.episode, api.trial, memory, client)

    first = fit("acquire", "A", d.Order, {})
    adapt = fit("adapt", "B", d.Revised, first["final"])
    policies = {"frozen": first["final"], "repair": adapt["final"]}
    save(out / "policies.json", policies)
    save(out / "sealed.json", {"sources": d.design()["sources"],
                              "demo_sha256": d.digest(Path(__file__)),
                              "learning_files": d.m.hashes(out), "calls": client.count})
    # Generate the first seed's test cases only after both policies are fixed.
    test = d.cases(SEED, "test", seen)
    save(out / "test_cases.json", [asdict(c) for c in test])
    api = d.Interface(d.Revised, test, MODE)
    rows = []
    for case in test:
        decide = d.Memo(client)
        rows.append({a: api.episode(case.uid, 0, mem, decide) for a, mem in policies.items()})
    save(out / "test.json", rows)
    scores = {a: d.counts([r[a] for r in rows]) for a in policies}
    save(out / "scores.json", scores)
    print("Test (single seed, first wording only):", scores, "model calls:", client.count)


def run(out, home, device):
    out.mkdir(parents=True, exist_ok=False)
    with d.server(home, out, device) as llm, (out / "responses.jsonl").open("x", encoding="utf8") as f:
        study(out, Recorder(llm, f))
    save(out / "complete.json", {"files": {p.relative_to(out).as_posix(): d.digest(p)
                                          for p in out.rglob("*.json*")}})


def verify(out):
    manifest = load(out / "complete.json")["files"]
    paths = {p.relative_to(out).as_posix() for p in out.rglob("*.json*")} - {"complete.json"}
    assert paths == set(manifest), "Incomplete file inventory"
    for name, expected in manifest.items():
        assert d.digest(out / name) == expected, name
    rt = load(out / "runtime.json")
    assert rt["model_sha256"] == d.MODEL_SHA and rt["server_sha256"] == d.EXE_SHA
    with tempfile.TemporaryDirectory() as tmp, (out / "responses.jsonl").open(encoding="utf8") as f:
        replay = Playback(f)
        study(Path(tmp), replay)
        assert not f.readline() and replay.count == rt["calls"]
        fresh = d.m.hashes(Path(tmp))
        assert fresh == {k: v for k, v in manifest.items() if k not in ("responses.jsonl", "runtime.json")}
    print("ORDER DEMO VERIFIED", replay.count, "archived calls")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser(description=__doc__)
    option = p.add_mutually_exclusive_group(required=True)
    option.add_argument("--live", type=Path, metavar="NEW_OUTPUT_DIR")
    option.add_argument("--verify", type=Path, metavar="EXISTING_OUTPUT_DIR")
    p.add_argument("--home", type=Path, default=d.DEFAULT_HOME)
    p.add_argument("--device", default="Vulkan0")
    args = p.parse_args()
    if args.live:
        run(args.live, args.home, args.device)
    verify(args.live or args.verify)
