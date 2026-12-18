import hashlib
import json
import math
from pathlib import Path
import re

FILES = {
    "goal": ("libero_goal_seed7.json", 100),
    "para": ("libero_para_seed7/summary.json", 100),
    "plus": ("plus_seed7/summary.json", 410),
}


def validate(folder, name):
    path, n = FILES[name]
    p = Path(folder) / path
    j = json.loads(p.read_text())
    k = j["total_successes"]
    if j["total_episodes"] != n or not j.get("complete", True) or not (0 <= k <= n) or j.get("seed", 7) != 7:
        raise ValueError(name + " incomplete")
    if "Caught exception:" in (Path(folder) / (name + ".log")).read_text(errors="replace"):
        raise ValueError(name + " rollout errors")
    if name == "plus":
        cases = [json.loads(line) for line in (p.parent / "episodes.jsonl").read_text().splitlines()]
        if len(cases) != n or len({x["official_id"] for x in cases}) != n or sum(x["success"] for x in cases) != k:
            raise ValueError("Plus ledger mismatch")
    return {"episodes": n, "successes": k, "rate": k / n, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


def training(log, start, target):
    txt = Path(log).read_text(errors="replace")
    rows = re.findall(r"Step (\d+): (differential_evaluated=[^\n\r]+)", txt)
    if f"RESTORED_STEP {start}" not in txt or [int(i) for i, _ in rows] != list(range(start, target)):
        raise ValueError("unexpected step range")
    values = [{k: float(v) for k, v in re.findall(r"(\w+)=([-+\d.eE]+|nan|inf)", line)} for i, line in rows]
    if not all("loss" in x and "grad_norm" in x and all(math.isfinite(v) for v in x.values()) for x in values):
        raise ValueError("invalid metrics")
    tail = values[-500:]
    return {k: sum(x[k] for x in tail) / len(tail) for k in tail[0]}
