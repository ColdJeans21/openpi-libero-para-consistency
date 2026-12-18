# Chinese report prose preserves native punctuation.
# ruff: noqa: RUF001
"""Integrate complete matched-state R3 evidence into the local report and paper."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METRICS = ["individual", "canonical", "paraphrase", "both_targets", "all_four", "wrong_target_end"]


def vector(rows):
    canonical = [r for r in rows if r["wording"] == "canonical"]
    paraphrase = [r for r in rows if r["wording"] == "paraphrase"]
    return np.array(
        [
            np.mean([r["success"] for r in rows]),
            np.mean([r["success"] for r in canonical]),
            np.mean([r["success"] for r in paraphrase]),
            float(all(r["success"] for r in canonical)),
            float(all(r["success"] for r in rows)),
            np.mean([r["wrong_goal_at_end"] for r in rows]),
        ]
    )


def analyze(folder):
    receipt = json.loads((folder / "paired_audit_verified.json").read_text())
    if not receipt.get("verified") or receipt["identical_initial_states"] != 40:
        raise ValueError("paired scene audit is not complete")
    records = {}
    for name in ["teacher", "r3"]:
        summary = json.loads((folder / name / "summary.json").read_text())
        if not summary["complete"] or summary["total_episodes"] != 160:
            raise ValueError("need the complete 160-case test split per model")
        records[name] = {
            r["case_id"]: r for r in map(json.loads, (folder / name / "episodes.jsonl").read_text().splitlines())
        }
        if len(records[name]) != 160:
            raise ValueError("duplicate or missing cases")
        if summary.get("total_successes") != sum(bool(r["success"]) for r in records[name].values()):
            raise ValueError("summary and episode success counts differ")
    if set(records["teacher"]) != set(records["r3"]):
        raise ValueError("test identities differ")
    for case, first in records["teacher"].items():
        second = records["r3"][case]
        for key in [
            "initial_observation_sha256",
            "manifest_sha256",
            "instruction",
            "state_index",
            "pair_id",
            "wording",
            "target_index",
        ]:
            if first[key] != second[key]:
                raise ValueError("unmatched " + key)
    groups = {}
    for r in records["teacher"].values():
        groups.setdefault((r["pair_id"], r["state_index"]), []).append(r["case_id"])
    identities = sorted(groups)
    if len(identities) != 40 or any(len(v) != 4 for v in groups.values()):
        raise ValueError("incomplete state groups")
    values = {
        name: np.array([vector([records[name][case] for case in groups[key]]) for key in identities])
        for name in records
    }
    rng = np.random.default_rng(7)
    sampled = []
    for family in sorted({key[0] for key in identities}):
        indices = [i for i, key in enumerate(identities) if key[0] == family]
        if len(indices) != 20:
            raise ValueError("wrong family size")
        sampled.append(rng.choice(indices, (10000, 20), replace=True))
    indices = np.concatenate(sampled, axis=1)
    diffs = values["r3"] - values["teacher"]
    bootstrap = diffs[indices].mean(axis=1) * 100
    lower, upper = np.quantile(bootstrap, [0.025, 0.975], axis=0)
    result = {
        "episodes_per_model": 160,
        "physical_states": 40,
        "evaluation_seed": 7,
        "training_seed": 42,
        "bootstrap_repeats": 10000,
        "interval_scope": "paired state bootstrap stratified by family, conditional on these two trained checkpoints",
        "metrics": {},
        "per_family": {},
    }
    for i, metric in enumerate(METRICS):
        result["metrics"][metric] = {
            "teacher": float(values["teacher"][:, i].mean()),
            "r3": float(values["r3"][:, i].mean()),
            "delta_pp": float(diffs[:, i].mean() * 100),
            "paired_state_ci95_pp": [float(lower[i]), float(upper[i])],
        }
    for family in sorted({key[0] for key in identities}):
        selected = [i for i, key in enumerate(identities) if key[0] == family]
        result["per_family"][family] = {
            m: {k: float(values[k][selected, i].mean()) for k in values} for i, m in enumerate(METRICS)
        }
    a, b = records["teacher"], records["r3"]
    result["paired_cases"] = {
        "gained": sum(not a[k]["success"] and b[k]["success"] for k in a),
        "lost": sum(a[k]["success"] and not b[k]["success"] for k in a),
        "both_success": sum(a[k]["success"] and b[k]["success"] for k in a),
    }
    return result


def integrate(result, folder, paper):
    (folder / "comparison.json").write_text(json.dumps(result, indent=2))
    labels = [
        "Individual success",
        "Canonical success",
        "Paraphrase success",
        "Both-target success",
        "All-four success",
        "Wrong-target completion",
    ]
    rows = []
    for label, key in zip(labels, METRICS, strict=True):
        m = result["metrics"][key]
        rows.append(f"{label} & {100 * m['teacher']:.2f} & {100 * m['r3']:.2f}\\\\")
    table = (
        r"""\begin{table}[t]
\centering
\caption{Complete frozen matched-state test (\%). Each policy executes 160 rollouts. Both-target and all-four success use 40 shared physical states. Wrong-target completion is lower-is-better; all other measures are higher-is-better.}
\label{tab:counterfactual}
\small
\begin{tabular}{lrr}
\toprule
Measure & Teacher & R3\\
\midrule
"""
        + "\n".join(rows)
        + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    )
    (paper / "counterfactual_results.tex").write_text(table)
    m = result["metrics"]
    text = (
        f"On the complete matched-state test, R3 succeeds in {round(m['individual']['r3'] * 160)}/160 cases "
        f"and Teacher in {round(m['individual']['teacher'] * 160)}/160. "
        f"Both-target success changes from {round(m['both_targets']['teacher'] * 40)}/40 to {round(m['both_targets']['r3'] * 40)}/40, "
        f"and all-four success from {round(m['all_four']['teacher'] * 40)}/40 to {round(m['all_four']['r3'] * 40)}/40. "
    )
    for key, label in [("both_targets", "both-target"), ("all_four", "all-four")]:
        z = m[key]
        lo, hi = z["paired_state_ci95_pp"]
        text += f"The {label} difference is {z['delta_pp']:+.2f} percentage points (paired-state 95\\% bootstrap interval [{lo:+.2f}, {hi:+.2f}]). "
    text += (
        "These intervals resample states within the two families and do not measure variability across training seeds. "
        "The models differ in supplemental data and objective, so this test assesses the combined R3 recipe. "
        "It does not isolate the differential term from the verified-label exposure.\n"
    )
    (paper / "counterfactual_analysis.tex").write_text(text)
    rows_md = ["| Measure | Teacher | R3 | Difference (pp), paired-state 95% CI |", "| --- | ---: | ---: | ---: |"]
    for label, key in zip(labels, METRICS, strict=True):
        z = m[key]
        lo, hi = z["paired_state_ci95_pp"]
        rows_md.append(
            f"| {label} | {100 * z['teacher']:.2f}% | {100 * z['r3']:.2f}% | {z['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}] |"
        )
    report = "# R3与Teacher的完整同状态反事实test\n\n" + "\n".join(rows_md)
    report += (
        "\n\n每模型160回合，两个任务族、每族20个物理状态，每状态两目标×两表达。初始图像、物理模型、状态、case_id及噪声协议核对通过。"
        "区间为固定两份训练权重下、按任务族分层的物理状态配对bootstrap（10000次）；不是训练seed方差。"
        "该对照检验R3整体配方，相比Teacher还改变了验证数据曝光，不能单独归因于差分项。\n"
    )
    (ROOT / "reports/R3_COUNTERFACTUAL_VALIDATION_20261219.md").write_text(report)
    csv_path = ROOT / "reports/all_language_experiments.csv"
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        csv_rows = list(reader)
    for row in csv_rows:
        key = {"teacher_consistency_lam1_30k": "teacher", "verified_r3_30k": "r3"}.get(row["run"])
        if key:
            row["cf_paired_target_rate"] = str(m["both_targets"][key])
            row["cf_all_four_rate"] = str(m["all_four"][key])
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)
    md = ROOT / "reports/ALL_EXPERIMENTS_METHODS_AND_RESULTS.md"
    lines = md.read_text().splitlines()
    for i, line in enumerate(lines):
        key = "teacher" if line.startswith("| E07 |") else "r3" if line.startswith("| E25 |") else None
        if key and len(line.split("|")) == 12:
            cells = line.split("|")
            cells[9] = f" {100 * m['both_targets'][key]:.2f}% / {100 * m['all_four'][key]:.2f}% "
            lines[i] = "|".join(cells)
    md.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=ROOT / "reports/r3_counterfactual_20261219")
    parser.add_argument("--paper", type=Path, default=ROOT / ".paper_staging/iros_verified_20261125")
    args = parser.parse_args()
    result = analyze(args.folder)
    integrate(result, args.folder, args.paper)
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
