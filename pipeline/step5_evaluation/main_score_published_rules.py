"""Table: the paper's saved predictions re-scored with the match rules of three published studies.

From the IDE: edit the SETTINGS block below and press Run (or F5).
From the command line, flags override the settings:
    python pipeline/step5_evaluation/main_score_published_rules.py --config configs/figures.paper8.json

For each run of the config's runs list, on the full test set and on Control, C04, C02 and C03:
Roosjen et al. (PR-AUC, centre within 50 px, and a size-scaled 0.66 x sqrt(wh) version), Bjerge et al.
(best F1 at IoU > 0.25) and Onal and Chen (AP50 on COCO-small flies). See detection/published_rules.py.
Nothing is re-run: the predictions each run saved are read back. First, the same matcher at IoU >= 0.5
must reproduce every run's saved best F1, P, R, confidence and AP50; if any differs, it stops.
Writes <names.published_rules>.csv to the config's save_dir and prints the full-test table.
"""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # the repository root
sys.path.insert(0, str(ROOT))                # so the project packages import when this file is run directly

from common.config import load_config  # noqa: E402
from detection.figure_runs import figure_settings  # noqa: E402
from detection.published_rules import TOLERANCE, load_run, reproduction_check, score_run  # noqa: E402

# ============================================================================ SETTINGS
CONFIG_PATH = ROOT / "configs" / "figures.paper8.json"
# =====================================================================================


def main():
    parser = argparse.ArgumentParser(description="Saved predictions re-scored with published match rules.")
    parser.add_argument("--config", default=str(CONFIG_PATH))
    args = parser.parse_args()
    s, output_dir, save_dir = figure_settings(load_config(args.config))
    name = s["names"].get("published_rules", "published_rules")

    print("Reproduction check: same matcher, IoU >= 0.5, vs saved best F1 (paper_rows.csv)")
    loaded, failures = {}, []
    for r in s["runs"]:
        items, saved = load_run(output_dir / r["run"])
        loaded[r["run"]] = items
        checks = reproduction_check(items, saved)
        bad = {k: v for k, v in checks.items() if abs(v[0] - v[1]) > TOLERANCE}
        print(f"  {r['model']:<10} {r['stage']:<20} "
              + "  ".join(f"{k} {a:.3f}/{b:.3f}" for k, (a, b) in checks.items()) + ("   MISMATCH" if bad else "   ok"))
        if bad:
            failures.append((r["run"], bad))
    if failures:
        raise SystemExit(f"Reproduction failed for {len(failures)} run(s): {failures}. Nothing scored.")

    rows = [row for r in s["runs"] for row in score_run(loaded[r["run"]], r["model"], r["stage"], r["run"])]
    save_dir.mkdir(parents=True, exist_ok=True)
    out = save_dir / f"{name}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    full = [row for row in rows if row["group"] == "Full test"]
    print(f"\nFull test set ({full[0]['frames']} frames, {full[0]['flies']} flies, {full[0]['small flies']} small)")
    print(f"{'Model':<10} {'Training set':<20} {'R 50px':>7} {'R 0.66s':>8} {'B F1':>6} {'B P':>6} {'B R':>6} "
          f"{'B conf':>7} {'O AP50S':>8} {'AP50':>6}")
    for row in full:
        print(f"{row['model']:<10} {row['stage']:<20} {row['Roosjen PR-AUC (50 px)']:>7.3f} "
              f"{row['Roosjen PR-AUC (0.66 sqrt(wh))']:>8.3f} {row['Bjerge F1 (IoU>0.25)']:>6.3f} "
              f"{row['Bjerge P']:>6.3f} {row['Bjerge R']:>6.3f} {row['Bjerge conf']:>7.3f} "
              f"{row['Onal AP50 small']:>8.3f} {row['Ours AP50 (IoU>=0.5)']:>6.3f}")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
