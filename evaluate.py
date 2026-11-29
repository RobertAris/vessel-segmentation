"""Score predicted vessel masks against labels and summarise the scores per patient.

    python evaluate.py DIR RUNS.csv

DIR holds NAME_mask.npy (the predicted boolean mask, as written by segment.py) and NAME_label.npy (the boolean
label) for every run. RUNS.csv has the columns name,patient. Prints five scores in per cent per run, per patient
(the mean of the patient's runs) and as the mean over patients with its 95 % t-interval.

Dice, precision and recall count pixels. clDice is the harmonic mean of the share of the mask's skeleton inside the
label and the share of the label's skeleton inside the mask. Thin-vessel recall is the share of the label's
thin-vessel centreline pixels (train.thin_centreline) that lie inside the mask; a label without such pixels scores 0.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import stats
from skimage.morphology import skeletonize

from train import thin_centreline

KEYS = ("dice", "precision", "recall", "cldice", "thin-vessel recall")


def metrics(mask, label):
    """The five scores, in per cent, of one boolean mask against one boolean label."""
    tp = float((mask & label).sum())
    skeleton_mask, skeleton_label, thin = skeletonize(mask), skeletonize(label), thin_centreline(label) & label
    topology_precision = float((skeleton_mask & label).sum()) / max(float(skeleton_mask.sum()), 1)
    topology_sensitivity = float((skeleton_label & mask).sum()) / max(float(skeleton_label.sum()), 1)
    return {"dice": 200 * tp / max(float(mask.sum() + label.sum()), 1),
            "precision": 100 * tp / max(float(mask.sum()), 1),
            "recall": 100 * tp / max(float(label.sum()), 1),
            "cldice": 200 * topology_precision * topology_sensitivity / max(topology_precision + topology_sensitivity, 1e-12),
            "thin-vessel recall": 100 * float((thin & mask).sum()) / max(float(thin.sum()), 1)}


def interval(values):
    """[low, high] of the 95 % t-interval of the mean; the mean twice when there is no spread to estimate."""
    v = np.asarray(values, float)
    if len(v) < 2 or float(v.std()) == 0:
        return [float(v.mean())] * 2
    return [float(x) for x in stats.t.interval(0.95, len(v) - 1, loc=v.mean(), scale=stats.sem(v))]


def summarise(scores, patients):
    """Per-patient means (runs averaged within the patient) and, over patients, the mean and 95 % interval.

    ``scores`` maps run name to its metrics dictionary; ``patients`` maps run name to patient. Returns
    (per_patient, overall) with per_patient[patient][key] and overall[key] = (mean, low, high).
    """
    groups = {}
    for name, values in scores.items():
        groups.setdefault(patients[name], []).append(values)
    per_patient = {p: {k: float(np.mean([v[k] for v in runs])) for k in KEYS} for p, runs in sorted(groups.items())}
    overall = {}
    for k in KEYS:
        column = [values[k] for values in per_patient.values()]
        overall[k] = (float(np.mean(column)), *interval(column))
    return per_patient, overall


def load_runs(folder, table):
    """Scores of every run of the CSV table, and the patient of each run."""
    with open(table, newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not {"name", "patient"} <= set(rows[0]):
        raise SystemExit("The CSV needs the columns name,patient and at least one row")
    patients = {row["name"]: row["patient"] for row in rows}
    if len(patients) != len(rows):
        raise SystemExit("A run name appears twice in the CSV")
    scores = {}
    for name in patients:
        mask, label = (np.load(Path(folder) / f"{name}_{kind}.npy") for kind in ("mask", "label"))
        if mask.dtype != np.bool_ or label.dtype != np.bool_ or mask.shape != label.shape or mask.ndim != 2:
            raise SystemExit(f"{name}: a 2-D boolean mask and a boolean label of the same shape are required")
        scores[name] = metrics(mask, label)
    return scores, patients


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", help="folder with NAME_mask.npy and NAME_label.npy")
    parser.add_argument("runs", help="CSV with the columns name,patient")
    args = parser.parse_args()
    scores, patients = load_runs(args.folder, args.runs)
    per_patient, overall = summarise(scores, patients)
    header = f"{'':24s}" + "".join(f"{k:>20s}" for k in KEYS)
    print("per run\n" + header)
    for name, values in scores.items():
        print(f"{name:24s}" + "".join(f"{values[k]:20.2f}" for k in KEYS))
    print("\nper patient (runs averaged)\n" + header)
    for patient, values in per_patient.items():
        print(f"{patient:24s}" + "".join(f"{values[k]:20.2f}" for k in KEYS))
    print(f"\nmean over {len(per_patient)} patients, 95 % interval")
    for k in KEYS:
        mean, low, high = overall[k]
        print(f"{k:20s}{mean:8.2f}  [{low:.2f}, {high:.2f}]")


if __name__ == "__main__":
    main()
