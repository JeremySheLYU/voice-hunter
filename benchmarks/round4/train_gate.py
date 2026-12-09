"""Train the speech gate and select its cutoff using only training and validation."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from benchmarks.round4.scenes import DATA, cases
from voicehunter.adaptive_speech import WEIGHTS, features

HERE = Path(__file__).resolve().parent
PENALTY = 0.1


def collect(split):
    ids, x, y = [], [], []
    for info, mixture, _ in cases(split):
        ids.append(info["case_id"])
        x.append(features(mixture))
        y.append(int(info["present"]))
    return ids, np.asarray(x, dtype=np.float64), np.asarray(y)


def fit(x, y):
    mean = x.mean(axis=0)
    centred = x - mean
    labels = 2*y - 1.0
    bias0 = labels.mean()
    dual = np.linalg.solve(centred @ centred.T + PENALTY*np.eye(len(x)), labels - bias0)
    coeff = (centred.T @ dual).astype(np.float32)
    return coeff, float(bias0 - mean @ coeff)


def choose_threshold(labels, scores):
    values = np.unique(scores)
    thresholds = np.r_[values.min()-1, (values[:-1]+values[1:])/2, values.max()+1]
    viable = []
    for threshold in thresholds:
        positive = scores >= threshold
        tp = int(sum(positive & (labels == 1)))
        fp = int(sum(positive & (labels == 0)))
        fn = int(sum(~positive & (labels == 1)))
        if fp / sum(labels == 0) <= 0.1:
            f1 = 2*tp / (2*tp+fp+fn)
            viable.append((f1, -fp, threshold))
    return float(max(viable)[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--out", type=Path, default=HERE / "measured")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ids, x, labels = collect("train")
    coef, bias = fit(x, labels)
    val_ids, val, val_labels = collect("validation")
    scores = val @ coef + bias
    threshold = choose_threshold(val_labels, scores)
    np.savez(args.weights, coefficients=coef, bias=bias, threshold=threshold)
    with (args.out/"gate-validation.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("case_id", "present", "score", "accepted"))
        w.writerows(zip(val_ids, val_labels.tolist(), scores.tolist(), (scores >= threshold).astype(int)))
    accepted = scores >= threshold
    result = dict(training_cases=len(ids), validation_cases=len(val_ids), ridge=PENALTY,
                  threshold=threshold, validation_tp=int(sum(accepted & (val_labels==1))),
                  validation_fp=int(sum(accepted & (val_labels==0))),
                  weights_sha256=sha256(args.weights.read_bytes()).hexdigest(),
                  manifest_sha256={name:sha256((DATA/name).read_bytes()).hexdigest()
                                   for name in ("environment.csv","speech.csv")})
    (args.out/"gate-fit.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
