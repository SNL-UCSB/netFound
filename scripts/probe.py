"""Linear / XGBoost probe used for every row of the IEF and downstream tables.

Input: an .npz from scripts/export_raw_features.py (X, y) or the pickle
(embeddings, labels) written by src/netFoundInference.py.

Protocol (fixed for all rows; closest to Table 5 when checked on the released NeMo-small):
  - lr : sklearn LogisticRegression defaults (max_iter raised), unscaled features
  - xgb: XGBClassifier(n_estimators=300, tree_method="hist")
  - rf : RandomForestClassifier(n_estimators=300), seeded per split
  - 80/20 stratified holdout, seeds 0..4, report mean and std
  - --task ief : four binary tasks, baseline vs {cc, aqm, cross, everything};
                 F1 on the changed class (Table 5 columns CC, AQM, CTP, All)
  - --task multiclass : weighted F1 and accuracy over all classes (VPN, Crossmarket)
Appends one JSON line per (task, metric) to --results.
"""
import argparse
import json
import os
import pickle

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

IEF_TASKS = {"CC": "cc", "AQM": "aqm", "CTP": "cross", "All": "everything"}
SEEDS = range(5)


def load(path):
    if path.endswith(".npz"):
        d = np.load(path, allow_pickle=False)
        return d["X"].astype(np.float32), np.asarray(d["y"]).astype(str)
    emb, labels = pickle.load(open(path, "rb"))
    X = emb.numpy() if hasattr(emb, "numpy") else np.asarray(emb)
    return X.astype(np.float32), np.asarray(labels).astype(str)


def make_model(name, n_classes, seed=0):
    if name == "lr":
        return LogisticRegression(max_iter=5000)
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed)
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=300, tree_method="hist", n_jobs=-1,
                         objective="binary:logistic" if n_classes == 2 else "multi:softprob")


def holdout(X, y, model, metric):
    scores = []
    for seed in SEEDS:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
        pred = make_model(model, len(np.unique(y)), seed).fit(Xtr, ytr).predict(Xte)
        scores.append(metric(yte, pred))
    return float(np.mean(scores)), float(np.std(scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--model", choices=["lr", "rf", "xgb"], default="lr")
    ap.add_argument("--task", choices=["ief", "multiclass"], required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--row", required=True, help="table row name, e.g. 'NeMo-small (released)'")
    args = ap.parse_args()

    X, y = load(args.input)
    out = []
    if args.task == "ief":
        for col, folder in IEF_TASKS.items():
            m = np.isin(y, ["baseline", folder])
            yy = (y[m] == folder).astype(int)
            mean, std = holdout(X[m], yy, args.model, f1_score)
            out.append({"task": col, "metric": "f1_changed", "mean": mean, "std": std, "n": int(m.sum())})
    else:
        yy = LabelEncoder().fit_transform(y)
        for name, fn in {"weighted_f1": lambda a, b: f1_score(a, b, average="weighted"),
                         "accuracy": accuracy_score}.items():
            mean, std = holdout(X, yy, args.model, fn)
            out.append({"task": "multiclass", "metric": name, "mean": mean, "std": std,
                        "n": len(yy), "classes": int(len(np.unique(yy)))})

    os.makedirs(os.path.dirname(os.path.abspath(args.results)), exist_ok=True)
    with open(args.results, "a") as fh:
        for r in out:
            r.update(row=args.row, model=args.model, input=os.path.abspath(args.input),
                     dims=int(X.shape[1]), seeds=len(SEEDS))
            fh.write(json.dumps(r) + "\n")
            print(f"{args.row:40s} {args.model:3s} {r['task']:10s} {r['metric']:12s} "
                  f"{r['mean']:.3f} ± {r['std']:.3f}")


if __name__ == "__main__":
    main()
