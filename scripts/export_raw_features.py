"""Export NeMo's encoder inputs as flat vectors (Exp 2 / Exp 3 raw-input baselines).

Runs the repo's own netFoundTokenizer exactly as inference does (payload stripped,
NeMo-small config), then pads every flow to max_bursts x max_burst_length positions
(12 x 73, CLS included) and flattens. No encoder is involved.

Outputs (np.savez_compressed):
  <out_prefix>_full.npz : per position input_ids, direction, bytes, pkt_count, iats
                          + protocol + per-burst presence mask
  <out_prefix>_meta.npz : per burst (CLS position) direction, bytes, pkt_count, iats
                          + protocol + per-burst presence mask; no header tokens
Each file holds X (float32) and y (str labels).
"""
import argparse
import os
import sys

import numpy as np
from datasets import load_dataset

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from netFoundConfigs import CONFIG_SIZES  # noqa: E402
from modules.netFoundTokenizer import netFoundTokenizer  # noqa: E402

POSITION_FIELDS = ["input_ids", "direction", "bytes", "pkt_count", "iats"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Arrow file or directory of Arrow files")
    ap.add_argument("--out_prefix", required=True)
    ap.add_argument("--max_flows", type=int, default=None)
    args = ap.parse_args()

    for suffix in ("_full.npz", "_meta.npz"):
        if os.path.exists(args.out_prefix + suffix):
            sys.exit(f"refusing to overwrite {args.out_prefix + suffix}")

    if os.path.isdir(args.input):
        ds = load_dataset("arrow", data_dir=args.input, split="train")
    else:
        ds = load_dataset("arrow", data_files=args.input, split="train")
    if args.max_flows:
        ds = ds.select(range(min(args.max_flows, len(ds))))

    config = CONFIG_SIZES["small"]()
    tokenizer = netFoundTokenizer(config=config)
    tokenizer.pretraining = True      # as src/netFoundInference.py: keep labels as strings
    tokenizer.raw_labels = True
    tok = ds.map(tokenizer, batched=True, remove_columns=["burst_tokens", "directions", "counts"])

    B, L = config.max_bursts, config.max_burst_length
    n = len(tok)
    full = np.zeros((n, len(POSITION_FIELDS) * B * L + 1 + B), dtype=np.float32)
    meta = np.zeros((n, 4 * B + 1 + B), dtype=np.float32)
    for i, ex in enumerate(tok):
        nb = len(ex["input_ids"])
        mask = np.zeros(B, dtype=np.float32)
        mask[:nb] = 1
        blocks = []
        for f in POSITION_FIELDS:
            arr = np.zeros((B, L), dtype=np.float32)
            for b, burst in enumerate(ex[f][:B]):
                arr[b, : len(burst)] = burst[:L]
            blocks.append(arr)
        full[i] = np.concatenate([a.ravel() for a in blocks] + [[ex["protocol"]], mask])
        # metadata is constant within a burst; take it at the CLS position (index 0)
        meta[i] = np.concatenate([a[:, 0] for a in blocks[1:]] + [[ex["protocol"]], mask])

    y = np.asarray([str(l) for l in tok["labels"]])
    np.savez_compressed(args.out_prefix + "_full.npz", X=full, y=y)
    np.savez_compressed(args.out_prefix + "_meta.npz", X=meta, y=y)
    labels, counts = np.unique(y, return_counts=True)
    print(f"flows={n} full={full.shape} meta={meta.shape} classes={len(labels)}")
    print(dict(zip(labels.tolist(), counts.tolist())))


if __name__ == "__main__":
    main()
