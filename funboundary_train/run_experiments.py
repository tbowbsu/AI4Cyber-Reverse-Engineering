"""
Runs every experiment for the report. Train on toybox + zlib, test on lua (code the
model has never seen, compiled with both compilers at O0-O3).

  baseline      ret/padding heuristic, no ML
  E1_handbook   handbook sampling (tail of f + head of f, one boundary per sample)
                + handbook architecture including its Bi-LSTM alignment bug
  E2a_real_orig realistic sliding windows over .text, handbook architecture (bug)
  E2b_real_fix  realistic windows, Bi-LSTM alignment fixed
  E2c_real_wt   realistic windows, fixed, class-weighted loss (handbook Sec. 2.5)
  E3_gcc_only   E2c trained on gcc binaries only -> compare lua-gcc vs lua-clang

Usage: python3 run_experiments.py [--quick]
"""
import json
import os
import pickle
import random
import sys
import time

import numpy as np
import torch

from boundary import (BoundaryNet, evaluate, handbook_samples, heuristic_starts, prf,
                      split_train_val, stream_windows, to_tensors, train)

QUICK = "--quick" in sys.argv
EPOCHS = 2 if QUICK else 12
EPOCHS_HANDBOOK = 2 if QUICK else 25  # ~9k samples vs ~46k, so more passes
CLASS_WEIGHT = 5.0
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)
LOG = open("results/log.txt", "a")


def log(msg):
    print(msg, flush=True)
    LOG.write(msg + "\n")
    LOG.flush()


streams = pickle.load(open("data/streams_ids.pkl", "rb"))
E = np.load("data/embeddings.npy")
train_streams = [s for s in streams if s["project"] != "lua"]
test_streams = [s for s in streams if s["project"] == "lua"]
log(f"train binaries: {len(train_streams)}  test binaries (lua): {len(test_streams)}")

# realistic test windows (non-overlapping, each instruction scored once)
test_real = {s["name"]: to_tensors(*stream_windows(s)) for s in test_streams}
Xte_all = torch.cat([v[0] for v in test_real.values()])
Yte_all = torch.cat([v[1] for v in test_real.values()])


def real_windows(ss):
    X, Y = [], []
    for s in ss:
        x, y = stream_windows(s)
        X += x
        Y += y
    return X, Y


def per_binary(model):
    out = {}
    for s in test_streams:
        X, Y = test_real[s["name"]]
        out[f"{s['compiler']}-{s['opt']}"] = evaluate(model, X, Y)
    return out


def save(model, name):
    state = {k: v for k, v in model.state_dict().items() if not k.startswith("embed.")}
    torch.save({"state": state, "fix": model.fix}, f"models/{name}.pt")


results = {}

# ---------------- baseline ----------------
pred = [p for s in test_streams for p in heuristic_starts(s["insns"])]
gold = [g for s in test_streams for g in s["is_start"]]
results["baseline"] = {"test_real": prf(pred, gold)}
log(f"baseline heuristic: {results['baseline']['test_real']}")


def run(name, Xtr, Ytr, fix, weight, epochs, extra_tests=None):
    log(f"\n=== {name}: {len(Xtr):,} training samples, fix_alignment={fix}, weight={weight}")
    Xa, Ya, Xv, Yv = split_train_val(Xtr, Ytr)
    Xa, Ya = to_tensors(Xa, Ya)
    Xv, Yv = to_tensors(Xv, Yv)
    model = BoundaryNet(E, fix_bilstm_alignment=fix)
    t = time.time()
    hist = train(model, Xa, Ya, Xv, Yv, epochs=epochs, class_weight=weight, log=log)
    r = {"history": hist, "train_seconds": time.time() - t,
         "test_real": evaluate(model, Xte_all, Yte_all), "per_binary": per_binary(model)}
    for k, (X, Y) in (extra_tests or {}).items():
        r[k] = evaluate(model, X, Y)
    log(f"  TEST (real lua windows): {r['test_real']}")
    for k in (extra_tests or {}):
        log(f"  TEST ({k}): {r[k]}")
    save(model, name)
    results[name] = r
    json.dump(results, open("results/results.json", "w"), indent=1)


# ---------------- E1: handbook replication ----------------
rng = random.Random(0)
Xh, Yh = [], []
for s in train_streams:
    x, y = handbook_samples(s, rng)
    Xh += x
    Yh += y
Xht, Yht = [], []
for s in test_streams:
    x, y = handbook_samples(s, rng)
    Xht += x
    Yht += y
run("E1_handbook", Xh, Yh, fix=False, weight=None, epochs=EPOCHS_HANDBOOK,
    extra_tests={"test_handbook_style": to_tensors(Xht, Yht)})

# ---------------- E2: realistic windows ----------------
Xr, Yr = real_windows(train_streams)
run("E2a_real_orig", Xr, Yr, fix=False, weight=None, epochs=EPOCHS)
run("E2b_real_fix", Xr, Yr, fix=True, weight=None, epochs=EPOCHS)
run("E2c_real_wt", Xr, Yr, fix=True, weight=CLASS_WEIGHT, epochs=EPOCHS)

# ---------------- E3: compiler generalization ----------------
Xg, Yg = real_windows([s for s in train_streams if s["compiler"] == "gcc"])
run("E3_gcc_only", Xg, Yg, fix=True, weight=CLASS_WEIGHT, epochs=EPOCHS)

log("\nall done -> results/results.json")
