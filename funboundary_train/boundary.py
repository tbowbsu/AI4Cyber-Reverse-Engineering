"""
Function boundary identification: model, sample construction, training and metrics.

Model = the handbook's architecture (FunBoundary/train.py):
    frozen PalmTree instruction embeddings (128-d)
    -> Bi-LSTM (128 per direction) -> LSTM (256) -> Linear -> {not start, start} per instruction
The original code runs one sample at a time through LSTMCells. This version is batched
(same layers, far faster) and has a flag for the original's Bi-LSTM alignment bug:
the original pairs the forward state at position i with the backward state at position
19 - i, because it zips the backward outputs without reversing them.
"""
import random

import numpy as np
import torch
import torch.nn as nn

WINDOW = 20  # instructions per sample, same as the handbook code
PAD_LABEL = -100


class BoundaryNet(nn.Module):
    def __init__(self, embeddings, hidden=128, fix_bilstm_alignment=True):
        super().__init__()
        emb = torch.cat([torch.zeros(1, embeddings.shape[1]), torch.as_tensor(embeddings)])
        self.embed = nn.Embedding.from_pretrained(emb, freeze=True, padding_idx=0)  # id 0 = pad
        self.bilstm = nn.LSTM(embeddings.shape[1], hidden, batch_first=True, bidirectional=True)
        self.lstm = nn.LSTM(2 * hidden, 2 * hidden, batch_first=True)
        self.linear = nn.Linear(2 * hidden, 2)
        self.hidden = hidden
        self.fix = fix_bilstm_alignment

    def forward(self, ids):
        x, _ = self.bilstm(self.embed(ids))
        if not self.fix:  # reproduce the handbook code: backward states in reverse order
            fwd, bwd = x[..., :self.hidden], x[..., self.hidden:]
            x = torch.cat([fwd, bwd.flip(1)], dim=-1)
        x, _ = self.lstm(x)
        return self.linear(x)


# ---------- sample construction ----------

def handbook_samples(stream, rng):
    """Exactly the handbook's datapreprocess.py: for each function, take its last k
    instructions followed by its OWN first 20-k instructions (k in 5..15) and label
    position k as the start. Every sample contains exactly one boundary."""
    addrs = np.asarray(stream["addrs"])
    X, Y = [], []
    for start, size, _name in stream["funcs"]:
        lo, hi = np.searchsorted(addrs, start), np.searchsorted(addrs, start + size)
        body = stream["ids"][lo:hi]
        k = rng.randint(5, 15)
        begin, end = body[:WINDOW - k], body[-k:] if len(body) >= k else body
        if len(begin) + len(end) == WINDOW:
            X.append(np.concatenate([end, begin]))
            y = np.zeros(WINDOW, dtype=np.int64)
            y[k] = 1
            Y.append(y)
    return X, Y


def stream_windows(stream, stride=WINDOW):
    """Realistic samples: slide a 20-instruction window over the real .text stream.
    A window can hold zero, one or several function starts, plus inter-function padding."""
    ids = stream["ids"]
    lab = np.asarray(stream["is_start"], dtype=np.int64)
    X, Y = [], []
    for i in range(0, len(ids), stride):
        x, y = ids[i:i + WINDOW], lab[i:i + WINDOW]
        if len(x) < WINDOW:
            pad = WINDOW - len(x)
            x = np.concatenate([x, np.zeros(pad, dtype=x.dtype)])
            y = np.concatenate([y, np.full(pad, PAD_LABEL)])
        X.append(x)
        Y.append(y)
    return X, Y


def to_tensors(X, Y):
    return torch.as_tensor(np.stack(X), dtype=torch.long), torch.as_tensor(np.stack(Y))


# ---------- metrics ----------

def prf(pred, gold):
    pred, gold = np.asarray(pred, bool), np.asarray(gold, bool)
    tp = int((pred & gold).sum()); fp = int((pred & ~gold).sum()); fn = int((~pred & gold).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


@torch.no_grad()
def predict(model, X, batch=1024):
    model.eval()
    probs = []
    for i in range(0, len(X), batch):
        probs.append(torch.softmax(model(X[i:i + batch]), -1)[..., 1])
    return torch.cat(probs)


def evaluate(model, X, Y):
    p = predict(model, X)
    mask = Y != PAD_LABEL
    return prf((p[mask] > 0.5).numpy(), (Y[mask] == 1).numpy())


# ---------- training ----------

def train(model, Xtr, Ytr, Xval, Yval, epochs=15, lr=1e-3, batch=256, class_weight=None,
          seed=0, log=print):
    torch.manual_seed(seed)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    w = None if class_weight is None else torch.tensor([1.0, class_weight])
    loss_fn = nn.CrossEntropyLoss(weight=w, ignore_index=PAD_LABEL)
    best, best_state, history = -1, None, []
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr))
        total = 0.0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            logits = model(Xtr[idx])
            loss = loss_fn(logits.reshape(-1, 2), Ytr[idx].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val = evaluate(model, Xval, Yval)
        history.append({"epoch": ep, "train_loss": total / len(Xtr), **val})
        log(f"  epoch {ep:2d}  loss {total / len(Xtr):.4f}  val P {val['precision']:.3f} "
            f"R {val['recall']:.3f} F1 {val['f1']:.3f}")
        if val["f1"] > best:
            best, best_state = val["f1"], {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return history


def split_train_val(X, Y, frac=0.1, seed=0):
    idx = list(range(len(X)))
    random.Random(seed).shuffle(idx)
    n = int(len(idx) * frac)
    val, tr = idx[:n], idx[n:]
    return [X[i] for i in tr], [Y[i] for i in tr], [X[i] for i in val], [Y[i] for i in val]


# ---------- non-ML baseline ----------

PADDING = ("nop", "int3")
TERMINATORS = ("ret",)  # adding jmp/hlt raises recall but drops F1 to 0.37 on our test set


def heuristic_starts(insns):
    """Classic linear-sweep heuristic: a function starts at the first real instruction
    after a ret or a run of alignment padding (nop/int3)."""
    out, prev_ends = [], True
    for ins in insns:
        op = ins.split()[0]
        if op in PADDING or ins.startswith(("data16", "cs nop")):
            out.append(False)
            prev_ends = True
            continue
        out.append(prev_ends)
        prev_ends = op in TERMINATORS
    return out
