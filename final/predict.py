"""
Demo: find function starts in a binary with the trained model.

    python3 predict.py <elf-binary> [--model models/E2b_real_fix.pt] [--show 40]

Works on stripped binaries. If the binary still has its symbol table, the script also
scores the predictions against it and prints precision / recall / F1.
"""
import argparse

import numpy as np
import torch
from capstone import CS_ARCH_X86, CS_MODE_64, Cs
from elftools.elf.elffile import ELFFile

from boundary import WINDOW, BoundaryNet, prf
from build_dataset import normalize
from palmtree_loader import PalmTreeEncoder


def disassemble(path):
    md = Cs(CS_ARCH_X86, CS_MODE_64)
    md.skipdata = True
    with open(path, "rb") as f:
        elf = ELFFile(f)
        text = elf.get_section_by_name(".text")
        base, code = text["sh_addr"], text.data()
        truth = None
        symtab = elf.get_section_by_name(".symtab")
        if symtab is not None:
            truth = {s["st_value"]: s.name for s in symtab.iter_symbols()
                     if s["st_info"]["type"] == "STT_FUNC" and s["st_size"] > 0
                     and base <= s["st_value"] < base + len(code)}
    rows = [(a, m, o) for a, _s, m, o in md.disasm_lite(code, base)]
    return rows, truth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("binary")
    ap.add_argument("--model", default="models/E2b_real_fix.pt")
    ap.add_argument("--show", type=int, default=30, help="instructions of disassembly to print")
    ap.add_argument("--at", help="hex address to center the disassembly on")
    ap.add_argument("--max-table", type=int, default=60,
                    help="print the per-function table only if it has at most this many rows")
    args = ap.parse_args()

    rows, truth = disassemble(args.binary)
    insns = [normalize(m, o) for _a, m, o in rows]
    print(f"{args.binary}: {len(insns):,} instructions in .text "
          f"({'symbols present: scoring against them' if truth else 'stripped: no ground truth'})")

    emb, inverse = PalmTreeEncoder().encode_unique(insns, verbose=False)
    ckpt = torch.load(args.model, map_location="cpu")
    model = BoundaryNet(emb, fix_bilstm_alignment=ckpt["fix"])
    model.load_state_dict(ckpt["state"], strict=False)
    model.eval()

    ids = inverse + 1
    pad = (-len(ids)) % WINDOW
    X = torch.as_tensor(np.concatenate([ids, np.zeros(pad, dtype=ids.dtype)])).view(-1, WINDOW)
    with torch.no_grad():
        prob = torch.softmax(model(X), -1)[..., 1].reshape(-1)[:len(ids)].numpy()
    pred = prob > 0.5
    print(f"predicted function starts: {int(pred.sum()):,}")

    gold = None
    if truth:
        gold = np.array([a in truth for a, _m, _o in rows])
        r = prf(pred, gold)
        print(f"true function starts:      {int(gold.sum()):,}")
        print(f"precision {r['precision']:.3f}  recall {r['recall']:.3f}  F1 {r['f1']:.3f}  "
              f"(TP {r['tp']}, FP {r['fp']}, FN {r['fn']})")

    # one line per predicted or true function start
    marks = np.flatnonzero(pred | gold) if gold is not None else np.flatnonzero(pred)
    if len(marks) <= args.max_table:
        print(f"\n{'address':>10}  {'P(start)':>8}  {'result':<13} function (from symbols)")
        for i in marks:
            a = rows[i][0]
            res = "predicted" if gold is None else \
                ("correct" if pred[i] and gold[i] else "false alarm" if pred[i] else "MISSED")
            print(f"{a:10x}  {prob[i]:8.3f}  {res:<13} {truth.get(a, '') if truth else ''}")

    # disassembly slice: around --at, else the first missed start, else the first prediction
    if args.at is not None:
        center = int(np.searchsorted([r[0] for r in rows], int(args.at, 16)))
    elif gold is not None and (gold & ~pred).any():
        center = int(np.argmax(gold & ~pred))
    else:
        center = int(np.argmax(pred)) if pred.any() else 0
    first = max(0, center - 8)
    print(f"\n{'address':>10}  {'P(start)':>8}  {'mark':<14} instruction")
    for i in range(first, min(first + args.show, len(rows))):
        a, m, o = rows[i]
        mark = ""
        if pred[i] and gold is not None:
            mark = "START (ok)" if gold[i] else "START (wrong)"
        elif pred[i]:
            mark = "START"
        elif gold is not None and gold[i]:
            mark = "missed start"
        name = f"   <{truth[a]}>" if truth and a in truth else ""
        print(f"{a:10x}  {prob[i]:8.3f}  {mark:<14} {m} {o}{name}")


if __name__ == "__main__":
    main()
