"""
Turns compiled (unstripped) ELF binaries into labeled instruction streams.

Ground truth: STT_FUNC symbols in .text (what the handbook gets from DWARF/symbols).
Input to the model: the disassembled .text with no symbol information, i.e. what an
analyst sees in a stripped binary. Addresses and large constants are normalized the
same way PalmTree's own data generator does (hex values with >= 6 chars -> "address").

Output: data/streams.pkl, one entry per binary:
    {"name", "compiler", "opt", "project", "addrs", "insns", "is_start", "funcs"}
"""
import glob
import os
import pickle
import re
import sys

from capstone import CS_ARCH_X86, CS_MODE_64, Cs
from elftools.elf.elffile import ELFFile

MD = Cs(CS_ARCH_X86, CS_MODE_64)
MD.skipdata = True
TOKEN_RE = re.compile(r"([0-9A-Za-z_]+)")


def normalize(mnemonic, op_str):
    """capstone Intel syntax -> PalmTree token string, e.g. 'mov rax qword [ rbp - 0x8 ]'."""
    op_str = op_str.replace("ptr", " ").replace(",", " ")
    tokens = [mnemonic]
    for piece in TOKEN_RE.split(op_str):
        piece = piece.strip()
        if not piece:
            continue
        for p in piece.split():
            if re.fullmatch(r"0x[0-9a-fA-F]+|\d+", p):
                h = hex(int(p, 0))
                p = "address" if len(h) >= 6 else h
            tokens.append(p)
    return " ".join(tokens)


def parse_name(path):
    # e.g. gcc-64-O2-toybox-toybox
    compiler, _, opt, project, prog = os.path.basename(path).split("-", 4)
    return compiler, opt, project, prog


def process_binary(path):
    with open(path, "rb") as f:
        elf = ELFFile(f)
        text = elf.get_section_by_name(".text")
        base, code = text["sh_addr"], text.data()
        end = base + len(code)
        funcs = {}  # start address -> (size, name)
        for sym in elf.get_section_by_name(".symtab").iter_symbols():
            if (sym["st_info"]["type"] == "STT_FUNC" and sym["st_size"] > 0
                    and base <= sym["st_value"] < end):
                funcs[sym["st_value"]] = (sym["st_size"], sym.name)
        starts = set(funcs)

    addrs, insns = [], []
    for addr, _size, mnem, ops in MD.disasm_lite(code, base):
        addrs.append(addr)
        insns.append(normalize(mnem, ops))
    is_start = [a in starts for a in addrs]
    missed = len(starts) - sum(is_start)  # symbol not on an instruction boundary (should be 0)
    compiler, opt, project, prog = parse_name(path)
    return {"name": os.path.basename(path), "compiler": compiler, "opt": opt,
            "project": project, "program": prog, "addrs": addrs, "insns": insns,
            "is_start": is_start,
            "funcs": sorted((a, sz, nm) for a, (sz, nm) in funcs.items()), "n_funcs": len(starts), "misaligned_symbols": missed}


def main(bin_dir="binaries", out="data/streams.pkl"):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    streams = []
    for path in sorted(glob.glob(os.path.join(bin_dir, "*"))):
        s = process_binary(path)
        streams.append(s)
        print(f"{s['name']:32s} insns={len(s['insns']):7,d} funcs={s['n_funcs']:5,d} "
              f"misaligned={s['misaligned_symbols']}")
    with open(out, "wb") as f:
        pickle.dump(streams, f)
    total_i = sum(len(s["insns"]) for s in streams)
    total_f = sum(s["n_funcs"] for s in streams)
    print(f"\n{len(streams)} binaries, {total_i:,} instructions, {total_f:,} functions -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
