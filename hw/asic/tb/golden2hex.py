#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""Convert nn-train golden.txt into a $readmemh file for sb_asic_tb.v.

Layout (one 32-bit hex word per line):
  hash, cycles, n_vectors, n_inputs, n_outputs,
  then per vector: inputs..., outputs..., argmax
Negative values are written as 32-bit two's complement.
"""
import sys


def main(src, dst):
    hdr, vecs, cur = {}, [], None
    for line in open(src):
        tok = line.split()
        if not tok or tok[0].startswith("#"):
            continue
        if tok[0] == "in":
            cur = [list(map(int, tok[1:]))]
        elif tok[0] == "out":
            i = tok.index("argmax")
            cur += [list(map(int, tok[1:i])), int(tok[i + 1])]
            vecs.append(cur)
        else:
            hdr[tok[0]] = int(tok[1], 0)
    words = [hdr["hash"], hdr["cycles"], len(vecs), hdr["inputs"], hdr["outputs"]]
    for ins, outs, am in vecs:
        assert len(ins) == hdr["inputs"] and len(outs) == hdr["outputs"]
        words += ins + outs + [am]
    with open(dst, "w") as f:
        f.writelines("%08x\n" % (w & 0xFFFFFFFF) for w in words)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
