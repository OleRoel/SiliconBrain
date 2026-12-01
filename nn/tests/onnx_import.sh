#!/bin/bash
# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# Checks of the ONNX importer (nn-train onnx). Run from the repository root;
# needs uv, data/mnist_test.csv and data/mnist_test.parquet. Writes only to
# build/onnx-test and pytorch/out.
#
#  1. Round trip: nn/generated/network.qnet -> ONNX (mnist-qnet2onnx) ->
#     nn-train onnx --frac 8 must reproduce golden.txt, network.qnet and
#     NNCore.hs of nn/generated exactly (apart from comment lines).
#  2. Operator variants of the same network (MatMul + Add, Flatten, Reshape,
#     Constant, Dropout, Softmax, alpha/beta) must import to the same hash;
#     unsupported graphs (Sigmoid, weights as input, no Flatten, LeakyRelu
#     alpha 0.01) must fail.
#  3. LeakyReLU: nn/generated with relu -> leaky3 (no training needed) ->
#     nn-train generate (reference) -> ONNX (LeakyRelu alpha 0.125) -> import
#     must reproduce the reference; the C mock core (sw/build/nncore-mock, if
#     built by 'make test') must match its golden.txt.
set -e
OUT=build/onnx-test
rm -rf "$OUT"
mkdir -p "$OUT"
NNTRAIN="cabal run -v0 nn-train --"
(cd nn && cabal build -v0 exe:nn-train)
(cd pytorch && uv run -q mnist-qnet2onnx ../nn/generated/network.qnet ../$OUT/qnet.onnx 2>&1 | grep -E '^(Wrote|onnx)')

echo "== 1. round trip of nn/generated"
(cd nn && $NNTRAIN onnx ../$OUT/qnet.onnx --frac 8 --out ../$OUT/roundtrip | tail -1)
for f in golden.txt network.qnet NNCore.hs; do
    if diff -q <(grep -v -e '^#' -e '^-- GENERATED' nn/generated/$f) \
               <(grep -v -e '^#' -e '^-- GENERATED' $OUT/roundtrip/$f) >/dev/null 2>&1; then
        echo "  $f: identical"
    else
        echo "  $f: FAIL (differs from nn/generated)"; exit 1
    fi
done

echo "== 2. operator variants"
(cd pytorch && uv run -q python tests/onnx_variants.py ../$OUT/qnet.onnx ../$OUT/variants >/dev/null 2>&1)
want=$(grep '^hash' nn/generated/network.qnet)
for m in "$OUT"/variants/*.onnx; do
    name=$(basename "$m" .onnx)
    if (cd nn && $NNTRAIN onnx "../$m" --frac 8 --out "../$OUT/$name" >"../$OUT/$name.log" 2>&1); then
        got=$(grep '^hash' "$OUT/$name/network.qnet")
        case "$name" in
            ok_*) [ "$got" = "$want" ] && echo "  $name: same network ($got)" || { echo "  $name: FAIL ($got)"; exit 1; } ;;
            *) echo "  $name: FAIL (accepted)"; exit 1 ;;
        esac
    else
        case "$name" in
            bad_*) echo "  $name: rejected: $(sed -n 's/.*user error (\(.*\))$/\1/p' "$OUT/$name.log" | sed 's/^[^:]*: //')" ;;
            *) echo "  $name: FAIL"; cat "$OUT/$name.log"; exit 1 ;;
        esac
    fi
done
echo "== 3. LeakyReLU (slope 1/8) round trip"
mkdir -p "$OUT/leaky_ref"
sed 's/^layer \([0-9]*\) \([0-9]*\) relu$/layer \1 \2 leaky3/' nn/generated/network.qnet > "$OUT/leaky_ref/network.qnet"
grep -q ' leaky3$' "$OUT/leaky_ref/network.qnet" || { echo "  FAIL: no relu layer to convert"; exit 1; }
(cd nn && $NNTRAIN generate --out "../$OUT/leaky_ref" --lanes 64 | tail -1)
(cd pytorch && uv run -q mnist-qnet2onnx "../$OUT/leaky_ref/network.qnet" "../$OUT/leaky.onnx" 2>&1 | grep -E '^Wrote')
(cd nn && $NNTRAIN onnx "../$OUT/leaky.onnx" --frac 8 --out "../$OUT/leaky_rt" | grep -E '^Imported|^Network')
for f in golden.txt network.qnet NNCore.hs; do
    if diff -q <(grep -v -e '^#' -e '^-- GENERATED' "$OUT/leaky_ref/$f") \
               <(grep -v -e '^#' -e '^-- GENERATED' "$OUT/leaky_rt/$f") >/dev/null 2>&1; then
        echo "  $f: identical"
    else
        echo "  $f: FAIL (differs from the generate reference)"; exit 1
    fi
done
if [ -x sw/build/nncore-mock ]; then
    NNCORE_QNET="$OUT/leaky_rt/network.qnet" sw/build/nncore-mock selftest "$OUT/leaky_rt/golden.txt" 2>&1 | tail -1 | sed 's/^/  C mock core: /'
    NNCORE_QNET="$OUT/leaky_rt/network.qnet" sw/build/nncore-mock selftest "$OUT/leaky_rt/golden.txt" >/dev/null 2>&1 || { echo "  FAIL: C mock core"; exit 1; }
else
    echo "  (C mock core not built, skipped; run 'make test' first)"
fi
echo "ONNX import: all checks passed"
