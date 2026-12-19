/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception */
/*
 * qnet.h - the quantized network of network.qnet and its integer forward
 * pass, bit-exact with the cores (nn-train's engine, fixfold's stream core):
 *
 *   acc    = (bias << frac) + sum_i x[i] * w[o][i]      (exact, 64 bit here)
 *   result = saturate16 (acc >> frac)                   (arithmetic shift = floor; qnet 6: above)
 *   result = activation result
 *
 * File format (whitespace separated, '#' starts a comment line):
 *
 *   qnet <version>  frac <f>  hash 0x<h>  lanes <n>  layers <n>   header (any order)
 *   layer <in> <out> <act>    dense: <out> x <in> weights (row o = neuron o), <out> biases
 *   conv <c> <h> <w> <o> <k> <act> [<p>]
 *                             2-D convolution (square kernel k, stride 1) on a c x h x w
 *                             image: o x c x k x k weights (ONNX order), o biases. qnet 4
 *                             has a seventh field p (0 <= p < k): p rows / columns of zeros
 *                             on every side; output o x (h+2p-k+1) x (w+2p-k+1)
 *   conv <c> <h> <w> <o> <k> <act> <p> <g>
 *                             qnet 5: g groups (g divides c and o; g = c is depthwise):
 *                             o x (c/g) x k x k weights, output o sums over the input
 *                             channels (o / (o/g)) * c/g .. + c/g - 1
 *                             qnet 6: the same, and a header entry "bits <b>": values of
 *                             b < 16 bits, every layer but the last saturates to b bits
 *   pool <c> <h> <w> <k>      k x k max pooling, stride k, floor: c x (h/k) x (w/k)
 *   table <act> <n>           the table of a table activation (sigmoid, tanh), n = 1024 values:
 *                             v clamped to [-8, 8), entry (v + 8) in steps of 1/64 (qnet_table_index)
 *
 * nn-train writes dense layers only (qnet 1); fixfold writes CNNs (qnet 2,
 * Gen.Qnet), networks with sigmoid / tanh (qnet 3, with their tables) and
 * networks with a padded convolution (qnet 4: every conv line has p; tables as
 * in 3) and with a grouped convolution (qnet 5: every conv line has p and g).
 * The qnet line must come before the first conv line (fixfold writes it first).
 * Values between operators are flat vectors; images are stored channel-major
 * (c, y, x), as ONNX's Flatten reads them, so a dense layer after an image
 * takes the ONNX weight order unchanged, and a colour input is all of
 * channel 0, then channel 1, ...
 */
#ifndef QNET_H
#define QNET_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nn_core_regs.h"

#define QNET_MAX_OPS 16
#define QNET_MAX_VALUES 65536 /* largest value between two operators */
#define QNET_TABLE_SIZE 1024  /* entries of a sigmoid / tanh table */
#define QNET_MAX_VERSION 6

enum qnet_kind { QNET_DENSE, QNET_CONV, QNET_POOL };

typedef struct {
    int kind;         /* enum qnet_kind */
    int n_in, n_out;  /* values in and out (all kinds) */
    int act;          /* enum nnc_act (dense, conv) */
    int c, h, w, o, k; /* image in, output channels, kernel (conv, pool) */
    int p;            /* zero padding on every side (conv, qnet 4) */
    int g;            /* groups (conv, qnet 5; else 1) */
    int32_t *wt, *b;  /* dense: n_out x n_in; conv: o x c x k x k (dense, conv) */
} qnet_op;

typedef struct {
    unsigned frac, lanes, version;
    unsigned bits; /* value width: 16, or less (qnet 6) */
    uint32_t hash;
    int32_t *table[2]; /* sigmoid, tanh (qnet 3; NULL if absent) */
    int n; /* operators */
    qnet_op op[QNET_MAX_OPS];
} qnet;

static inline int qnet_inputs(const qnet *q) { return q->n ? q->op[0].n_in : 0; }
static inline int qnet_outputs(const qnet *q) { return q->n ? q->op[q->n - 1].n_out : 0; }

/* Whether every operator is a dense layer with none / relu / leaky (what
 * nn-train's engine runs). */
static inline int qnet_dense_only(const qnet *q)
{
    for (int i = 0; i < q->n; i++)
        if (q->op[i].kind != QNET_DENSE || q->op[i].act == NNC_ACT_SIGMOID || q->op[i].act == NNC_ACT_TANH)
            return 0;
    return 1;
}

static inline int qnet_read_ints(FILE *f, int32_t **dst, long n)
{
    *dst = malloc(sizeof(int32_t) * (size_t)(n > 0 ? n : 1));
    if (!*dst) return 0;
    for (long i = 0; i < n; i++)
        if (fscanf(f, "%d", &(*dst)[i]) != 1) return 0;
    return 1;
}

static inline int qnet_read_act(FILE *f, const char *path, int *act)
{
    char name[8];
    if (fscanf(f, "%7s", name) != 1) return 0;
    if ((*act = nnc_act_parse(name)) < 0) {
        fprintf(stderr, "%s: unknown activation '%s'\n", path, name);
        return 0;
    }
    return 1;
}

/* Load a qnet file; 0 on success. Checks that the operators fit together. */
static inline int qnet_load(qnet *q, const char *path)
{
    memset(q, 0, sizeof(*q));
    q->lanes = 1;
    q->bits = 16;
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); return -1; }
    char key[32];
    int ok = 1;
    while (ok && fscanf(f, "%31s", key) == 1) {
        if (key[0] == '#') { int ch; while ((ch = fgetc(f)) != EOF && ch != '\n'); continue; }
        if (!strcmp(key, "qnet")) {
            ok = fscanf(f, "%u", &q->version) == 1;
            if (ok && q->version > QNET_MAX_VERSION) {
                fprintf(stderr, "%s: qnet version %u, this reader knows up to %d\n", path, q->version, QNET_MAX_VERSION);
                ok = 0;
            }
            continue;
        }
        if (!strcmp(key, "layers")) { ok = fscanf(f, "%*d") == 0; continue; }
        if (!strcmp(key, "frac")) { ok = fscanf(f, "%u", &q->frac) == 1; continue; }
        if (!strcmp(key, "bits")) { ok = fscanf(f, "%u", &q->bits) == 1 && q->bits >= 2 && q->bits <= 16; continue; }
        if (!strcmp(key, "hash")) { ok = fscanf(f, "%x", &q->hash) == 1; continue; }
        if (!strcmp(key, "lanes")) { ok = fscanf(f, "%u", &q->lanes) == 1 && q->lanes >= 1; continue; }
        if (!strcmp(key, "table")) {
            int act, n;
            ok = qnet_read_act(f, path, &act) && (act == NNC_ACT_SIGMOID || act == NNC_ACT_TANH)
                 && fscanf(f, "%d", &n) == 1 && n == QNET_TABLE_SIZE && !q->table[act - NNC_ACT_SIGMOID]
                 && qnet_read_ints(f, &q->table[act - NNC_ACT_SIGMOID], n);
            continue;
        }
        if (q->n >= QNET_MAX_OPS) { ok = 0; break; }
        qnet_op *L = &q->op[q->n++];
        if (!strcmp(key, "layer")) {
            L->kind = QNET_DENSE;
            ok = fscanf(f, "%d %d", &L->n_in, &L->n_out) == 2 && L->n_in > 0 && L->n_out > 0
                 && qnet_read_act(f, path, &L->act)
                 && qnet_read_ints(f, &L->wt, (long)L->n_in * L->n_out) && qnet_read_ints(f, &L->b, L->n_out);
        } else if (!strcmp(key, "conv")) {
            L->kind = QNET_CONV;
            ok = fscanf(f, "%d %d %d %d %d", &L->c, &L->h, &L->w, &L->o, &L->k) == 5 && L->c > 0 && L->o > 0
                 && L->h > 0 && L->w > 0 && L->k >= 1 && qnet_read_act(f, path, &L->act)
                 && (q->version < 4 || (fscanf(f, "%d", &L->p) == 1 && L->p >= 0 && L->p < L->k))
                 && (L->g = 1, q->version < 5 || (fscanf(f, "%d", &L->g) == 1 && L->g >= 1
                                                   && L->c % L->g == 0 && L->o % L->g == 0))
                 && L->k <= L->h + 2 * L->p && L->k <= L->w + 2 * L->p
                 && qnet_read_ints(f, &L->wt, (long)L->o * (L->c / L->g) * L->k * L->k) && qnet_read_ints(f, &L->b, L->o);
            L->n_in = L->c * L->h * L->w;
            L->n_out = L->o * (L->h + 2 * L->p - L->k + 1) * (L->w + 2 * L->p - L->k + 1);
        } else if (!strcmp(key, "pool")) {
            L->kind = QNET_POOL;
            ok = fscanf(f, "%d %d %d %d", &L->c, &L->h, &L->w, &L->k) == 4 && L->c > 0 && L->k >= 1
                 && L->k <= L->h && L->k <= L->w;
            L->n_in = L->c * L->h * L->w;
            L->n_out = L->c * (L->h / L->k) * (L->w / L->k);
        } else ok = 0;
        if (ok && L->kind != QNET_POOL && (L->act == NNC_ACT_SIGMOID || L->act == NNC_ACT_TANH)
            && !q->table[L->act - NNC_ACT_SIGMOID]) {
            fprintf(stderr, "%s: operator %d uses a table activation without its table\n", path, q->n);
            ok = 0;
        }
        if (ok && (L->n_in > QNET_MAX_VALUES || L->n_out > QNET_MAX_VALUES)) ok = 0;
        if (ok && q->n > 1 && q->op[q->n - 2].n_out != L->n_in) {
            fprintf(stderr, "%s: operator %d takes %d values, the one before gives %d\n", path, q->n, L->n_in,
                    q->op[q->n - 2].n_out);
            ok = 0;
        }
    }
    fclose(f);
    if (!ok || q->n == 0) { fprintf(stderr, "%s: malformed qnet file\n", path); return -1; }
    return 0;
}

/* Table entry of a value v (fixfold Gen.Quant.actIndex): v clamped to
 * [-8, 8), then (v + 8) in steps of 1/64. */
static inline int qnet_table_index(unsigned frac, int32_t v)
{
    int32_t one = 1 << frac, off = v + 8 * one;
    off = off < 0 ? 0 : off > 16 * one - 1 ? 16 * one - 1 : off;
    return frac >= 6 ? off >> (frac - 6) : off << (6 - frac);
}

/* v saturated to b bits */
static inline int32_t qnet_sat(int64_t v, unsigned b)
{
    int32_t hi = (int32_t)((1u << (b - 1)) - 1);
    return v > hi ? hi : v < -hi - 1 ? -hi - 1 : (int32_t)v;
}

/* bits: the operator's output width (16 for the last one) */
static inline int32_t qnet_finish(const qnet *q, int act, int64_t acc, unsigned bits)
{
    int32_t v = qnet_sat(acc >> q->frac, bits); /* arithmetic shift (gcc), like Haskell's shiftR */
    if (act == NNC_ACT_SIGMOID || act == NNC_ACT_TANH)
        return q->table[act - NNC_ACT_SIGMOID][qnet_table_index(q->frac, v)];
    return nnc_act_apply(act, v);
}

/* The network on one input vector (raw 16-bit values), bit-exact with the core. */
static inline void qnet_forward(const qnet *q, const int32_t *in, int32_t *out)
{
    static int32_t buf[2][QNET_MAX_VALUES];
    const int32_t *x = in;
    int last = q->n - 1;
    while (last > 0 && q->op[last].kind == QNET_POOL) last--; /* the last layer with multipliers */
    for (int l = 0; l < q->n; l++) {
        const qnet_op *L = &q->op[l];
        unsigned bits = l == last ? 16 : q->bits;
        int32_t *y = (l == q->n - 1) ? out : buf[l & 1];
        if (L->kind == QNET_DENSE) {
            for (int o = 0; o < L->n_out; o++) {
                int64_t acc = (int64_t)L->b[o] * (1LL << q->frac);
                const int32_t *wr = L->wt + (long)o * L->n_in;
                for (int i = 0; i < L->n_in; i++) acc += (int64_t)x[i] * wr[i];
                y[o] = qnet_finish(q, L->act, acc, bits);
            }
        } else if (L->kind == QNET_CONV) {
            int ho = L->h + 2 * L->p - L->k + 1, wo = L->w + 2 * L->p - L->k + 1;
            int cg = L->c / L->g, og = L->o / L->g;
            for (int o = 0; o < L->o; o++)
                for (int yy = 0; yy < ho; yy++)
                    for (int xx = 0; xx < wo; xx++) {
                        int64_t acc = (int64_t)L->b[o] * (1LL << q->frac);
                        const int32_t *xg = x + (long)(o / og) * cg * L->h * L->w; /* the group's channels */
                        for (int c = 0; c < cg; c++)
                            for (int i = 0; i < L->k; i++) {
                                int iy = yy + i - L->p; /* row of the unpadded image */
                                if (iy < 0 || iy >= L->h) continue; /* zero padding */
                                for (int j = 0; j < L->k; j++) {
                                    int ix = xx + j - L->p;
                                    if (ix < 0 || ix >= L->w) continue;
                                    acc += (int64_t)xg[(c * L->h + iy) * L->w + ix]
                                           * L->wt[((o * cg + c) * L->k + i) * L->k + j];
                                }
                            }
                        y[(o * ho + yy) * wo + xx] = qnet_finish(q, L->act, acc, bits);
                    }
        } else {
            int ho = L->h / L->k, wo = L->w / L->k;
            for (int c = 0; c < L->c; c++)
                for (int yy = 0; yy < ho; yy++)
                    for (int xx = 0; xx < wo; xx++) {
                        int32_t m = x[(c * L->h + yy * L->k) * L->w + xx * L->k];
                        for (int i = 0; i < L->k; i++)
                            for (int j = 0; j < L->k; j++) {
                                int32_t v = x[(c * L->h + yy * L->k + i) * L->w + xx * L->k + j];
                                if (v > m) m = v;
                            }
                        y[(c * ho + yy) * wo + xx] = m;
                    }
        }
        x = y;
    }
}

#endif /* QNET_H */
