/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception */
/*
 * nn_core_regs.h - Register map of the Clash-generated nn_core
 * (nn/clash/NN/Engine.hs). Byte offsets, 32-bit accesses only.
 */
#ifndef NN_CORE_REGS_H
#define NN_CORE_REGS_H

#include <stdint.h>
#include <string.h>

/* LWH2F bridge 0x2000_0000 + nn_core_0 base 0x0100_0000 (quartus/add_nn_core.tcl) */
#define NNC_DEFAULT_BASE  0x21000000UL
#define NNC_SPAN          0x4000UL

#define NNC_ID_VALUE      0x4E4E4334u /* "NNC4": double-buffered inputs/outputs */

#define NNC_REG_ID        0x0000u /* RO */
#define NNC_REG_CTRL      0x0004u /* WO  bit0 START (ignored while busy) */
#define NNC_REG_STATUS    0x0008u /* RO  bit0 BUSY, bit1 DONE, bit2 BUF, bit3 FILL */
#define NNC_REG_HASH      0x000Cu /* RO  network hash */
#define NNC_REG_NINPUTS   0x0010u /* RO */
#define NNC_REG_NOUTPUTS  0x0014u /* RO */
#define NNC_REG_FORMAT    0x0018u /* RO  [7:0] frac bits, [15:8] width, [23:16] layers, [31:24] lanes */
#define NNC_REG_CYCLES    0x001Cu /* RO  busy cycles of the last completed inference */
#define NNC_REG_ARGMAX(b) (0x0020u + 4u * (unsigned)(b)) /* RO  first maximal output of buffer b */
#define NNC_REG_COUNT     0x0028u /* RO  completed inferences (wraps at 2^32) */
#define NNC_REG_FEATURES  0x002Cu /* RO  bit0 INPUT_PACKED4 (0x3800 + 4k, four inputs of 8 bits; used by cam_search) */
/* RW: input i of the FILL buffer (reads only while idle) */
#define NNC_INPUT(i)      (0x1000u + 4u * (unsigned)(i))
/* RO: output o of buffer b, readable while the core runs on the other buffer */
#define NNC_OUTPUT(b, o)  (0x2000u + 0x800u * (unsigned)(b) + 4u * (unsigned)(o))
/* WO: INPUT[2k] = bits 15..0, INPUT[2k+1] = bits 31..16 (one write, two inputs) */
#define NNC_INPUT_PACKED(k) (0x3000u + 4u * (unsigned)(k))

#define NNC_MAX_INPUTS    1024u
#define NNC_MAX_OUTPUTS   512u

#define NNC_CTRL_START    (1u << 0)
#define NNC_STATUS_BUSY   (1u << 0)
#define NNC_STATUS_DONE   (1u << 1)
#define NNC_STATUS_BUF    (1u << 2)
#define NNC_STATUS_FILL   (1u << 3)

/*
 * Double buffering: input writes go to the FILL buffer. START (while idle)
 * runs on FILL, makes it BUF and toggles FILL, so the next image can be
 * written while this one computes. Results go to output buffer BUF and stay
 * valid until the second START after this one.
 */

/* Layer activations ("layer <in> <out> <name>" in network.qnet), applied to the
 * saturated 16-bit result; bit-exact with NN.Fixed.activateQ and
 * NN.Engine.activation. Codes as NN.Fixed.actCode. Unknown names must be
 * rejected, not read as linear. */
enum nnc_act {
    NNC_ACT_LINEAR = 0,
    NNC_ACT_RELU   = 1,
    NNC_ACT_SIGMOID = 2,   /* by table (fixfold, CORE=stream only): qnet.h */
    NNC_ACT_TANH   = 3,    /* by table (fixfold, CORE=stream only): qnet.h */
    NNC_ACT_LEAKY  = 0x100 /* + k: "leaky<k>", negative v -> v >> k (slope 2^-k), k = 1..15 */
};

/* Name -> activation code, or -1 if unknown. */
static inline int nnc_act_parse(const char *name)
{
    if (!strcmp(name, "none")) return NNC_ACT_LINEAR;
    if (!strcmp(name, "relu")) return NNC_ACT_RELU;
    if (!strcmp(name, "sigmoid")) return NNC_ACT_SIGMOID;
    if (!strcmp(name, "tanh")) return NNC_ACT_TANH;
    if (!strncmp(name, "leaky", 5)) {
        const char *d = name + 5;
        int k = 0, n = 0;
        while (d[n] >= '0' && d[n] <= '9' && n < 2) k = k * 10 + (d[n++] - '0');
        if (n > 0 && d[n] == '\0' && k >= 1 && k <= 15) return NNC_ACT_LEAKY + k;
    }
    return -1;
}

/* none, relu and leaky<k>; sigmoid and tanh need their table (qnet.h qnet_finish). */
static inline int32_t nnc_act_apply(int act, int32_t v)
{
    if (act == NNC_ACT_RELU) return v < 0 ? 0 : v;
    if (act > NNC_ACT_LEAKY) return v < 0 ? v >> (act - NNC_ACT_LEAKY) : v; /* arithmetic shift (gcc) */
    return v;
}

#endif /* NN_CORE_REGS_H */
