/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception */
/*
 * hal_mock.c - Bit-accurate software model of hw/rtl/nn_accel_avmm.vhd.
 *
 * Lets the CLI and driver be built and tested on a development PC without
 * the DE25 board. Arithmetic matches the RTL: Q16.16 operands, wide
 * accumulator, arithmetic shift right by 16, saturation to int32, optional ReLU.
 * A started operation reports BUSY for one STATUS poll, then DONE.
 */
#include <stdlib.h>
#include <string.h>

#include "nn_accel_regs.h"
#include "nn_hal.h"

/* Wide enough for the RTL's 72-bit accumulator (16 x 64-bit products). */
__extension__ typedef __int128 i128;

struct nn_hal {
    uint32_t opcode, a, b, ninputs, bias, act;
    uint32_t x[NN_MAX_INPUTS], w[NN_MAX_INPUTS];
    uint32_t result, cycles;
    int      busy, done;
};

static int32_t sat32(i128 v)
{
    if (v > INT32_MAX) return INT32_MAX;
    if (v < INT32_MIN) return INT32_MIN;
    return (int32_t)v;
}

static void mock_compute(nn_hal *h)
{
    i128 acc = 0;
    unsigned terms = 0;

    switch (h->opcode) {
    case NN_OP_ADD:
        acc = ((i128)(int32_t)h->a + (int32_t)h->b) * 65536;
        break;
    case NN_OP_MUL:
        acc = (i128)((int64_t)(int32_t)h->a * (int32_t)h->b);
        terms = 1;
        break;
    case NN_OP_NEURON:
        acc = (i128)(int32_t)h->bias * 65536;
        terms = h->ninputs;
        for (unsigned i = 0; i < terms; i++)
            acc += (int64_t)(int32_t)h->x[i] * (int32_t)h->w[i];
        break;
    default: /* NN_OP_PASS */
        acc = (i128)(int32_t)h->a * 65536;
        break;
    }

    /* Arithmetic shift (floor), identical to numeric_std shift_right on signed */
    i128 shifted = acc >= 0 ? acc / 65536 : -((-acc + 65535) / 65536);
    int32_t res = sat32(shifted);
    if (h->opcode == NN_OP_NEURON && h->act == NN_ACT_RELU && res < 0)
        res = 0;

    h->result = (uint32_t)res;
    h->cycles = terms + 2; /* same as RTL: MAC terms + DRAIN + FINISH */
}

nn_hal *nn_hal_open(uint64_t phys_base, uint64_t span)
{
    (void)phys_base;
    (void)span;
    nn_hal *h = calloc(1, sizeof(*h));
    if (h)
        h->ninputs = 1;
    return h;
}

void nn_hal_close(nn_hal *hal)
{
    free(hal);
}

uint32_t nn_hal_read32(nn_hal *h, uint32_t off)
{
    if (off >= NN_REG_X(0) && off < NN_REG_X(NN_MAX_INPUTS))
        return h->x[(off - NN_REG_X(0)) / 4];
    if (off >= NN_REG_W(0) && off < NN_REG_W(NN_MAX_INPUTS))
        return h->w[(off - NN_REG_W(0)) / 4];

    switch (off) {
    case NN_REG_ID:      return NN_ID_VALUE;
    case NN_REG_STATUS: {
        uint32_t s = (h->busy ? NN_STATUS_BUSY : 0) | (h->done ? NN_STATUS_DONE : 0);
        if (h->busy) { /* finish after the first poll */
            mock_compute(h);
            h->busy = 0;
            h->done = 1;
        }
        return s;
    }
    case NN_REG_OPCODE:  return h->opcode;
    case NN_REG_A:       return h->a;
    case NN_REG_B:       return h->b;
    case NN_REG_RESULT:  return h->result;
    case NN_REG_CYCLES:  return h->cycles;
    case NN_REG_NINPUTS: return h->ninputs;
    case NN_REG_BIAS:    return h->bias;
    case NN_REG_ACT:     return h->act;
    default:             return 0;
    }
}

void nn_hal_write32(nn_hal *h, uint32_t off, uint32_t v)
{
    if (off == NN_REG_CTRL) {
        if (v & NN_CTRL_CLEAR) {
            h->busy = h->done = 0;
            h->result = h->cycles = h->bias = 0;
            memset(h->x, 0, sizeof(h->x));
            memset(h->w, 0, sizeof(h->w));
        } else if ((v & NN_CTRL_START) && !h->busy) {
            h->busy = 1;
            h->done = 0;
        }
        return;
    }
    if (h->busy)
        return; /* RTL ignores operand writes while busy */

    if (off >= NN_REG_X(0) && off < NN_REG_X(NN_MAX_INPUTS)) {
        h->x[(off - NN_REG_X(0)) / 4] = v;
        return;
    }
    if (off >= NN_REG_W(0) && off < NN_REG_W(NN_MAX_INPUTS)) {
        h->w[(off - NN_REG_W(0)) / 4] = v;
        return;
    }
    switch (off) {
    case NN_REG_OPCODE:  h->opcode = v & 3u; break;
    case NN_REG_A:       h->a = v; break;
    case NN_REG_B:       h->b = v; break;
    case NN_REG_NINPUTS: h->ninputs = v == 0 ? 1 : (v > NN_MAX_INPUTS ? NN_MAX_INPUTS : v); break;
    case NN_REG_BIAS:    h->bias = v; break;
    case NN_REG_ACT:     h->act = v & 1u; break;
    default: break;
    }
}

void nn_hal_barrier(nn_hal *h)
{
    (void)h;
}

const char *nn_hal_backend(void)
{
    return "mock";
}
