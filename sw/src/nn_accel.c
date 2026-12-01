/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception */
/*
 * nn_accel.c - Driver for the nn_accel_avmm FPGA data processor.
 */
#include "nn_accel.h"

#define NN_POLL_LIMIT 1000000u

int nn_accel_open(nn_accel *dev, uint64_t phys_base)
{
    dev->last_cycles = 0;
    dev->hal = nn_hal_open(phys_base, NN_ACCEL_SPAN);
    if (!dev->hal)
        return NN_ERR_OPEN;

    if (nn_hal_read32(dev->hal, NN_REG_ID) != NN_ID_VALUE) {
        nn_hal_close(dev->hal);
        dev->hal = NULL;
        return NN_ERR_ID;
    }
    return NN_OK;
}

void nn_accel_close(nn_accel *dev)
{
    nn_hal_close(dev->hal);
    dev->hal = NULL;
}

const char *nn_accel_strerror(int err)
{
    switch (err) {
    case NN_OK:          return "ok";
    case NN_ERR_OPEN:    return "cannot map FPGA bridge (/dev/mem)";
    case NN_ERR_ID:      return "ID register mismatch - is the FPGA configured "
                                "and the LWH2F bridge enabled?";
    case NN_ERR_TIMEOUT: return "timeout waiting for FPGA";
    case NN_ERR_ARG:     return "invalid argument";
    default:             return "unknown error";
    }
}

uint32_t nn_accel_id(nn_accel *dev)
{
    return nn_hal_read32(dev->hal, NN_REG_ID);
}

int nn_accel_clear(nn_accel *dev)
{
    nn_hal_write32(dev->hal, NN_REG_CTRL, NN_CTRL_CLEAR);
    return NN_OK;
}

static int run(nn_accel *dev, int32_t *result)
{
    nn_hal_write32(dev->hal, NN_REG_CTRL, NN_CTRL_START);

    for (unsigned i = 0; i < NN_POLL_LIMIT; i++) {
        if (nn_hal_read32(dev->hal, NN_REG_STATUS) & NN_STATUS_DONE) {
            *result = (int32_t)nn_hal_read32(dev->hal, NN_REG_RESULT);
            dev->last_cycles = nn_hal_read32(dev->hal, NN_REG_CYCLES);
            return NN_OK;
        }
    }
    return NN_ERR_TIMEOUT;
}

static int scalar(nn_accel *dev, enum nn_opcode op, int32_t a, int32_t b,
                  int32_t *result)
{
    if (!result)
        return NN_ERR_ARG;
    nn_hal_write32(dev->hal, NN_REG_OPCODE, (uint32_t)op);
    nn_hal_write32(dev->hal, NN_REG_A, (uint32_t)a);
    nn_hal_write32(dev->hal, NN_REG_B, (uint32_t)b);
    return run(dev, result);
}

int nn_accel_pass(nn_accel *dev, int32_t a, int32_t *result)
{
    return scalar(dev, NN_OP_PASS, a, 0, result);
}

int nn_accel_add(nn_accel *dev, int32_t a, int32_t b, int32_t *result)
{
    return scalar(dev, NN_OP_ADD, a, b, result);
}

int nn_accel_mul(nn_accel *dev, int32_t a, int32_t b, int32_t *result)
{
    return scalar(dev, NN_OP_MUL, a, b, result);
}

int nn_accel_neuron(nn_accel *dev, const int32_t *x, const int32_t *w, size_t n,
                    int32_t bias, enum nn_activation act, int32_t *result)
{
    if (!x || !w || !result || n == 0 || n > NN_MAX_INPUTS)
        return NN_ERR_ARG;

    nn_hal_write32(dev->hal, NN_REG_OPCODE, NN_OP_NEURON);
    nn_hal_write32(dev->hal, NN_REG_NINPUTS, (uint32_t)n);
    nn_hal_write32(dev->hal, NN_REG_BIAS, (uint32_t)bias);
    nn_hal_write32(dev->hal, NN_REG_ACT, (uint32_t)act);
    for (size_t i = 0; i < n; i++) {
        nn_hal_write32(dev->hal, NN_REG_X(i), (uint32_t)x[i]);
        nn_hal_write32(dev->hal, NN_REG_W(i), (uint32_t)w[i]);
    }
    return run(dev, result);
}
