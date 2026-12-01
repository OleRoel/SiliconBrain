/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception */
/*
 * nn_accel.h - Driver API for the nn_accel_avmm FPGA data processor.
 */
#ifndef NN_ACCEL_H
#define NN_ACCEL_H

#include <stddef.h>
#include <stdint.h>

#include "nn_accel_regs.h"
#include "nn_hal.h"

typedef struct {
    nn_hal  *hal;
    uint32_t last_cycles; /* FPGA clock cycles of the last operation */
} nn_accel;

enum nn_status {
    NN_OK          = 0,
    NN_ERR_OPEN    = -1,
    NN_ERR_ID      = -2,
    NN_ERR_TIMEOUT = -3,
    NN_ERR_ARG     = -4,
};

int  nn_accel_open(nn_accel *dev, uint64_t phys_base);
void nn_accel_close(nn_accel *dev);
const char *nn_accel_strerror(int err);

uint32_t nn_accel_id(nn_accel *dev);
int  nn_accel_clear(nn_accel *dev);

/* Scalar operations, values in Q16.16. */
int  nn_accel_pass(nn_accel *dev, int32_t a, int32_t *result);
int  nn_accel_add(nn_accel *dev, int32_t a, int32_t b, int32_t *result);
int  nn_accel_mul(nn_accel *dev, int32_t a, int32_t b, int32_t *result);

/* One neuron: result = act(sum_{i<n} x[i]*w[i] + bias), 1 <= n <= NN_MAX_INPUTS. */
int  nn_accel_neuron(nn_accel *dev, const int32_t *x, const int32_t *w, size_t n,
                     int32_t bias, enum nn_activation act, int32_t *result);

#endif /* NN_ACCEL_H */
