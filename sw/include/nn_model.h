/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception */
/*
 * nn_model.h - Fully connected feed-forward network (MLP) executed neuron by
 *              neuron on the FPGA accelerator.
 *
 * Model text file format ('#' starts a comment, whitespace separated):
 *
 *   layer <n_in> <n_out> <none|relu>
 *   <w_0> <w_1> ... <w_{n_in-1}> <bias>     # one line per output neuron
 *   ...
 *   layer ...                               # next layer, n_in == previous n_out
 */
#ifndef NN_MODEL_H
#define NN_MODEL_H

#include <stddef.h>
#include <stdint.h>

#include "nn_accel.h"

#define NN_MODEL_MAX_LAYERS 8

typedef struct {
    size_t   n_in, n_out;
    enum nn_activation act;
    int32_t *weights; /* n_out * n_in, row major, Q16.16 */
    int32_t *bias;    /* n_out, Q16.16 */
} nn_layer;

typedef struct {
    size_t   n_layers;
    nn_layer layers[NN_MODEL_MAX_LAYERS];
} nn_model;

int  nn_model_load(nn_model *m, const char *path);
void nn_model_free(nn_model *m);
size_t nn_model_inputs(const nn_model *m);
size_t nn_model_outputs(const nn_model *m);

/* Run on the FPGA. in/out in Q16.16; out must hold nn_model_outputs() values.
 * total_cycles (optional) receives the summed FPGA compute cycles. */
int nn_model_forward_fpga(const nn_model *m, nn_accel *dev, const int32_t *in,
                          int32_t *out, uint64_t *total_cycles);

/* Same network on the CPU in double precision, for verification. */
void nn_model_forward_cpu(const nn_model *m, const double *in, double *out);

#endif /* NN_MODEL_H */
