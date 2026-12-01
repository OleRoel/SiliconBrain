/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception */
/*
 * nn_model.c - MLP loader and feed-forward on FPGA / CPU.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fixed_point.h"
#include "nn_model.h"

/* Reads the next whitespace separated token, skipping '#' comments. */
static int next_token(FILE *f, char *buf, size_t len)
{
    int c;
    for (;;) {
        c = fgetc(f);
        if (c == EOF)
            return 0;
        if (c == '#') {
            while ((c = fgetc(f)) != EOF && c != '\n')
                ;
            continue;
        }
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r')
            break;
    }
    size_t i = 0;
    do {
        if (i + 1 < len)
            buf[i++] = (char)c;
        c = fgetc(f);
    } while (c != EOF && c != ' ' && c != '\t' && c != '\n' && c != '\r' && c != '#');
    if (c == '#')
        ungetc(c, f);
    buf[i] = '\0';
    return 1;
}

static int next_number(FILE *f, double *v)
{
    char tok[64], *end;
    if (!next_token(f, tok, sizeof(tok)))
        return 0;
    *v = strtod(tok, &end);
    return *end == '\0';
}

int nn_model_load(nn_model *m, const char *path)
{
    memset(m, 0, sizeof(*m));
    FILE *f = fopen(path, "r");
    if (!f) {
        perror(path);
        return -1;
    }

    char tok[64];
    while (next_token(f, tok, sizeof(tok))) {
        if (strcmp(tok, "layer") != 0) {
            fprintf(stderr, "%s: expected 'layer', got '%s'\n", path, tok);
            goto fail;
        }
        if (m->n_layers == NN_MODEL_MAX_LAYERS) {
            fprintf(stderr, "%s: too many layers (max %d)\n", path, NN_MODEL_MAX_LAYERS);
            goto fail;
        }
        nn_layer *L = &m->layers[m->n_layers];
        double din, dout;
        char act[16];
        if (!next_number(f, &din) || !next_number(f, &dout) ||
            !next_token(f, act, sizeof(act))) {
            fprintf(stderr, "%s: bad layer header\n", path);
            goto fail;
        }
        L->n_in = (size_t)din;
        L->n_out = (size_t)dout;
        if (L->n_in < 1 || L->n_in > NN_MAX_INPUTS || L->n_out < 1) {
            fprintf(stderr, "%s: layer %zu: n_in must be 1..%u, n_out >= 1\n",
                    path, m->n_layers, NN_MAX_INPUTS);
            goto fail;
        }
        if (m->n_layers > 0 && L->n_in != m->layers[m->n_layers - 1].n_out) {
            fprintf(stderr, "%s: layer %zu: n_in %zu != previous n_out %zu\n", path,
                    m->n_layers, L->n_in, m->layers[m->n_layers - 1].n_out);
            goto fail;
        }
        if (strcmp(act, "relu") == 0)
            L->act = NN_ACT_RELU;
        else if (strcmp(act, "none") == 0)
            L->act = NN_ACT_NONE;
        else {
            fprintf(stderr, "%s: unknown activation '%s'\n", path, act);
            goto fail;
        }

        L->weights = calloc(L->n_in * L->n_out, sizeof(int32_t));
        L->bias = calloc(L->n_out, sizeof(int32_t));
        m->n_layers++; /* count now so nn_model_free releases it on failure */
        if (!L->weights || !L->bias)
            goto fail;

        for (size_t o = 0; o < L->n_out; o++) {
            double v;
            for (size_t i = 0; i < L->n_in; i++) {
                if (!next_number(f, &v))
                    goto bad_num;
                L->weights[o * L->n_in + i] = q16_from_double(v);
            }
            if (!next_number(f, &v))
                goto bad_num;
            L->bias[o] = q16_from_double(v);
        }
    }

    fclose(f);
    if (m->n_layers == 0) {
        fprintf(stderr, "%s: no layers defined\n", path);
        return -1;
    }
    return 0;

bad_num:
    fprintf(stderr, "%s: layer %zu: missing or invalid weight/bias value\n", path,
            m->n_layers - 1);
fail:
    fclose(f);
    nn_model_free(m);
    return -1;
}

void nn_model_free(nn_model *m)
{
    for (size_t l = 0; l < m->n_layers; l++) {
        free(m->layers[l].weights);
        free(m->layers[l].bias);
    }
    memset(m, 0, sizeof(*m));
}

size_t nn_model_inputs(const nn_model *m)
{
    return m->layers[0].n_in;
}

size_t nn_model_outputs(const nn_model *m)
{
    return m->layers[m->n_layers - 1].n_out;
}

int nn_model_forward_fpga(const nn_model *m, nn_accel *dev, const int32_t *in,
                          int32_t *out, uint64_t *total_cycles)
{
    int32_t buf_a[64], buf_b[64];
    const int32_t *cur = in;
    uint64_t cycles = 0;

    for (size_t l = 0; l < m->n_layers; l++) {
        const nn_layer *L = &m->layers[l];
        int32_t *dst = (l == m->n_layers - 1) ? out : ((l & 1) ? buf_b : buf_a);
        if (dst != out && L->n_out > 64)
            return NN_ERR_ARG;

        for (size_t o = 0; o < L->n_out; o++) {
            int rc = nn_accel_neuron(dev, cur, &L->weights[o * L->n_in], L->n_in,
                                     L->bias[o], L->act, &dst[o]);
            if (rc != NN_OK)
                return rc;
            cycles += dev->last_cycles;
        }
        cur = dst;
    }
    if (total_cycles)
        *total_cycles = cycles;
    return NN_OK;
}

void nn_model_forward_cpu(const nn_model *m, const double *in, double *out)
{
    double buf_a[64], buf_b[64];
    const double *cur = in;

    for (size_t l = 0; l < m->n_layers; l++) {
        const nn_layer *L = &m->layers[l];
        double *dst = (l == m->n_layers - 1) ? out : ((l & 1) ? buf_b : buf_a);
        for (size_t o = 0; o < L->n_out; o++) {
            double s = q16_to_double(L->bias[o]);
            for (size_t i = 0; i < L->n_in; i++)
                s += cur[i] * q16_to_double(L->weights[o * L->n_in + i]);
            if (L->act == NN_ACT_RELU && s < 0.0)
                s = 0.0;
            dst[o] = s;
        }
        cur = dst;
    }
}
