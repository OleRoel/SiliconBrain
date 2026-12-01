/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception */
/*
 * nnfpga - CLI for the DE25 FPGA data processor / neural network accelerator.
 *
 * Values are pushed to the FPGA through the lightweight HPS-to-FPGA bridge
 * (memory mapped registers), processed there, and the result is printed.
 */
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fixed_point.h"
#include "nn_accel.h"
#include "nn_model.h"

static void usage(const char *prog)
{
    fprintf(stderr,
        "Usage: %s [-b <phys_base>] [-v] <command> [args]\n"
        "\n"
        "Commands:\n"
        "  info                         show ID and status of the FPGA component\n"
        "  pass   <a>                   FPGA returns a (loopback test)\n"
        "  add    <a> <b>               FPGA computes a + b\n"
        "  mul    <a> <b>               FPGA computes a * b\n"
        "  neuron <relu|none> <bias> <x0,x1,..> <w0,w1,..>\n"
        "                               one neuron: act(sum x[i]*w[i] + bias)\n"
        "  forward <model.txt> <x0,x1,..>\n"
        "                               feed-forward a whole MLP on the FPGA and\n"
        "                               compare against a CPU reference\n"
        "  read   <offset>              raw 32-bit register read\n"
        "  write  <offset> <value>      raw 32-bit register write\n"
        "  clear                        abort and clear the accelerator\n"
        "\n"
        "Options:\n"
        "  -b <addr>   physical base address (default 0x%08lx = LWH2F + 0x%lx)\n"
        "  -v          verbose: print raw Q16.16 values and FPGA cycle counts\n"
        "\n"
        "Numbers are real values, converted to Q16.16 fixed point\n"
        "(range %.1f .. %.1f, resolution 1/65536).\n"
        "Backend: %s\n",
        prog, NN_ACCEL_DEFAULT_BASE, NN_ACCEL_OFFSET, Q16_MIN, Q16_MAX,
        nn_hal_backend());
}

static int parse_double(const char *s, double *v)
{
    char *end;
    errno = 0;
    *v = strtod(s, &end);
    if (errno || end == s || *end != '\0') {
        fprintf(stderr, "invalid number: '%s'\n", s);
        return -1;
    }
    if (*v > Q16_MAX || *v < Q16_MIN)
        fprintf(stderr, "warning: %s outside Q16.16 range, will saturate\n", s);
    return 0;
}

static int parse_u32(const char *s, uint32_t *v)
{
    char *end;
    errno = 0;
    unsigned long long x = strtoull(s, &end, 0);
    if (errno || end == s || *end != '\0' || x > 0xFFFFFFFFull) {
        fprintf(stderr, "invalid integer: '%s'\n", s);
        return -1;
    }
    *v = (uint32_t)x;
    return 0;
}

/* Parses "1.0,-2,3.5" into Q16.16 (and optionally double) values. */
static int parse_vector(const char *s, int32_t *q, double *d, size_t max, size_t *n)
{
    char buf[1024];
    if (strlen(s) >= sizeof(buf)) {
        fprintf(stderr, "vector too long\n");
        return -1;
    }
    strcpy(buf, s);
    *n = 0;
    for (char *save = NULL, *tok = strtok_r(buf, ",", &save); tok;
         tok = strtok_r(NULL, ",", &save)) {
        double v;
        if (*n == max) {
            fprintf(stderr, "too many values (max %zu)\n", max);
            return -1;
        }
        if (parse_double(tok, &v))
            return -1;
        q[*n] = q16_from_double(v);
        if (d)
            d[*n] = v;
        (*n)++;
    }
    if (*n == 0) {
        fprintf(stderr, "empty vector\n");
        return -1;
    }
    return 0;
}

static int verbose;

static void print_result(nn_accel *dev, const char *label, int32_t q)
{
    printf("%s%.6f\n", label, q16_to_double(q));
    if (verbose)
        printf("  raw=0x%08x  fpga_cycles=%u\n", (uint32_t)q, dev->last_cycles);
}

static int check(int rc)
{
    if (rc != NN_OK)
        fprintf(stderr, "error: %s\n", nn_accel_strerror(rc));
    return rc;
}

static int cmd_scalar(nn_accel *dev, const char *cmd, int argc, char **argv)
{
    double a, b = 0.0;
    int need = strcmp(cmd, "pass") == 0 ? 1 : 2;
    int32_t r;
    int rc;

    if (argc != need) {
        fprintf(stderr, "%s expects %d argument(s)\n", cmd, need);
        return 2;
    }
    if (parse_double(argv[0], &a) || (need == 2 && parse_double(argv[1], &b)))
        return 2;

    if (strcmp(cmd, "pass") == 0)
        rc = nn_accel_pass(dev, q16_from_double(a), &r);
    else if (strcmp(cmd, "add") == 0)
        rc = nn_accel_add(dev, q16_from_double(a), q16_from_double(b), &r);
    else
        rc = nn_accel_mul(dev, q16_from_double(a), q16_from_double(b), &r);
    if (check(rc))
        return 1;

    print_result(dev, "result = ", r);
    return 0;
}

static int cmd_neuron(nn_accel *dev, int argc, char **argv)
{
    int32_t x[NN_MAX_INPUTS], w[NN_MAX_INPUTS], r;
    size_t nx, nw;
    double bias;
    enum nn_activation act;

    if (argc != 4) {
        fprintf(stderr, "neuron expects: <relu|none> <bias> <x-vector> <w-vector>\n");
        return 2;
    }
    if (strcmp(argv[0], "relu") == 0)
        act = NN_ACT_RELU;
    else if (strcmp(argv[0], "none") == 0)
        act = NN_ACT_NONE;
    else {
        fprintf(stderr, "activation must be 'relu' or 'none'\n");
        return 2;
    }
    if (parse_double(argv[1], &bias) ||
        parse_vector(argv[2], x, NULL, NN_MAX_INPUTS, &nx) ||
        parse_vector(argv[3], w, NULL, NN_MAX_INPUTS, &nw))
        return 2;
    if (nx != nw) {
        fprintf(stderr, "x has %zu values but w has %zu\n", nx, nw);
        return 2;
    }

    if (check(nn_accel_neuron(dev, x, w, nx, q16_from_double(bias), act, &r)))
        return 1;
    print_result(dev, "neuron = ", r);
    return 0;
}

static int cmd_forward(nn_accel *dev, int argc, char **argv)
{
    nn_model m;
    int32_t in_q[NN_MAX_INPUTS];
    double in_d[NN_MAX_INPUTS];
    size_t n;
    uint64_t cycles = 0;
    int ret = 1;

    if (argc != 2) {
        fprintf(stderr, "forward expects: <model.txt> <x-vector>\n");
        return 2;
    }
    if (nn_model_load(&m, argv[0]))
        return 2;
    if (parse_vector(argv[1], in_q, in_d, NN_MAX_INPUTS, &n)) {
        nn_model_free(&m);
        return 2;
    }
    if (n != nn_model_inputs(&m)) {
        fprintf(stderr, "model expects %zu inputs, got %zu\n", nn_model_inputs(&m), n);
        nn_model_free(&m);
        return 2;
    }

    size_t n_out = nn_model_outputs(&m);
    int32_t *out_q = calloc(n_out, sizeof(*out_q));
    double *out_d = calloc(n_out, sizeof(*out_d));
    if (!out_q || !out_d)
        goto done;

    if (check(nn_model_forward_fpga(&m, dev, in_q, out_q, &cycles)))
        goto done;
    nn_model_forward_cpu(&m, in_d, out_d);

    printf("model: %zu layer(s), %zu input(s) -> %zu output(s)\n", m.n_layers, n,
           n_out);
    printf("%-6s %14s %14s %12s\n", "output", "fpga", "cpu_ref", "abs_err");
    for (size_t o = 0; o < n_out; o++) {
        double f = q16_to_double(out_q[o]);
        printf("y[%-3zu] %14.6f %14.6f %12.2e\n", o, f, out_d[o],
               f > out_d[o] ? f - out_d[o] : out_d[o] - f);
    }
    if (verbose)
        printf("fpga compute cycles (sum): %llu\n", (unsigned long long)cycles);
    ret = 0;

done:
    free(out_q);
    free(out_d);
    nn_model_free(&m);
    return ret;
}

int main(int argc, char **argv)
{
    uint64_t base = NN_ACCEL_DEFAULT_BASE;
    int i = 1;

    for (; i < argc && argv[i][0] == '-'; i++) {
        if (strcmp(argv[i], "-b") == 0 && i + 1 < argc) {
            uint32_t b;
            if (parse_u32(argv[++i], &b))
                return 2;
            base = b;
        } else if (strcmp(argv[i], "-v") == 0) {
            verbose = 1;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            return 0;
        } else {
            break; /* e.g. negative number - let the command parse it */
        }
    }
    if (i >= argc) {
        usage(argv[0]);
        return 2;
    }

    const char *cmd = argv[i++];
    int cargc = argc - i;
    char **cargv = &argv[i];

    nn_accel dev;
    int rc = nn_accel_open(&dev, base);
    if (rc != NN_OK) {
        fprintf(stderr, "error: %s (base 0x%llx)\n", nn_accel_strerror(rc),
                (unsigned long long)base);
        return 1;
    }

    int ret;
    if (strcmp(cmd, "info") == 0) {
        uint32_t id = nn_accel_id(&dev);
        uint32_t st = nn_hal_read32(dev.hal, NN_REG_STATUS);
        printf("backend : %s\n", nn_hal_backend());
        printf("base    : 0x%llx\n", (unsigned long long)base);
        printf("id      : 0x%08x (v%u.%u)\n", id, (id >> 8) & 0xFF, id & 0xFF);
        printf("status  : busy=%u done=%u\n", st & NN_STATUS_BUSY ? 1 : 0,
               st & NN_STATUS_DONE ? 1 : 0);
        printf("inputs  : up to %u per neuron, Q16.16 fixed point\n", NN_MAX_INPUTS);
        ret = 0;
    } else if (!strcmp(cmd, "pass") || !strcmp(cmd, "add") || !strcmp(cmd, "mul")) {
        ret = cmd_scalar(&dev, cmd, cargc, cargv);
    } else if (strcmp(cmd, "neuron") == 0) {
        ret = cmd_neuron(&dev, cargc, cargv);
    } else if (strcmp(cmd, "forward") == 0) {
        ret = cmd_forward(&dev, cargc, cargv);
    } else if (strcmp(cmd, "read") == 0 && cargc == 1) {
        uint32_t off;
        ret = 2;
        if (!parse_u32(cargv[0], &off) && off < NN_ACCEL_SPAN && (off & 3) == 0) {
            printf("0x%02x: 0x%08x\n", off, nn_hal_read32(dev.hal, off));
            ret = 0;
        } else {
            fprintf(stderr, "offset must be 4-byte aligned and < 0x%lx\n", NN_ACCEL_SPAN);
        }
    } else if (strcmp(cmd, "write") == 0 && cargc == 2) {
        uint32_t off, val;
        ret = 2;
        if (!parse_u32(cargv[0], &off) && !parse_u32(cargv[1], &val) &&
            off < NN_ACCEL_SPAN && (off & 3) == 0) {
            nn_hal_write32(dev.hal, off, val);
            ret = 0;
        } else {
            fprintf(stderr, "offset must be 4-byte aligned and < 0x%lx\n", NN_ACCEL_SPAN);
        }
    } else if (strcmp(cmd, "clear") == 0) {
        ret = nn_accel_clear(&dev) ? 1 : 0;
    } else {
        fprintf(stderr, "unknown command or wrong arguments: %s\n", cmd);
        usage(argv[0]);
        ret = 2;
    }

    nn_accel_close(&dev);
    return ret;
}
