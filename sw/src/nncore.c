/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception */
/*
 * nncore - run the Clash-generated neural network core on the DE25-Nano.
 *
 * Inputs are written to the core's input memory (shared memory window on
 * the lightweight HPS-to-FPGA bridge), the core is started, and the outputs
 * are read back from its output memory and printed to stdout.
 *
 *   nncore info
 *   nncore run 0 1 1 0                one inference, values as arguments
 *   echo "0,1,1,0" | nncore run       one inference per stdin line
 *   nncore mnist mnist_test.csv -n 100
 *   nncore selftest golden.txt        bit-exact check against nn-train
 *   nncore bench network.qnet mnist_test.csv -n 1000   CPU-only timing
 *   nncore cam watch                  camera -> nn_core in the fabric, print digits
 */
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#include "cam_regs.h"
#include "clock.h"
#include "cam_scale.h"
#include "nn_core_regs.h"
#include "nn_hal.h"
#include "qnet.h"

typedef struct {
    nn_hal  *hal;
    uint32_t hash, n_in, n_out, frac, bits, layers, lanes;
    uint32_t fill;    /* input buffer the next writes go to (mirrors STATUS.FILL) */
    uint32_t started; /* DONE_COUNT value once every started run has finished */
} core_t;

static int verbose;
static int raw_output;

static uint32_t rd(core_t *c, uint32_t off) { return nn_hal_read32(c->hal, off); }
static void wr(core_t *c, uint32_t off, uint32_t v) { nn_hal_write32(c->hal, off, v); }

/* Same rounding as nn-train (NN.Fixed.toFixed): floor(x * 2^f + 0.5), saturated to the core's width. */
static int32_t to_fixed(const core_t *c, double x)
{
    double s = floor(x * ldexp(1.0, (int)c->frac) + 0.5);
    if (isnan(s)) return 0;
    double hi = ldexp(1.0, (int)c->bits - 1) - 1;
    if (s > hi) return (int32_t)hi;
    if (s < -hi - 1) return (int32_t)(-hi - 1);
    return (int32_t)s;
}

static double from_fixed(const core_t *c, int32_t v)
{
    return ldexp((double)v, -(int)c->frac);
}

static int core_open(core_t *c, uint64_t base)
{
    c->hal = nn_hal_open(base, NNC_SPAN);
    if (!c->hal)
        return -1;
    uint32_t id = rd(c, NNC_REG_ID);
    if (id != NNC_ID_VALUE) {
        fprintf(stderr, "error: ID register is 0x%08x, expected 0x%08x at 0x%llx.\n"
                "Is the FPGA image with nn_core loaded and the LWH2F bridge enabled?\n"
                "Run 'nncore probe' for a diagnosis.\n",
                id, NNC_ID_VALUE, (unsigned long long)base);
        nn_hal_close(c->hal);
        return -1;
    }
    uint32_t fmt = rd(c, NNC_REG_FORMAT);
    c->hash = rd(c, NNC_REG_HASH);
    c->n_in = rd(c, NNC_REG_NINPUTS);
    c->n_out = rd(c, NNC_REG_NOUTPUTS);
    c->frac = fmt & 0xFF;
    c->bits = (fmt >> 8) & 0xFF;
    if (c->bits < 2 || c->bits > 16) c->bits = 16;
    c->layers = (fmt >> 16) & 0xFF;
    c->lanes = (fmt >> 24) & 0xFF;
    if (c->n_in == 0 || c->n_in > NNC_MAX_INPUTS || c->n_out == 0 || c->n_out > NNC_MAX_OUTPUTS) {
        fprintf(stderr, "error: implausible core geometry %u -> %u\n", c->n_in, c->n_out);
        nn_hal_close(c->hal);
        return -1;
    }
    /* A run left over from an earlier process has to finish first, then
     * FILL and DONE_COUNT are stable. */
    for (int i = 0; i < 1000000 && (rd(c, NNC_REG_STATUS) & NNC_STATUS_BUSY); i++)
        ;
    c->fill = (rd(c, NNC_REG_STATUS) & NNC_STATUS_FILL) ? 1 : 0;
    c->started = rd(c, NNC_REG_COUNT);
    return 0;
}

/*
 * Inference in steps, so that transfers can overlap with computation:
 *   load()    raw inputs -> FILL buffer (allowed while the core is busy)
 *   start()   wait until the previous run is done, START; returns its buffer
 *   wait()    until every started run has finished
 *   collect() outputs + argmax of a buffer (valid until two STARTs later)
 */
static void load(core_t *c, const int32_t *in)
{
    /* Two 16-bit inputs per bus write (halves the transfers over the bridge). */
    for (uint32_t i = 0; i < c->n_in; i += 2) {
        uint32_t lo = (uint32_t)in[i] & 0xFFFFu;
        uint32_t hi = i + 1 < c->n_in ? ((uint32_t)in[i + 1] & 0xFFFFu) : 0;
        wr(c, NNC_INPUT_PACKED(i / 2), lo | (hi << 16));
    }
}

static int wait_idle(core_t *c)
{
    struct timespec t0, now;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    /* DONE_COUNT is immune to stale DONE bits: it only reaches 'started'
     * once the last START has really finished. */
    while ((int32_t)(rd(c, NNC_REG_COUNT) - c->started) < 0) {
        clock_gettime(CLOCK_MONOTONIC, &now);
        if (now.tv_sec - t0.tv_sec > 2) {
            fprintf(stderr, "error: timeout waiting for nn_core (STATUS=0x%x, count %u, want %u)\n",
                    rd(c, NNC_REG_STATUS), rd(c, NNC_REG_COUNT), c->started);
            return -1;
        }
    }
    return 0;
}

static int start(core_t *c, uint32_t *buf)
{
    if (wait_idle(c)) return -1;
    nn_hal_barrier(c->hal); /* inputs written before START */
    wr(c, NNC_REG_CTRL, NNC_CTRL_START);
    nn_hal_barrier(c->hal); /* START arrived before anything that follows */
    *buf = c->fill;
    c->fill ^= 1;
    c->started++;
    return 0;
}

static void collect(core_t *c, uint32_t buf, int32_t *out, uint32_t *argmax)
{
    for (uint32_t o = 0; o < c->n_out; o++)
        out[o] = (int32_t)rd(c, NNC_OUTPUT(buf, o));
    *argmax = rd(c, NNC_REG_ARGMAX(buf));
}

/* One blocking inference: load, run, read back. */
static int infer(core_t *c, const int32_t *in, int32_t *out, uint32_t *argmax, uint32_t *cycles)
{
    uint32_t buf;
    load(c, in);
    if (start(c, &buf) || wait_idle(c)) return -1;
    collect(c, buf, out, argmax);
    if (cycles) *cycles = rd(c, NNC_REG_CYCLES);
    return 0;
}

static void print_outputs(const core_t *c, const int32_t *out, uint32_t argmax, uint32_t cycles)
{
    for (uint32_t o = 0; o < c->n_out; o++) {
        if (raw_output)
            printf("%s%d", o ? " " : "", out[o]);
        else
            printf("%s%.6f", o ? " " : "", from_fixed(c, out[o]));
    }
    printf("  argmax=%u", argmax);
    if (verbose)
        printf("  cycles=%u (%.1f us @ %.0f MHz)", cycles, cycles * 1e6 / fabric_clock_hz(), fabric_clock_hz() / 1e6);
    printf("\n");
}

/* Parse numbers separated by spaces, commas, tabs or semicolons. */
static size_t parse_numbers(char *s, double *vals, size_t max, int *bad)
{
    size_t n = 0;
    *bad = 0;
    for (char *save = NULL, *tok = strtok_r(s, " ,;\t\r\n", &save); tok;
         tok = strtok_r(NULL, " ,;\t\r\n", &save)) {
        char *end;
        double v = strtod(tok, &end);
        if (*end != '\0') { *bad = 1; return n; }
        if (n < max) vals[n] = v;
        n++;
    }
    return n;
}

static int run_vector(core_t *c, const double *vals, size_t n)
{
    int32_t in[NNC_MAX_INPUTS], out[NNC_MAX_OUTPUTS];
    uint32_t am, cyc;
    if (n != c->n_in) {
        fprintf(stderr, "error: core expects %u inputs, got %zu\n", c->n_in, n);
        return 2;
    }
    for (size_t i = 0; i < n; i++)
        in[i] = to_fixed(c, vals[i]);
    if (infer(c, in, out, &am, &cyc))
        return 1;
    print_outputs(c, out, am, cyc);
    return 0;
}

static int cmd_run(core_t *c, int argc, char **argv)
{
    static double vals[NNC_MAX_INPUTS + 1];
    int bad;
    if (argc > 0) {
        /* Join all arguments, so both "0 1 1 0" and "0,1,1,0" work. */
        size_t len = 0;
        for (int i = 0; i < argc; i++) len += strlen(argv[i]) + 1;
        char *buf = malloc(len + 1);
        if (!buf) return 1;
        buf[0] = '\0';
        for (int i = 0; i < argc; i++) { strcat(buf, argv[i]); strcat(buf, " "); }
        size_t n = parse_numbers(buf, vals, NNC_MAX_INPUTS, &bad);
        free(buf);
        if (bad) { fprintf(stderr, "error: invalid number in arguments\n"); return 2; }
        return run_vector(c, vals, n);
    }
    /* One inference per stdin line. */
    char *line = NULL;
    size_t cap = 0;
    int ret = 0;
    while (getline(&line, &cap, stdin) > 0) {
        if (line[0] == '#' || line[strspn(line, " \t\r\n")] == '\0') continue;
        size_t n = parse_numbers(line, vals, NNC_MAX_INPUTS, &bad);
        if (bad) { fprintf(stderr, "error: invalid number on input line\n"); ret = 2; break; }
        if ((ret = run_vector(c, vals, n))) break;
    }
    free(line);
    return ret;
}

/* ---- Software reference: network.qnet (nn-train's MLPs, fixfold's CNNs), qnet.h ---- */
typedef qnet ref_net;
#define ref_load qnet_load
#define ref_forward qnet_forward

/* MNIST CSV rows: label,p0,...,p783 with pixels 0..255 (pjreddie format).
 * Normalised exactly like the training data: x / 252.45 + 0.01. */
typedef struct { int32_t in[784]; int label; uint32_t buf; } mnist_img;

typedef struct {
    core_t *c;
    FILE *f;
    char *line;
    size_t cap;
    long limit, read, total, correct, mismatches;
    uint64_t cyc_sum;
    const ref_net *ref;
} mnist_run;

/* Next CSV row as raw inputs; 0 at the end (or after -n rows). */
static int mnist_next(mnist_run *m, mnist_img *img)
{
    double vals[785];
    while ((m->limit < 0 || m->read < m->limit) && getline(&m->line, &m->cap, m->f) > 0) {
        int bad;
        size_t n = parse_numbers(m->line, vals, 785, &bad);
        if (bad || n != 785) continue; /* header or malformed line */
        for (int i = 0; i < 784; i++)
            img->in[i] = to_fixed(m->c, vals[i + 1] / 252.45 + 0.01);
        img->label = (int)vals[0];
        m->read++;
        return 1;
    }
    return 0;
}

/* Score one finished image (and compare against the reference). */
static void mnist_score(mnist_run *m, const mnist_img *img, const int32_t *out, uint32_t am, uint32_t cyc)
{
    core_t *c = m->c;
    m->total++;
    if (m->ref) {
        int32_t exp_out[NNC_MAX_OUTPUTS];
        ref_forward(m->ref, img->in, exp_out);
        uint32_t exp_am = 0;
        for (uint32_t o = 1; o < c->n_out; o++)
            if (exp_out[o] > exp_out[exp_am]) exp_am = o;
        if (memcmp(exp_out, out, c->n_out * sizeof(int32_t)) || am != exp_am) {
            if (m->mismatches++ < 5) {
                printf("MISMATCH image %ld (argmax fpga %u, ref %u):\n  fpga:", m->total, am, exp_am);
                for (uint32_t o = 0; o < c->n_out; o++) printf(" %d", out[o]);
                printf("\n  ref :");
                for (uint32_t o = 0; o < c->n_out; o++) printf(" %d", exp_out[o]);
                printf("\n");
            }
        }
    }
    m->correct += (int)am == img->label;
    m->cyc_sum += cyc;
    if (verbose)
        printf("#%ld label=%d predicted=%u %s\n", m->total, img->label, am, (int)am == img->label ? "ok" : "WRONG");
}

/*
 * Pipelined: while image k computes, the results of k-1 are read and scored
 * and image k+1 is parsed and written into the other input buffer, so the
 * core only waits for START between images.
 */
static int mnist_pipelined(mnist_run *m)
{
    static mnist_img img[3];
    int32_t out[NNC_MAX_OUTPUTS];
    mnist_img *cur = &img[0], *prev = NULL, *spare = &img[2], *next = &img[1];
    int have = mnist_next(m, cur);
    if (have) load(m->c, cur->in);
    while (have) {
        if (start(m->c, &cur->buf)) return -1;   /* waits for prev to finish */
        if (prev) {
            uint32_t am;
            uint32_t cyc = rd(m->c, NNC_REG_CYCLES); /* still prev's: cur is running */
            collect(m->c, prev->buf, out, &am);
            mnist_score(m, prev, out, am, cyc);
        }
        have = mnist_next(m, next);
        if (have) load(m->c, next->in);           /* into the other buffer */
        mnist_img *done = cur;
        cur = next;
        next = prev ? prev : spare;
        prev = done;
    }
    if (prev) {
        uint32_t am;
        if (wait_idle(m->c)) return -1;
        collect(m->c, prev->buf, out, &am);
        mnist_score(m, prev, out, am, rd(m->c, NNC_REG_CYCLES));
    }
    return 0;
}

static int mnist_serial(mnist_run *m)
{
    static mnist_img img;
    int32_t out[NNC_MAX_OUTPUTS];
    while (mnist_next(m, &img)) {
        uint32_t am, cyc;
        if (infer(m->c, img.in, out, &am, &cyc)) return -1;
        mnist_score(m, &img, out, am, cyc);
    }
    return 0;
}

static int cmd_mnist(core_t *c, int argc, char **argv)
{
    if (argc < 1) { fprintf(stderr, "usage: nncore mnist <file.csv> [-n count] [-q network.qnet] [--serial]\n"); return 2; }
    long limit = -1;
    const char *qnet = NULL;
    int serial = 0;
    for (int a = 1; a < argc; a++) {
        if (!strcmp(argv[a], "-n") && a + 1 < argc) limit = strtol(argv[++a], NULL, 10);
        else if (!strcmp(argv[a], "-q") && a + 1 < argc) qnet = argv[++a];
        else if (!strcmp(argv[a], "--serial")) serial = 1;
    }
    static ref_net ref;
    int have_ref = 0;
    if (qnet) {
        if (ref_load(&ref, qnet)) return 2;
        if (ref.hash != c->hash) {
            fprintf(stderr, "error: %s is network 0x%08x, FPGA runs 0x%08x\n", qnet, ref.hash, c->hash);
            return 2;
        }
        have_ref = 1;
    }
    if (c->n_in != 784) { fprintf(stderr, "error: core has %u inputs, not an MNIST model\n", c->n_in); return 2; }

    mnist_run m = { .c = c, .limit = limit, .ref = have_ref ? &ref : NULL };
    m.f = fopen(argv[0], "r");
    if (!m.f) { perror(argv[0]); return 2; }
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int err = serial ? mnist_serial(&m) : mnist_pipelined(&m);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    fclose(m.f);
    free(m.line);
    if (err) return 1;
    if (m.total == 0) { fprintf(stderr, "error: no samples read\n"); return 2; }
    double secs = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    printf("accuracy %.2f%% (%ld/%ld)\n", 100.0 * m.correct / m.total, m.correct, m.total);
    printf("fpga compute %.1f us/inference, end-to-end %.1f us/inference (%s, incl. CSV parsing%s)\n",
           (double)m.cyc_sum / m.total * 1e6 / fabric_clock_hz(), secs * 1e6 / m.total,
           serial ? "serial" : "pipelined", have_ref ? " and reference check" : "");
    if (have_ref)
        printf("bit-exact vs. software reference: %ld/%ld images (%ld mismatches)\n",
               m.total - m.mismatches, m.total, m.mismatches);
    if (have_ref && m.mismatches) return 1;
    return 0;
}

/* golden.txt from nn-train: exact raw outputs expected from the hardware. */
typedef struct {
    int32_t in[NNC_MAX_INPUTS], out[NNC_MAX_OUTPUTS];
    uint32_t argmax, buf;
} golden_vec;

/* Compare one result; prints a line per vector and the differences. */
static int golden_check(const core_t *c, const char *mode, int k, const golden_vec *g,
                        const int32_t *out, uint32_t am, uint32_t cyc, unsigned long cycles)
{
    int ok = am == g->argmax && cyc == cycles && !memcmp(out, g->out, c->n_out * sizeof(int32_t));
    printf("%s vector %d: %s (argmax %u, %u cycles)\n", mode, k + 1, ok ? "OK" : "FAIL", am, cyc);
    if (!ok) {
        for (uint32_t o = 0; o < c->n_out; o++)
            if (out[o] != g->out[o]) printf("  y[%u] = %d, expected %d\n", o, out[o], g->out[o]);
        if (am != g->argmax) printf("  argmax %u, expected %u\n", am, g->argmax);
        if (cyc != cycles) printf("  cycles %u, expected %lu\n", cyc, cycles);
    }
    return ok;
}

/*
 * Runs every vector twice: blocking (load, run, read), then pipelined like
 * 'nncore mnist' (START k, read k-1 and load k+1 while k computes), which
 * checks the double buffering on the hardware.
 */
static int cmd_selftest(core_t *c, int argc, char **argv)
{
    if (argc < 1) { fprintf(stderr, "usage: nncore selftest <golden.txt>\n"); return 2; }
    FILE *f = fopen(argv[0], "r");
    if (!f) { perror(argv[0]); return 2; }
    char key[32];
    unsigned long hash = 0, cycles = 0, n_in = 0, n_out = 0;
    int vec = 0, cap = 0;
    golden_vec *gv = NULL;
    while (fscanf(f, "%31s", key) == 1) {
        if (key[0] == '#') { int ch; while ((ch = fgetc(f)) != EOF && ch != '\n'); continue; }
        if (!strcmp(key, "hash")) { if (fscanf(f, "%lx", &hash) != 1) break; }
        else if (!strcmp(key, "cycles")) { if (fscanf(f, "%lu", &cycles) != 1) break; }
        else if (!strcmp(key, "inputs")) { if (fscanf(f, "%lu", &n_in) != 1) break; }
        else if (!strcmp(key, "outputs")) { if (fscanf(f, "%lu", &n_out) != 1) break; }
        else if (!strcmp(key, "frac") || !strcmp(key, "vectors") || !strcmp(key, "lanes")) { unsigned long d; if (fscanf(f, "%lu", &d) != 1) break; }
        else if (!strcmp(key, "in")) {
            if (vec == 0) {
                if (hash != c->hash || n_in != c->n_in || n_out != c->n_out) {
                    fprintf(stderr, "FAIL: FPGA runs network 0x%08x (%u->%u), golden file is for 0x%08lx (%lu->%lu)\n",
                            c->hash, c->n_in, c->n_out, hash, n_in, n_out);
                    fclose(f);
                    return 1;
                }
            }
            if (vec == cap) {
                cap = cap ? 2 * cap : 32;
                golden_vec *n = realloc(gv, (size_t)cap * sizeof(*gv));
                if (!n) { perror("realloc"); fclose(f); free(gv); return 2; }
                gv = n;
            }
            golden_vec *g = &gv[vec];
            for (unsigned long i = 0; i < n_in; i++) if (fscanf(f, "%d", &g->in[i]) != 1) goto parse_error;
            if (fscanf(f, "%31s", key) != 1 || strcmp(key, "out")) goto parse_error;
            for (unsigned long o = 0; o < n_out; o++) if (fscanf(f, "%d", &g->out[o]) != 1) goto parse_error;
            if (fscanf(f, " argmax %u", &g->argmax) != 1) goto parse_error;
            vec++;
        }
    }
    fclose(f);
    if (vec == 0) { fprintf(stderr, "error: no vectors in %s\n", argv[0]); free(gv); return 2; }

    int32_t out[NNC_MAX_OUTPUTS];
    uint32_t am, cyc;
    int ok_serial = 0, ok_pipe = 0;
    for (int k = 0; k < vec; k++) {
        if (infer(c, gv[k].in, out, &am, &cyc)) { free(gv); return 1; }
        ok_serial += golden_check(c, "serial", k, &gv[k], out, am, cyc, cycles);
    }
    load(c, gv[0].in);
    for (int k = 0; k <= vec; k++) {
        if (k < vec && start(c, &gv[k].buf)) { free(gv); return 1; }
        if (k == vec && wait_idle(c)) { free(gv); return 1; }
        if (k > 0) {
            cyc = rd(c, NNC_REG_CYCLES); /* k-1's: k is still running */
            collect(c, gv[k - 1].buf, out, &am);
            ok_pipe += golden_check(c, "pipelined", k - 1, &gv[k - 1], out, am, cyc, cycles);
        }
        if (k + 1 < vec) load(c, gv[k + 1].in);
    }
    free(gv);
    printf("serial: %d/%d, pipelined: %d/%d\n", ok_serial, vec, ok_pipe, vec);
    int all = ok_serial == vec && ok_pipe == vec;
    printf("%d/%d vectors bit-exact%s\n", all ? vec : (ok_serial < ok_pipe ? ok_serial : ok_pipe), vec,
           all ? " (serial and pipelined)" : "");
    return !all;
parse_error:
    fclose(f);
    free(gv);
    fprintf(stderr, "error: malformed golden file\n");
    return 2;
}

/* Diagnose the LWH2F bridge without requiring nn_core: read the GHRD's
 * sysid and button PIO (present in Terasic's original image and ours) and
 * the nn_core ID register. */
static int cmd_probe(uint64_t core_base)
{
    const uint64_t lw = 0x20000000ULL;
    nn_hal *h = nn_hal_open(lw, (core_base - lw) + NNC_SPAN);
    if (!h)
        return 1;
    uint32_t sysid = nn_hal_read32(h, 0x10000);
    uint32_t keys = nn_hal_read32(h, 0x10060);
    uint32_t id = nn_hal_read32(h, (uint32_t)(core_base - lw));
    nn_hal_close(h);
    uint32_t cam_id = 0;
    nn_hal *ch = nn_hal_open(CAM_DEFAULT_BASE, CAM_SPAN); /* unmapped reads are harmless, see cam_feed_state() */
    if (ch) { cam_id = nn_hal_read32(ch, CAM_REG_ID); nn_hal_close(ch); }

    printf("sysid    @0x20010000 : 0x%08x %s\n", sysid,
           sysid == 0xacd5cafe ? "(GHRD sysid - bridge works)" : "(unexpected - bridge disabled or no GHRD loaded?)");
    printf("buttons  @0x20010060 : 0x%08x (KEY1..0, active low; press a key and probe again)\n", keys);
    printf("nn_core  @0x%08llx : 0x%08x %s\n", (unsigned long long)core_base, id,
           id == NNC_ID_VALUE ? "(nn_core present)" : "(nn_core NOT present)");
    printf("camera   @0x%08lx : 0x%08x %s\n", CAM_DEFAULT_BASE, cam_id,
           cam_id == CAM_ID_VALUE ? "(cam_0 present)" : "(no camera block in this image)");
    if (id != NNC_ID_VALUE && sysid == 0xacd5cafe)
        printf("\n=> The bridge works but the FPGA runs an image without nn_core (most likely\n"
               "   Terasic's original design from QSPI flash, loaded at power-on).\n"
               "   Program build/ghrd/output_files/golden_top_hps.sof over JTAG without\n"
               "   power-cycling afterwards (make program), or write it to QSPI (make flash).\n");
    return id == NNC_ID_VALUE ? 0 : 1;
}

/* ---- CPU benchmark: same network on the ARM core, no FPGA access ---- */
typedef struct { int n_in, n_out, act; int16_t *w; int32_t *b; } fast_layer;

/* Exact int16 x int16 dot product with 64-bit accumulation (like the core's 48-bit MAC). */
static int64_t dot16(const int16_t *x, const int16_t *w, int n)
{
    int i = 0;
    int64_t acc = 0;
#ifdef __ARM_NEON
    int64x2_t a0 = vdupq_n_s64(0), a1 = vdupq_n_s64(0);
    for (; i + 8 <= n; i += 8) {
        int16x8_t xv = vld1q_s16(x + i), wv = vld1q_s16(w + i);
        a0 = vpadalq_s32(a0, vmull_s16(vget_low_s16(xv), vget_low_s16(wv)));
        a1 = vpadalq_s32(a1, vmull_high_s16(xv, wv));
    }
    acc = vaddvq_s64(vaddq_s64(a0, a1));
#endif
    for (; i < n; i++) acc += (int32_t)x[i] * w[i];
    return acc;
}

static void fast_forward(const fast_layer *Ls, int n, unsigned frac, const int16_t *in, int32_t *out)
{
    static int16_t buf[2][4096];
    const int16_t *x = in;
    for (int l = 0; l < n; l++) {
        const fast_layer *L = &Ls[l];
        int last = l == n - 1;
        for (int o = 0; o < L->n_out; o++) {
            int64_t acc = (int64_t)L->b[o] * (1LL << frac) + dot16(x, L->w + (size_t)o * L->n_in, L->n_in);
            int64_t s = acc >> frac;
            int32_t v = s > 32767 ? 32767 : s < -32768 ? -32768 : (int32_t)s;
            v = nnc_act_apply(L->act, v);
            if (last) out[o] = v; else buf[l & 1][o] = (int16_t)v;
        }
        x = buf[l & 1];
    }
}

static double now_us(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

static int cmd_bench(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: nncore bench <network.qnet> <file.csv> [-n count] [-r repeats]\n"); return 2; }
    long limit = 1000, reps = 20;
    for (int a = 2; a < argc; a++) {
        if (!strcmp(argv[a], "-n") && a + 1 < argc) limit = strtol(argv[++a], NULL, 10);
        else if (!strcmp(argv[a], "-r") && a + 1 < argc) reps = strtol(argv[++a], NULL, 10);
    }
    if (limit < 1 || reps < 1) { fprintf(stderr, "error: -n and -r must be >= 1\n"); return 2; }

    static ref_net ref;
    if (ref_load(&ref, argv[0])) return 2;
    if (qnet_inputs(&ref) != 784) { fprintf(stderr, "error: network has %d inputs, MNIST needs 784\n", qnet_inputs(&ref)); return 2; }
    if (ref.bits != 16) { fprintf(stderr, "error: bench computes in 16 bits, %s has %u\n", argv[0], ref.bits); return 2; }
    if (!qnet_dense_only(&ref)) { fprintf(stderr, "error: bench times dense layers with none / relu / leaky only (%s has convolutions, pooling or a table activation)\n", argv[0]); return 2; }

    fast_layer fl[QNET_MAX_OPS];
    uint64_t macs = 0;
    for (int l = 0; l < ref.n; l++) {
        const qnet_op *L = &ref.op[l];
        size_t nw = (size_t)L->n_in * L->n_out;
        fl[l] = (fast_layer){ L->n_in, L->n_out, L->act, malloc(nw * sizeof(int16_t)), L->b };
        if (!fl[l].w) return 1;
        for (size_t k = 0; k < nw; k++) {
            if (L->wt[k] < -32768 || L->wt[k] > 32767) { fprintf(stderr, "error: weight outside int16\n"); return 2; }
            fl[l].w[k] = (int16_t)L->wt[k];
        }
        macs += nw;
    }

    /* Preload the images so only the inference itself is timed. */
    core_t dummy = { .frac = ref.frac, .bits = ref.bits };
    mnist_run m = { .c = &dummy, .limit = limit };
    if (!(m.f = fopen(argv[1], "r"))) { perror(argv[1]); return 2; }
    mnist_img *img = malloc(sizeof(mnist_img) * (size_t)limit);
    int16_t *in16 = malloc(sizeof(int16_t) * 784 * (size_t)limit);
    if (!img || !in16) return 1;
    long n = 0;
    while (n < limit && mnist_next(&m, &img[n])) {
        for (int i = 0; i < 784; i++) in16[n * 784 + i] = (int16_t)img[n].in[i];
        n++;
    }
    fclose(m.f);
    free(m.line);
    if (n == 0) { fprintf(stderr, "error: no MNIST rows in %s\n", argv[1]); return 2; }

    int n_out = qnet_outputs(&ref);
    long correct = 0, mismatches = 0;
    for (long k = 0; k < n; k++) {
        int32_t a[NNC_MAX_OUTPUTS], b[NNC_MAX_OUTPUTS];
        ref_forward(&ref, img[k].in, a);
        fast_forward(fl, ref.n, ref.frac, in16 + k * 784, b);
        if (memcmp(a, b, sizeof(int32_t) * (size_t)n_out)) mismatches++;
        int am = 0;
        for (int o = 1; o < n_out; o++) if (b[o] > b[am]) am = o;
        correct += am == img[k].label;
    }

    /* Best pass of 'reps' (least disturbed by the OS); checksum keeps the work alive. */
    volatile int32_t sink = 0;
    double best_ref = 1e30, best_fast = 1e30;
    for (long r = 0; r < reps; r++) {
        int32_t out[NNC_MAX_OUTPUTS];
        double t0 = now_us();
        for (long k = 0; k < n; k++) { ref_forward(&ref, img[k].in, out); sink += out[0]; }
        double t1 = now_us();
        for (long k = 0; k < n; k++) { fast_forward(fl, ref.n, ref.frac, in16 + k * 784, out); sink += out[0]; }
        double t2 = now_us();
        if (t1 - t0 < best_ref) best_ref = t1 - t0;
        if (t2 - t1 < best_fast) best_fast = t2 - t1;
    }
    (void)sink;

    double us_ref = best_ref / n, us_fast = best_fast / n;
    printf("images      : %ld (best of %ld passes, single thread)\n", n, reps);
    printf("MACs/image  : %llu\n", (unsigned long long)macs);
    printf("accuracy    : %.2f %% (%ld/%ld), fast vs. reference: %ld mismatches\n",
           100.0 * correct / n, correct, n, mismatches);
    printf("reference   : %8.2f us/inference  %6.2f GOPS  (scalar int64, as in 'mnist -q')\n",
           us_ref, 2.0 * macs / (us_ref * 1e3));
    printf("%-12s: %8.2f us/inference  %6.2f GOPS  (int16, 64-bit accumulate)\n",
#ifdef __ARM_NEON
           "NEON",
#else
           "int16 C",
#endif
           us_fast, 2.0 * macs / (us_fast * 1e3));
    printf("FPGA (NNC4) : %8.2f us/inference  %6.2f GOPS  (930 cycles @ 100 MHz, for comparison)\n",
           9.3, 2.0 * macs / 9.3e3);
    printf("Tip: pin the core with 'taskset -c <cpu>' to compare A55 and A76 cores.\n");
    return mismatches ? 1 : 0;
}

/* ---- Camera: TRDB-D5M -> cam_0 -> nn_core, all in the fabric (hw/cam) ----
 * cam_0 writes each 28x28 image into nn_core's FILL buffer, starts it and
 * keeps the result; the HPS only reads. While FEED is on, the other
 * commands must not use nn_core ('cam watch' turns it off again on exit). */
static volatile sig_atomic_t cam_stop;
static void cam_on_signal(int sig) { (void)sig; cam_stop = 1; }

/* DIGITS (several digits) as text, leftmost first; "?" for an unsure digit */
static void cam_digits_str(uint32_t dw, char *out)
{
    unsigned n = CAM_DIGITS_COUNT(dw), k;
    for (k = 0; k < n && k < 4; k++)
        out[k] = CAM_DIGITS_UNSURE(dw, k) ? '?' : (char)('0' + CAM_DIGITS_DIGIT(dw, k));
    out[k] = '\0';
}

static void sleep_us(long us)
{
    struct timespec t = { us / 1000000, (us % 1000000) * 1000 };
    nanosleep(&t, NULL);
}

/* -1: no camera block at 'base', 0: feed off, 1: the camera feeds nn_core.
 * Safe on images without cam_0: Platform Designer's router sends unmapped
 * LWH2F addresses to the GHRD's peripheral bridge (pb_cpu_0), so the ID
 * read just returns some other register. */
static void cam_wait_idle(nn_hal *h);

static int cam_feed_state(uint64_t base)
{
    nn_hal *h = nn_hal_open(base, CAM_SPAN);
    if (!h)
        return -1;
    int state = -1;
    if (nn_hal_read32(h, CAM_REG_ID) == CAM_ID_VALUE) {
        state = (nn_hal_read32(h, CAM_REG_CTRL) & CAM_CTRL_FEED) != 0;
        if (!state) cam_wait_idle(h); /* a frame sent just before the feed went off */
    }
    nn_hal_close(h);
    return state;
}

/* Wait until no camera frame is in flight (~0.1 ms per frame). */
static void cam_wait_idle(nn_hal *h)
{
    for (int i = 0; i < 100 && (nn_hal_read32(h, CAM_REG_STATUS) & CAM_ST_BUSY); i++) sleep_us(100);
}

static nn_hal *cam_open(uint64_t base)
{
    nn_hal *h = nn_hal_open(base, CAM_SPAN);
    if (!h)
        return NULL;
    uint32_t id = nn_hal_read32(h, CAM_REG_ID);
    if (id != CAM_ID_VALUE) {
        fprintf(stderr, "error: camera ID register is 0x%08x, expected 0x%08x at 0x%llx.\n"
                "Was the FPGA image built with the camera block (make bitstream, WITH_CAM=1)?\n",
                id, CAM_ID_VALUE, (unsigned long long)base);
        nn_hal_close(h);
        return NULL;
    }
    return h;
}

/* One sensor register access over I2C; returns the value (read) or -1. */
static long cam_i2c(nn_hal *h, int read, unsigned reg, unsigned val)
{
    nn_hal_write32(h, CAM_REG_I2C, (read ? CAM_I2C_READ : 0u) | (reg & 0xFFu) << 16 | (val & 0xFFFFu));
    nn_hal_barrier(h);
    uint32_t r = CAM_I2C_BUSY;
    for (int i = 0; i < 3000 && (r & CAM_I2C_BUSY); i++) { /* init may still run: up to ~60 ms */
        r = nn_hal_read32(h, CAM_REG_I2C);
        if (r & CAM_I2C_BUSY) sleep_us(100);
    }
    if (r & CAM_I2C_BUSY) { fprintf(stderr, "error: I2C access to sensor register 0x%02x timed out\n", reg); return -1; }
    if (r & CAM_I2C_NACK) {
        fprintf(stderr, "error: no I2C acknowledge for sensor register 0x%02x (camera on JP2, powered?)\n", reg);
        return -1;
    }
    return read ? (long)(r & 0xFFFFu) : (long)(val & 0xFFFFu);
}

/* Exposure and the sensor's frame timing from its registers (cam_regs.h). */
static void cam_print_timing(nn_hal *h, const char *prefix, long shutter)
{
    long hb = cam_i2c(h, 1, MT9P001_HBLANK, 0), vb = cam_i2c(h, 1, MT9P001_VBLANK, 0);
    long rm = cam_i2c(h, 1, MT9P001_ROW_MODE, 0), cm = cam_i2c(h, 1, MT9P001_COL_MODE, 0);
    long g = cam_i2c(h, 1, MT9P001_GAIN, 0);
    long pc = cam_i2c(h, 1, MT9P001_PLL_CTRL, 0), p1 = cam_i2c(h, 1, MT9P001_PLL_CFG1, 0);
    long p2 = cam_i2c(h, 1, MT9P001_PLL_CFG2, 0);
    if (hb < 0 || vb < 0 || rm < 0 || cm < 0 || g < 0 || pc < 0 || p1 < 0 || p2 < 0) { printf("%s%ld rows\n", prefix, shutter); return; }
    double xclk = mt9p001_xclkin_hz(fabric_clock_hz());
    double pix = mt9p001_pixclk_hz(xclk, (unsigned)pc, (unsigned)p1, (unsigned)p2);
    double row_s = mt9p001_row_pclk((unsigned)hb, (unsigned)rm, (unsigned)cm) / pix;
    unsigned long rows = mt9p001_frame_rows((unsigned)vb, (unsigned long)shutter);
    printf("%s%ld rows = %.1f ms (%.1f us per row, rows binned %ldx, skipped %ldx), gain 0x%02lx; "
           "sensor frame %lu rows = %.1f fps at %.1f MHz (XCLKIN %.1f)\n", prefix, shutter, shutter * row_s * 1e3, row_s * 1e6,
           ((rm >> 4) & 3) + 1, (rm & 7) + 1, g, rows, 1.0 / (rows * row_s), pix / 1e6, xclk / 1e6);
}

static void cam_status(nn_hal *h, uint64_t base)
{
    uint32_t st = nn_hal_read32(h, CAM_REG_STATUS), ctrl = nn_hal_read32(h, CAM_REG_CTRL);
    uint32_t geom = nn_hal_read32(h, CAM_REG_GEOMETRY), fr = nn_hal_read32(h, CAM_REG_FRAMES);
    uint32_t ft = nn_hal_read32(h, CAM_REG_FRAME_TIME), res = nn_hal_read32(h, CAM_REG_RESULT);
    uint32_t smin = nn_hal_read32(h, CAM_REG_SUM_MIN), smax = nn_hal_read32(h, CAM_REG_SUM_MAX);
    printf("camera   : CAM1 at 0x%llx, sensor 0x%04x%s, I2C %s%s\n", (unsigned long long)base,
           nn_hal_read32(h, CAM_REG_CHIP_ID) & 0xFFFFu, (st & CAM_ST_ID_OK) ? " (MT9P001)" : " (unexpected)",
           (st & CAM_ST_CFG_DONE) ? "configured" : "not configured", (st & CAM_ST_NACK) ? ", NACK seen" : "");
    if (st & CAM_ST_CFG_DONE) {
        long hi = cam_i2c(h, 1, MT9P001_SHUTTER_UPPER, 0), lo = cam_i2c(h, 1, MT9P001_SHUTTER_LOWER, 0);
        if (hi >= 0 && lo >= 0) cam_print_timing(h, "exposure : ", hi << 16 | lo);
    }
    printf("frames   : %u x %u%s, %.1f fps, %u seen, %u complete (16-bit counters)\n",
           geom & 0xFFFFu, geom >> 16, (st & CAM_ST_GEOM_OK) ? "" : " (expected 640 x 480)",
           ft ? fabric_clock_hz() / ft : 0.0, fr & 0xFFFFu, fr >> 16);
    if (smax / (double)CAM_BLOCK_SAMPLES >= CAM_SATURATED)
        printf("warning  : white saturated (brightest block %.0f of 4095): 'nncore cam autoexposure'\n",
               smax / (double)CAM_BLOCK_SAMPLES);
    printf("levels   : block sums %u .. %u (mean %.0f .. %.0f of 4095); stretch %s\n", smin, smax,
           smin / (double)CAM_BLOCK_SAMPLES, smax / (double)CAM_BLOCK_SAMPLES,
           (ctrl & CAM_CTRL_MANUAL) ? "manual" : "auto (frame min..max)");
    if (ctrl & CAM_CTRL_MANUAL)
        printf("           black %.0f, white %.0f (mean of 4095)\n",
               nn_hal_read32(h, CAM_REG_BLACK) / (double)CAM_BLOCK_SAMPLES,
               nn_hal_read32(h, CAM_REG_WHITE) / (double)CAM_BLOCK_SAMPLES);
    printf("           minimum range %.0f\n", nn_hal_read32(h, CAM_REG_MIN_RANGE) / (double)CAM_BLOCK_SAMPLES);
    uint32_t thr = nn_hal_read32(h, CAM_REG_THRESHOLD) & 0xFFu;
    if (thr) printf("threshold: %u (stretched values below it become paper)\n", thr);
    else     printf("threshold: off\n");
    uint32_t md = nn_hal_read32(h, CAM_REG_MIN_DIGIT);
    printf("min digit: box %u pixels, contrast %u of 4095 (less, or no ink, is \"no digit\")\n",
           CAM_MIN_DIGIT_SIDE(md), CAM_MIN_DIGIT_CONTRAST(md) * 16);
    printf("margin   : %.2f (best score less ahead of the second is \"unsure\", HDMI \"?\")\n",
           (nn_hal_read32(h, CAM_REG_MIN_MARGIN) & 0xFFFFu) / 256.0);
    uint32_t nc = nn_hal_read32(h, CAM_REG_NN_CYCLES);
    if (nc && ft)
        printf("timing   : inference %.2f us (%u cycles), camera frame %.1f ms: %u inferences per frame"
               " (HDMI info box)\n", nc * 1e6 / fabric_clock_hz(), nc, ft * 1e3 / fabric_clock_hz(), ft / nc);
    else
        printf("timing   : no camera inference yet (HDMI info box shows \"-\")\n");
    char last[48];
    if (res & CAM_RESULT_NO_DIGIT) snprintf(last, sizeof last, "no digit (argmax %u)", res & 0xFFFFu);
    else if (res & CAM_RESULT_UNSURE) snprintf(last, sizeof last, "unsure (argmax %u)", res & 0xFFFFu);
    else snprintf(last, sizeof last, "digit %u", res & 0xFFFFu);
    printf("feed     : %s, %u frames classified, last %s (nn_core buffer %u, DONE_COUNT %u)\n",
           (ctrl & CAM_CTRL_FEED) ? "ON (camera -> nn_core)" : "off", nn_hal_read32(h, CAM_REG_SEQ),
           last, (res >> 16) & 1u, nn_hal_read32(h, CAM_REG_NN_COUNT));
    uint32_t r2 = nn_hal_read32(h, CAM_RESULT2);
    printf("centring : %s, last shift dx %+d, dy %+d\n", (ctrl & CAM_CTRL_CENTER) ? "on (centre of mass)" : "off",
           CAM_RESULT2_DX(r2), CAM_RESULT2_DY(r2));
    uint32_t bx = nn_hal_read32(h, CAM_BOX);
    if (ctrl & CAM_CTRL_SCALE) {
        if (CAM_BOX_SCALED(bx))
            printf("scaling  : on (box to 20 pixels, as MNIST), last box %dx%d at %d,%d\n",
                   CAM_BOX_W(bx), CAM_BOX_H(bx), CAM_BOX_X0(bx), CAM_BOX_Y0(bx));
        else
            printf("scaling  : on (box to 20 pixels, as MNIST), last frame not scaled (no ink)\n");
    } else {
        printf("scaling  : off\n");
    }
    printf("flat     : %s\n", (ctrl & CAM_CTRL_FLAT) ? "on (block sums corrected with the flat-field gains)"
                                                    : "off ('nncore cam flatfield calibrate' with a white page)");
    if (ctrl & CAM_CTRL_MULTI) {
        uint32_t dw = nn_hal_read32(h, CAM_REG_DIGITS);
        char num[8];
        cam_digits_str(dw, num);
        printf("multi    : on (digits side by side), last %u digit(s) %s\n", CAM_DIGITS_COUNT(dw), num);
    } else {
        printf("multi    : off\n");
    }
    if (st & CAM_ST_CONFLICT)
        printf("warning  : nn_core ran other inferences around a camera run (another nncore command?)\n");
    if (st & CAM_ST_MISMATCH)
        printf("warning  : nn_core is not a 784-input network in the camera block's number format, camera frames are skipped\n");
}

/* Video frame rate from VIDEO_FRAMES, timed between two counter steps (~0.3 s); 0 = no video. */
static double cam_video_hz(nn_hal *h)
{
    double t[2];
    uint32_t n[2];
    for (int k = 0; k < 2; k++) {
        if (k) sleep_us(250000);
        uint32_t c = nn_hal_read32(h, CAM_REG_VIDEO_FRAMES);
        double t0 = now_us();
        while ((n[k] = nn_hal_read32(h, CAM_REG_VIDEO_FRAMES)) == c)
            if (now_us() - t0 > 100e3) return 0.0;
        t[k] = now_us();
    }
    return (n[1] - n[0]) * 1e6 / (t[1] - t[0]);
}

/* One ADV7513 register access over the camera block's HDMI I2C master; value or -1. */
static long cam_tx_i2c(nn_hal *h, int read, unsigned reg, unsigned val)
{
    nn_hal_write32(h, CAM_REG_HDMI_I2C, (read ? CAM_I2C_READ : 0u) | (reg & 0xFFu) << 8 | (val & 0xFFu));
    nn_hal_barrier(h);
    uint32_t r = CAM_I2C_BUSY;
    for (int i = 0; i < 3000 && (r & CAM_I2C_BUSY); i++) { /* a setup may still run: ~10 ms */
        r = nn_hal_read32(h, CAM_REG_HDMI_I2C);
        if (r & CAM_I2C_BUSY) sleep_us(100);
    }
    if (r & CAM_I2C_BUSY) { fprintf(stderr, "error: I2C access to ADV7513 register 0x%02x timed out\n", reg); return -1; }
    if (r & CAM_I2C_NACK) { fprintf(stderr, "error: no I2C acknowledge from the ADV7513 (register 0x%02x)\n", reg); return -1; }
    return read ? (long)(r & 0xFFu) : (long)(val & 0xFFu);
}

static void cam_hdmi_status(nn_hal *h)
{
    uint32_t st = nn_hal_read32(h, CAM_REG_STATUS), info = nn_hal_read32(h, CAM_REG_HDMI_INFO);
    uint32_t ctrl = nn_hal_read32(h, CAM_REG_CTRL);
    printf("hdmi     : ADV7513 %s, %s (%u setups)%s\n",
           (st & CAM_ST_TX_ID_OK) ? "found (0x7511)" : "not found",
           (st & CAM_ST_TX_CFG) ? "set up" : "not set up", info & 0xFFu,
           (st & CAM_ST_TX_NACK) ? ", no I2C acknowledge" : "");
    printf("           monitor %s (HPD %s, monitor sense %s), transmitter powered %s\n",
           (st & CAM_ST_MONITOR) ? "connected" : "not detected", (st & CAM_ST_HPD) ? "high" : "low",
           (st & CAM_ST_MONITOR) ? "yes" : "no", (info >> 16 & 0x40u) ? "down" : "up");
    double hz = cam_video_hz(h);
    if (hz > 0)
        printf("           640 x 480 at %.2f Hz (VIC %u detected), %u frames sent; camera image %s\n", hz,
               info >> 26, nn_hal_read32(h, CAM_REG_VIDEO_FRAMES),
               (ctrl & CAM_CTRL_RAW) ? "linear (preview raw)" : "with the network's levels");
    else
        printf("           no video: the video clock (hdmi_pll, from CLOCK0_50) does not run\n");
}

static void cam_print_image(const uint8_t *img)
{
    static const char ramp[] = " .:-=+*#%@";
    printf("+--------------------------------------------------------+\n");
    for (int y = 0; y < CAM_IMG_SIZE; y++) {
        putchar('|');
        for (int x = 0; x < CAM_IMG_SIZE; x++) {
            char ch = ramp[img[y * CAM_IMG_SIZE + x] * 9 / 255];
            putchar(ch);
            putchar(ch); /* two columns per pixel: terminal cells are about twice as tall */
        }
        printf("|\n");
    }
    printf("+--------------------------------------------------------+\n");
}

/* Turn the feed on, print every classified frame until -n frames or Ctrl-C.
 * --soft-scale (CPU model of the fabric scaler): scale each camera image to MNIST size
 * (cam_scale.h), centre it and classify it on the CPU with the bit-exact model of --qnet;
 * that result is printed as the frame's digit, the fabric's in parentheses.
 * --pixels prints the network's 28x28 input of every frame as one line "pixels: v0 .. v783"
 * (0 = paper .. 255 = ink, row-major; camera training data, hw/cam/test/cam_record.py). */
static int cam_watch(core_t *c, nn_hal *h, int argc, char **argv)
{
    long limit = -1, every = 1;
    int keep = 0, image = 1, soft = 0, pixels = 0;
    const char *qnet = "network.qnet";
    for (int a = 0; a < argc; a++) {
        if (!strcmp(argv[a], "-n") && a + 1 < argc) limit = strtol(argv[++a], NULL, 10);
        else if (!strcmp(argv[a], "--every") && a + 1 < argc) every = strtol(argv[++a], NULL, 10);
        else if (!strcmp(argv[a], "--no-image")) image = 0;
        else if (!strcmp(argv[a], "--keep")) keep = 1;
        else if (!strcmp(argv[a], "--soft-scale")) soft = 1;
        else if (!strcmp(argv[a], "--pixels")) pixels = 1;
        else if (!strcmp(argv[a], "--qnet") && a + 1 < argc) qnet = argv[++a];
        else { fprintf(stderr, "usage: nncore cam watch [-n frames] [--every K] [--no-image] [--keep] [--pixels]\n"
                               "                        [--soft-scale [--qnet network.qnet]]\n"); return 2; }
    }
    if (every < 1) every = 1;
    if (c->n_in != CAM_IMG_SIZE * CAM_IMG_SIZE) {
        fprintf(stderr, "error: core has %u inputs, the camera delivers 28x28\n", c->n_in);
        return 2;
    }
    static ref_net ref;
    if (soft) {
        if (ref_load(&ref, qnet)) return 2;
        if (qnet_inputs(&ref) != CAM_IMG_SIZE * CAM_IMG_SIZE || ref.frac != 8 || ref.hash != c->hash) {
            fprintf(stderr, "error: %s is not the core's network (784 inputs, Q8.8, hash 0x%08x)\n", qnet, c->hash);
            return 2;
        }
        if ((nn_hal_read32(h, CAM_REG_THRESHOLD) & 0xFFu) == 0)
            fprintf(stderr, "warning: threshold off: background noise widens the bounding box ('nncore cam threshold 64')\n");
    }
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = cam_on_signal;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    uint32_t ctrl = nn_hal_read32(h, CAM_REG_CTRL) & CAM_CTRL_MODE;
    nn_hal_write32(h, CAM_REG_CTRL, ctrl | CAM_CTRL_FEED); /* also clears CONFLICT */
    nn_hal_barrier(h);
    uint32_t last = nn_hal_read32(h, CAM_REG_SEQ);
    if (soft && (ctrl & CAM_CTRL_SCALE))
        fprintf(stderr, "warning: the fabric already scales (CTRL.SCALE), --soft-scale scales its result again ('nncore cam scale off')\n");
    printf("feed on (%s levels%s%s%s); Ctrl-C to stop%s\n", (ctrl & CAM_CTRL_MANUAL) ? "manual" : "auto",
           (ctrl & CAM_CTRL_SCALE) ? ", scaling" : "",
           (ctrl & CAM_CTRL_CENTER) ? ", centring" : "",
           soft ? ", scaled and classified on the CPU (--soft-scale)" : "",
           keep ? ", the feed stays on (--keep)" : "");

    int ret = 0;
    long shown = 0;
    while (!cam_stop && (limit < 0 || shown < limit)) {
        uint32_t seq;
        double t0 = now_us();
        while ((seq = nn_hal_read32(h, CAM_REG_SEQ)) == last && !cam_stop) {
            if (now_us() - t0 > 2e6) {
                uint32_t st = nn_hal_read32(h, CAM_REG_STATUS);
                fprintf(stderr, "error: no classified frame for 2 s (STATUS 0x%x, FRAMES 0x%08x):%s%s%s\n", st,
                        nn_hal_read32(h, CAM_REG_FRAMES),
                        (st & CAM_ST_CFG_DONE) ? "" : " sensor not configured;",
                        (st & CAM_ST_GEOM_OK) ? "" : " no 640x480 frames;",
                        (st & CAM_ST_MISMATCH) ? " nn_core format mismatch;" : "");
                ret = 1;
                goto out;
            }
            sleep_us(2000);
        }
        if (cam_stop) break;

        /* Consistent snapshot: SEQ unchanged across the reads. The outputs
         * stay in nn_core's buffer until two camera frames later. */
        uint8_t img[CAM_IMG_SIZE * CAM_IMG_SIZE];
        int32_t out[NNC_MAX_OUTPUTS];
        uint32_t res = 0, r2 = 0, box = 0;
        for (int tries = 0; tries < 4; tries++) {
            seq = nn_hal_read32(h, CAM_REG_SEQ);
            res = nn_hal_read32(h, CAM_REG_RESULT);
            r2  = nn_hal_read32(h, CAM_RESULT2);
            box = nn_hal_read32(h, CAM_BOX);
            for (unsigned w = 0; w < CAM_IMG_WORDS; w++) {
                uint32_t v = nn_hal_read32(h, CAM_IMAGE(w));
                for (unsigned b = 0; b < 4; b++) img[4 * w + b] = (uint8_t)(v >> (8 * b));
            }
            for (uint32_t o = 0; o < c->n_out; o++)
                out[o] = (int32_t)rd(c, NNC_OUTPUT((res >> 16) & 1u, o));
            if (nn_hal_read32(h, CAM_REG_SEQ) == seq) break;
        }
        uint32_t missed = seq - last - 1;
        last = seq;
        shown++;
        unsigned digit = res & 0xFFFFu;
        int dx = CAM_RESULT2_DX(r2), dy = CAM_RESULT2_DY(r2), bw = 0, bh = 0;
        if (soft) {
            uint8_t sc[CAM_IMG_SIZE * CAM_IMG_SIZE];
            int32_t q[CAM_IMG_SIZE * CAM_IMG_SIZE];
            cam_scale(img, sc, &bw, &bh);
            cam_centre(sc, img, &dx, &dy);
            for (int i = 0; i < CAM_IMG_SIZE * CAM_IMG_SIZE; i++) q[i] = cam_norm_q88(img[i]);
            ref_forward(&ref, q, out);
            digit = 0;
            for (uint32_t o = 1; o < c->n_out; o++)
                if (out[o] > out[digit]) digit = o; /* first maximum, as the core's ARGMAX */
        }
        printf("frame %u: digit %u  scores", seq, digit);
        for (uint32_t o = 0; o < c->n_out; o++) {
            if (raw_output) printf(" %d", out[o]);
            else printf(" %.2f", from_fixed(c, out[o]));
        }
        if (soft || (ctrl & (CAM_CTRL_CENTER | CAM_CTRL_SCALE))) printf("  shift %+d,%+d", dx, dy);
        if (res & CAM_RESULT_NO_DIGIT) printf("  no-digit");
        else if (res & CAM_RESULT_UNSURE) printf("  unsure");
        if (ctrl & CAM_CTRL_MULTI) {
            char num[8];
            uint32_t dw = nn_hal_read32(h, CAM_REG_DIGITS);
            cam_digits_str(dw, num);
            printf("  digits %s", CAM_DIGITS_COUNT(dw) ? num : "-");
        }
        if (soft) printf("  box %dx%d  (fabric: digit %u)", bw, bh, res & 0xFFFFu);
        else if (CAM_BOX_SCALED(box)) printf("  box %dx%d", CAM_BOX_W(box), CAM_BOX_H(box));
        if (missed) printf("  (%u frames not shown)", missed);
        printf("\n");
        if (pixels) {
            printf("pixels:");
            for (int i = 0; i < CAM_IMG_SIZE * CAM_IMG_SIZE; i++) printf(" %u", img[i]);
            printf("\n");
        }
        if (image && (shown - 1) % every == 0)
            cam_print_image(img);
        fflush(stdout);
    }
out:;
    int conflict = (nn_hal_read32(h, CAM_REG_STATUS) & CAM_ST_CONFLICT) != 0; /* writing CTRL clears it */
    if (!keep) {
        nn_hal_write32(h, CAM_REG_CTRL, nn_hal_read32(h, CAM_REG_CTRL) & ~CAM_CTRL_FEED);
        nn_hal_barrier(h);
        cam_wait_idle(h); /* nn_core is idle for the next command */
        printf("feed off\n");
    }
    if (conflict) {
        fprintf(stderr, "warning: nn_core ran other inferences while the camera fed it\n");
        if (!ret) ret = 1;
    }
    return ret;
}

/* Levels in mean 12-bit sample units (0..4095); the hardware compares block sums. */
static uint32_t cam_level(const char *s)
{
    double v = strtod(s, NULL);
    if (v < 0) v = 0;
    if (v > 4095) v = 4095;
    return (uint32_t)(v * CAM_BLOCK_SAMPLES + 0.5);
}

/* Whole camera frame from the HDMI preview buffer (cam_nn GRAB): 320x240 quads of the
 * 640x480 frame, (R + G + G + B) / 16 in 10 bit, as a 16-bit PGM (maxval 1023). The buffer
 * keeps the next complete frame (the HDMI preview shows it meanwhile) and is let go afterwards. */
static int cam_grab(nn_hal *h, const char *path)
{
    static uint16_t fb[CAM_FB_W * CAM_FB_H];
    const unsigned n = CAM_FB_W * CAM_FB_H;
    uint32_t g;
    int t;

    nn_hal_write32(h, CAM_REG_GRAB, 0);       /* a frame held from before is let go */
    nn_hal_barrier(h);
    sleep_us(1000);
    nn_hal_write32(h, CAM_REG_GRAB, CAM_GRAB_FREEZE);
    nn_hal_barrier(h);
    double t0 = now_us();
    for (t = 0; t < 1000 && !((g = nn_hal_read32(h, CAM_REG_GRAB)) & CAM_GRAB_FROZEN); t++) sleep_us(1000);
    if (!(g & CAM_GRAB_FROZEN)) {
        nn_hal_write32(h, CAM_REG_GRAB, 0);
        fprintf(stderr, "error: no complete camera frame within 1 s (GRAB = 0x%08x; camera running?)\n", g);
        return 1;
    }
    double t1 = now_us();
    for (unsigned a = 0; a < n; a += 3) {
        uint32_t w = 0;
        nn_hal_write32(h, CAM_REG_FB_ADDR, a);
        /* the words come from the level port, which a running search holds for up to ~50 ms */
        double tw = now_us();
        while (!((w = nn_hal_read32(h, CAM_REG_FB_DATA)) & CAM_FB_READY) && now_us() - tw < 200000.0) {}
        if (!(w & CAM_FB_READY)) {
            nn_hal_write32(h, CAM_REG_GRAB, 0);
            fprintf(stderr, "error: preview buffer word %u not READY (FB_DATA = 0x%08x)\n", a, w);
            return 1;
        }
        for (unsigned k = 0; k < 3 && a + k < n; k++) fb[a + k] = (uint16_t)((w >> (10 * k)) & 0x3FFu);
    }
    double t2 = now_us();
    nn_hal_write32(h, CAM_REG_GRAB, 0);

    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return 2; }
    fprintf(f, "P5\n%u %u\n1023\n", CAM_FB_W, CAM_FB_H);
    unsigned lo = 1023, hi = 0;
    for (unsigned i = 0; i < n; i++) {
        fputc(fb[i] >> 8, f);
        fputc(fb[i] & 0xFF, f);
        if (fb[i] < lo) lo = fb[i];
        if (fb[i] > hi) hi = fb[i];
    }
    if (fclose(f)) { perror(path); return 2; }
    printf("grab: %ux%u frame (2x2 quads of 640x480, 10 bit) to %s, values %u .. %u;"
           " frame after %.0f ms, read in %.0f ms\n", CAM_FB_W, CAM_FB_H, path, lo, hi,
           (t1 - t0) / 1e3, (t2 - t1) / 1e3);
    return 0;
}

/* Whole-image search (CTRL.SEARCH): settings, then the last list (read until SEARCH_SEQ
   did not change while reading it) */
static int cam_search(core_t *c, nn_hal *h, int argc, char **argv)
{
    uint32_t ctrl = nn_hal_read32(h, CAM_REG_CTRL) & CAM_CTRL_MODE;
    if (argc > 0 && !strcmp(argv[0], "on")) {
        if (c->n_in != CAM_IMG_SIZE * CAM_IMG_SIZE || c->n_out != 11) {
            fprintf(stderr, "error: core is %u -> %u, the search needs 784 -> 11 (output 10 = background)\n",
                    c->n_in, c->n_out);
            return 2;
        }
        nn_hal_write32(h, CAM_REG_CTRL, (ctrl & ~CAM_CTRL_FEED) | CAM_CTRL_SEARCH);
        printf("search on: every frame is searched for digits (HDMI shows boxes); 'nncore cam search off' ends it\n");
        return 0;
    }
    if (argc > 0 && !strcmp(argv[0], "off")) {
        nn_hal_write32(h, CAM_REG_CTRL, ctrl & ~CAM_CTRL_SEARCH);
        printf("search off\n");
        return 0;
    }
    if (argc > 0 && !strcmp(argv[0], "margin")) {
        char *end = "";
        double t = argc > 1 ? strtod(argv[1], &end) : -1;
        if (argc != 2 || *end || t < 0 || t > 255) {
            fprintf(stderr, "usage: nncore cam search margin <score 0..255>\n");
            return 2;
        }
        nn_hal_write32(h, CAM_REG_SEARCH_MARGIN, (uint32_t)(t * 256.0 + 0.5));
    } else if (argc > 0) {
        fprintf(stderr, "usage: nncore cam search [on|off|margin <score>]\n");
        return 2;
    }
    uint32_t mg = nn_hal_read32(h, CAM_REG_SEARCH_MARGIN) & 0xFFFFu;
    printf("search %s, margin %.2f\n", (ctrl & CAM_CTRL_SEARCH) ? "on" : "off", mg / 256.0);
    uint32_t seq, info = 0, cyc = 0, da[CAM_SEARCH_MAX_DETS], db[CAM_SEARCH_MAX_DETS];
    for (int tries = 0; tries < 10; tries++) {
        seq  = nn_hal_read32(h, CAM_REG_SEARCH_SEQ);
        info = nn_hal_read32(h, CAM_REG_SEARCH_INFO);
        cyc  = nn_hal_read32(h, CAM_REG_SEARCH_CYCLES);
        for (uint32_t k = 0; k < CAM_SEARCH_MAX_DETS; k++) {
            nn_hal_write32(h, CAM_REG_DET_INDEX, k);
            da[k] = nn_hal_read32(h, CAM_REG_DET_A);
            db[k] = nn_hal_read32(h, CAM_REG_DET_B);
        }
        if (nn_hal_read32(h, CAM_REG_SEARCH_SEQ) == seq)
            break;
    }
    if (info & CAM_SEARCH_MISMATCH)
        printf("MISMATCH: nn_core is not 784 -> 11 inputs/outputs in the camera block's number format\n");
    if (!seq) {
        printf("no search finished yet\n");
        return 0;
    }
    printf("search %u: %u windows through the network in %.1f ms, %u detection(s)\n", seq,
           CAM_SEARCH_RUN(info), cyc * 1e3 / fabric_clock_hz(), CAM_SEARCH_N(info));
    static const unsigned block[5] = {24, 16, 8, 4, 2};
    for (uint32_t k = 0; k < CAM_SEARCH_MAX_DETS; k++) {
        if (!(da[k] & CAM_DET_VALID)) continue;
        unsigned lv = CAM_DET_LEVEL(da[k]);
        printf("  digit %u at (%u, %u), box %u px, margin %.2f\n", CAM_DET_DIGIT(da[k]),
               CAM_DET_CX(da[k]), CAM_DET_CY(da[k]), lv < 5 ? 20 * block[lv] : 0,
               (db[k] & 0x1FFFFu) / 256.0);
    }
    return 0;
}

static int cmd_cam(core_t *c, uint64_t cam_base, int argc, char **argv)
{
    const char *sub = argc > 0 ? argv[0] : "status";
    nn_hal *h = cam_open(cam_base);
    if (!h)
        return 1;
    int ret = 0;
    if (!strcmp(sub, "status")) {
        cam_status(h, cam_base);
        cam_hdmi_status(h);
    } else if (!strcmp(sub, "watch")) {
        ret = cam_watch(c, h, argc - 1, argv + 1);
    } else if (!strcmp(sub, "start")) {
        if (c->n_in != CAM_IMG_SIZE * CAM_IMG_SIZE) {
            fprintf(stderr, "error: core has %u inputs, the camera delivers 28x28\n", c->n_in);
            ret = 2;
        } else {
            nn_hal_write32(h, CAM_REG_CTRL, (nn_hal_read32(h, CAM_REG_CTRL) & CAM_CTRL_MODE) | CAM_CTRL_FEED);
            printf("feed on: the camera classifies every frame (HDMI shows digit and scores); 'nncore cam stop' ends it\n");
        }
    } else if (!strcmp(sub, "center")) {
        uint32_t ctrl = nn_hal_read32(h, CAM_REG_CTRL) & CAM_CTRL_MODE;
        if (argc > 1 && !strcmp(argv[1], "on")) ctrl |= CAM_CTRL_CENTER;
        else if (argc > 1 && !strcmp(argv[1], "off")) ctrl &= ~CAM_CTRL_CENTER;
        else if (argc > 1) { fprintf(stderr, "usage: nncore cam center [on|off]\n"); ret = 2; }
        if (!ret) {
            if (argc > 1) nn_hal_write32(h, CAM_REG_CTRL, ctrl);
            printf("centring %s\n", (ctrl & CAM_CTRL_CENTER)
                   ? "on: the digit's centre of mass is moved to the image centre (as MNIST)"
                   : "off: the centre 28x28 window is used as is");
        }
    } else if (!strcmp(sub, "scale")) {
        uint32_t ctrl = nn_hal_read32(h, CAM_REG_CTRL) & CAM_CTRL_MODE;
        if (argc > 1 && !strcmp(argv[1], "on")) ctrl |= CAM_CTRL_SCALE;
        else if (argc > 1 && !strcmp(argv[1], "off")) ctrl &= ~CAM_CTRL_SCALE;
        else if (argc > 1) { fprintf(stderr, "usage: nncore cam scale [on|off]\n"); ret = 2; }
        if (!ret) {
            if (argc > 1) nn_hal_write32(h, CAM_REG_CTRL, ctrl);
            printf("scaling %s\n", (ctrl & CAM_CTRL_SCALE)
                   ? "on: the digit's bounding box is scaled to 20 pixels before centring (as MNIST)"
                   : "off: the digit keeps the size the camera sees");
        }
    } else if (!strcmp(sub, "threshold")) {
        if (argc > 1) {
            char *end;
            long t = strtol(argv[1], &end, 0);
            if (!strcmp(argv[1], "off")) t = 0;
            else if (*end || t < 0 || t > 255) { fprintf(stderr, "usage: nncore cam threshold [0..255|off]\n"); ret = 2; }
            if (!ret) nn_hal_write32(h, CAM_REG_THRESHOLD, (uint32_t)t);
        }
        if (!ret) {
            uint32_t t = nn_hal_read32(h, CAM_REG_THRESHOLD) & 0xFFu;
            if (t) printf("threshold %u: stretched values below %u (of 255 = ink) become paper\n", t, t);
            else   printf("threshold off: every stretched value is kept\n");
        }
    } else if (!strcmp(sub, "flatfield")) {
        /* flat-field gains (cam_nn_feeder 1a): calibrate on a white page, switch, show,
         * save to / load from a file of 784 gains (Q3.13, 8192 = 1.0) */
        const char *what = argc > 1 ? argv[1] : "status";
        uint32_t ctrl = nn_hal_read32(h, CAM_REG_CTRL) & CAM_CTRL_MODE;
        uint16_t g[784];
        if (!strcmp(what, "calibrate")) {
            nn_hal_write32(h, CAM_REG_CTRL, ctrl | CAM_CTRL_FLAT_CAL);
            int t;
            for (t = 0; t < 400 && (nn_hal_read32(h, CAM_REG_STATUS) & CAM_ST_FLAT_CAL); t++) sleep_us(10000);
            if (nn_hal_read32(h, CAM_REG_STATUS) & CAM_ST_FLAT_CAL) {
                fprintf(stderr, "error: no calibration frame within 4 s (camera running?)\n");
                ret = 1;
            } else {
                nn_hal_write32(h, CAM_REG_CTRL, ctrl | CAM_CTRL_FLAT);
                printf("flat field calibrated on the current frame (a white page in front of the camera) and on\n");
                if (argc > 2) what = "save"; /* calibrate FILE: save it as well */
            }
        } else if (!strcmp(what, "on") || !strcmp(what, "off")) {
            nn_hal_write32(h, CAM_REG_CTRL, !strcmp(what, "on") ? (ctrl | CAM_CTRL_FLAT) : (ctrl & ~CAM_CTRL_FLAT));
            printf("flat field %s\n", !strcmp(what, "on") ? "on: block sums corrected with the calibrated gains"
                                                           : "off: block sums as the camera delivers them");
        } else if (!strcmp(what, "load") && argc > 2) {
            FILE *f = fopen(argv[2], "r");
            if (!f) { perror(argv[2]); return 2; }
            int n = 0;
            unsigned v;
            while (n < 784 && fscanf(f, "%u", &v) == 1 && v <= 65535u) g[n++] = (uint16_t)v;
            fclose(f);
            if (n != 784) { fprintf(stderr, "error: %s: %d gains, expected 784 (0..65535)\n", argv[2], n); return 2; }
            nn_hal_write32(h, CAM_REG_FLAT_INDEX, 0);
            for (int i = 0; i < 784; i++) nn_hal_write32(h, CAM_REG_FLAT_GAIN, g[i]);
            nn_hal_write32(h, CAM_REG_CTRL, ctrl | CAM_CTRL_FLAT);
            printf("flat field loaded from %s and on\n", argv[2]);
        } else if (strcmp(what, "status") && strcmp(what, "show") && !(!strcmp(what, "save") && argc > 2)) {
            fprintf(stderr, "usage: nncore cam flatfield [status | calibrate [FILE] | on | off | show | save FILE | load FILE]\n");
            ret = 2;
        }
        if (!ret) {
            nn_hal_write32(h, CAM_REG_FLAT_INDEX, 0);
            for (int i = 0; i < 784; i++) g[i] = (uint16_t)nn_hal_read32(h, CAM_REG_FLAT_GAIN);
            unsigned gmin = 65535, gmax = 0;
            for (int i = 0; i < 784; i++) { if (g[i] < gmin) gmin = g[i]; if (g[i] > gmax) gmax = g[i]; }
            ctrl = nn_hal_read32(h, CAM_REG_CTRL);
            printf("flat     : %s, gains %.3f .. %.3f\n", (ctrl & CAM_CTRL_FLAT) ? "on" : "off",
                   gmin / (double)CAM_FLAT_ONE, gmax / (double)CAM_FLAT_ONE);
            if (!strcmp(what, "show")) { /* 7 x 7 means of 4 x 4 blocks */
                for (int by = 0; by < 7; by++) {
                    printf("          ");
                    for (int bx = 0; bx < 7; bx++) {
                        unsigned sum = 0;
                        for (int y = 0; y < 4; y++)
                            for (int x = 0; x < 4; x++) sum += g[(4 * by + y) * 28 + 4 * bx + x];
                        printf(" %5.2f", sum / 16.0 / CAM_FLAT_ONE);
                    }
                    printf("\n");
                }
            }
            if (!strcmp(what, "save")) {
                FILE *f = fopen(argv[2], "w");
                if (!f) { perror(argv[2]); return 2; }
                for (int i = 0; i < 784; i++) fprintf(f, "%u%c", g[i], i % 28 == 27 ? '\n' : ' ');
                fclose(f);
                printf("saved to %s\n", argv[2]);
            }
        }
    } else if (!strcmp(sub, "multi")) {
        uint32_t ctrl = nn_hal_read32(h, CAM_REG_CTRL) & CAM_CTRL_MODE;
        if (argc > 1 && !strcmp(argv[1], "on")) ctrl |= CAM_CTRL_MULTI;
        else if (argc > 1 && !strcmp(argv[1], "off")) ctrl &= ~CAM_CTRL_MULTI;
        else if (argc > 1) { fprintf(stderr, "usage: nncore cam multi [on|off]\n"); ret = 2; }
        if (!ret) {
            if (argc > 1) nn_hal_write32(h, CAM_REG_CTRL, ctrl);
            printf("multi %s\n", (ctrl & CAM_CTRL_MULTI)
                   ? "on: digits side by side (split at empty columns, up to 4) are read as a number (needs scaling)"
                   : "off: the ink in the window is one digit");
        }
    } else if (!strcmp(sub, "margin")) {
        if (argc > 1) {
            char *end;
            double t = strtod(argv[1], &end);
            if (!strcmp(argv[1], "off")) t = 0;
            else if (*end || t < 0 || t > 255) { fprintf(stderr, "usage: nncore cam margin [score 0..255|off]\n"); ret = 2; }
            if (!ret) nn_hal_write32(h, CAM_REG_MIN_MARGIN, (uint32_t)(t * 256.0 + 0.5));
        }
        if (!ret) {
            uint32_t t = nn_hal_read32(h, CAM_REG_MIN_MARGIN) & 0xFFFFu;
            if (t) printf("margin %.2f: a best score less than %.2f ahead of the second is unsure (HDMI \"?\")\n",
                          t / 256.0, t / 256.0);
            else   printf("margin off: every result is sure\n");
        }
    } else if (!strcmp(sub, "mindigit")) {
        uint32_t cur = nn_hal_read32(h, CAM_REG_MIN_DIGIT);
        if (argc > 1) {
            char *end, *end2 = "";
            long t = strtol(argv[1], &end, 0), c = CAM_MIN_DIGIT_CONTRAST(cur) * 16;
            if (argc > 2) c = strtol(argv[2], &end2, 0);
            if (*end || *end2 || t < 0 || t > 28 || c < 0 || c > 4080) {
                fprintf(stderr, "usage: nncore cam mindigit [box 0..28 [contrast 0..4080]]\n");
                ret = 2;
            }
            if (!ret) nn_hal_write32(h, CAM_REG_MIN_DIGIT, (uint32_t)t | (uint32_t)(c / 16) << 8);
        }
        if (!ret) {
            uint32_t r = nn_hal_read32(h, CAM_REG_MIN_DIGIT), t = CAM_MIN_DIGIT_SIDE(r), c = CAM_MIN_DIGIT_CONTRAST(r) * 16;
            printf("min digit: no ink");
            if (t) printf(", a bounding box under %u pixels (of 28)", t);
            if (c) printf(", a frame contrast under %u (of 4095)", c);
            printf(" is no digit\n");
        }
    } else if (!strcmp(sub, "preview")) {
        uint32_t ctrl = nn_hal_read32(h, CAM_REG_CTRL) & CAM_CTRL_MODE;
        if (argc > 1 && !strcmp(argv[1], "raw")) ctrl |= CAM_CTRL_RAW;
        else if (argc > 1 && !strcmp(argv[1], "levels")) ctrl &= ~CAM_CTRL_RAW;
        else if (argc > 1) { fprintf(stderr, "usage: nncore cam preview [levels|raw]\n"); ret = 2; }
        if (!ret) {
            if (argc > 1) nn_hal_write32(h, CAM_REG_CTRL, ctrl);
            printf("HDMI camera image: %s\n", (ctrl & CAM_CTRL_RAW)
                   ? "linear (raw sensor levels, to judge the exposure)"
                   : "stretched with the network's levels (what the network gets, before inverting)");
        }
    } else if (!strcmp(sub, "hdmi")) {
        const char *op = argc > 1 ? argv[1] : "status";
        if (!strcmp(op, "status")) {
            cam_hdmi_status(h);
        } else if (!strcmp(op, "reg") && argc > 2) {
            unsigned reg = (unsigned)strtoul(argv[2], NULL, 0);
            if (argc > 3 && cam_tx_i2c(h, 0, reg, (unsigned)strtoul(argv[3], NULL, 0)) < 0) ret = 1;
            long v = ret ? -1 : cam_tx_i2c(h, 1, reg, 0);
            if (v >= 0) printf("ADV7513 reg 0x%02x = 0x%02lx (%ld)\n", reg & 0xFFu, v, v);
            else ret = 1;
        } else if (!strcmp(op, "reinit")) {
            uint32_t n0 = nn_hal_read32(h, CAM_REG_HDMI_INFO) & 0xFFu;
            nn_hal_write32(h, CAM_REG_CTRL, (nn_hal_read32(h, CAM_REG_CTRL) & CAM_CTRL_MODE) | CAM_CTRL_HDMI_REINIT);
            nn_hal_barrier(h);
            int i = 0;
            for (; i < 100 && (nn_hal_read32(h, CAM_REG_HDMI_INFO) & 0xFFu) == n0; i++) sleep_us(1000);
            if (i == 100) { fprintf(stderr, "error: ADV7513 setup did not run\n"); ret = 1; }
            cam_hdmi_status(h);
        } else {
            fprintf(stderr, "usage: nncore cam hdmi [status | reg <addr> [value] | reinit]\n");
            ret = 2;
        }
    } else if (!strcmp(sub, "stop")) {
        nn_hal_write32(h, CAM_REG_CTRL, nn_hal_read32(h, CAM_REG_CTRL) & ~CAM_CTRL_FEED);
        nn_hal_barrier(h);
        cam_wait_idle(h);
        printf("feed off\n");
    } else if (!strcmp(sub, "autoexposure")) {
        /* Exposure so that the brightest block is at the target (default 90 % of 4095):
         * white not saturated (the flat field and the stretch see real levels), still bright.
         * rows <- rows * target / max, halved while saturated; at most the default 480 rows
         * (longer would lower the frame rate). */
        double target = argc > 1 ? strtod(argv[1], NULL) : CAM_AUTOEXP_TARGET;
        if (target < 500 || target > 4000) { fprintf(stderr, "usage: nncore cam autoexposure [target 500..4000]\n"); return 2; }
        long hi = cam_i2c(h, 1, MT9P001_SHUTTER_UPPER, 0), lo = hi < 0 ? -1 : cam_i2c(h, 1, MT9P001_SHUTTER_LOWER, 0);
        if (lo < 0) return 1;
        long rows = hi << 16 | lo;
        double mx = 0;
        int it;
        for (it = 0; it < 12; it++) {
            uint32_t f0 = nn_hal_read32(h, CAM_REG_FRAMES) >> 16;
            for (int t = 0; t < 200 && ((nn_hal_read32(h, CAM_REG_FRAMES) >> 16) - f0) % 65536u < 3u; t++) sleep_us(10000);
            mx = nn_hal_read32(h, CAM_REG_SUM_MAX) / (double)CAM_BLOCK_SAMPLES;
            long next;
            if (mx >= CAM_SATURATED) next = rows / 2;
            else if (mx > 0.97 * target && mx < 1.03 * target) break;
            else next = (long)(rows * target / (mx > 1 ? mx : 1) + 0.5);
            if (next > CAM_EXPOSURE_MAX) next = CAM_EXPOSURE_MAX;
            if (next < 1) next = 1;
            if (next == rows) break;
            rows = next;
            if (cam_i2c(h, 0, MT9P001_SHUTTER_UPPER, (unsigned)(rows >> 16)) < 0 ||
                cam_i2c(h, 0, MT9P001_SHUTTER_LOWER, (unsigned)(rows & 0xFFFF)) < 0) return 1;
        }
        printf("autoexposure: brightest block %.0f of 4095 (target %.0f) after %d step(s)%s\n", mx, target, it,
               mx >= CAM_SATURATED ? ", still saturated at 1 row" : rows >= CAM_EXPOSURE_MAX && mx < 0.97 * target
               ? ", at the longest exposure (dark scene)" : "");
        cam_print_timing(h, "exposure ", (unsigned long)rows);
    } else if (!strcmp(sub, "exposure")) {
        if (argc > 1) {
            long rows = strtol(argv[1], NULL, 0);
            if (rows < 1 || rows > 0xFFFFF) { fprintf(stderr, "error: exposure must be 1 .. 1048575 rows\n"); ret = 2; }
            else if (cam_i2c(h, 0, MT9P001_SHUTTER_UPPER, (unsigned)(rows >> 16)) < 0 ||
                     cam_i2c(h, 0, MT9P001_SHUTTER_LOWER, (unsigned)(rows & 0xFFFF)) < 0) ret = 1;
        }
        long hi = ret ? -1 : cam_i2c(h, 1, MT9P001_SHUTTER_UPPER, 0);
        long lo = hi < 0 ? -1 : cam_i2c(h, 1, MT9P001_SHUTTER_LOWER, 0);
        if (lo >= 0) cam_print_timing(h, "exposure ", hi << 16 | lo);
        else if (!ret) ret = 1;
    } else if (!strcmp(sub, "levels")) {
        uint32_t ctrl = nn_hal_read32(h, CAM_REG_CTRL);
        if (argc > 1 && !strcmp(argv[1], "auto")) {
            if (argc > 2) nn_hal_write32(h, CAM_REG_MIN_RANGE, cam_level(argv[2]));
            nn_hal_write32(h, CAM_REG_CTRL, ctrl & ~CAM_CTRL_MANUAL);
        } else if (argc > 2) {
            uint32_t black = cam_level(argv[1]), white = cam_level(argv[2]);
            if (black >= white) { fprintf(stderr, "error: black must be below white\n"); ret = 2; }
            else {
                nn_hal_write32(h, CAM_REG_BLACK, black);
                nn_hal_write32(h, CAM_REG_WHITE, white);
                nn_hal_write32(h, CAM_REG_CTRL, ctrl | CAM_CTRL_MANUAL);
            }
        } else if (argc > 1) {
            fprintf(stderr, "usage: nncore cam levels [auto [min_range] | <black> <white>]\n");
            ret = 2;
        }
        if (!ret) {
            ctrl = nn_hal_read32(h, CAM_REG_CTRL);
            printf("levels %s: black %.0f, white %.0f, minimum range %.0f (mean 12-bit units); last frame %.0f .. %.0f\n",
                   (ctrl & CAM_CTRL_MANUAL) ? "manual" : "auto",
                   nn_hal_read32(h, CAM_REG_BLACK) / (double)CAM_BLOCK_SAMPLES,
                   nn_hal_read32(h, CAM_REG_WHITE) / (double)CAM_BLOCK_SAMPLES,
                   nn_hal_read32(h, CAM_REG_MIN_RANGE) / (double)CAM_BLOCK_SAMPLES,
                   nn_hal_read32(h, CAM_REG_SUM_MIN) / (double)CAM_BLOCK_SAMPLES,
                   nn_hal_read32(h, CAM_REG_SUM_MAX) / (double)CAM_BLOCK_SAMPLES);
        }
    } else if (!strcmp(sub, "reg") && argc > 1) {
        unsigned reg = (unsigned)strtoul(argv[1], NULL, 0);
        if (argc > 2 && cam_i2c(h, 0, reg, (unsigned)strtoul(argv[2], NULL, 0)) < 0) ret = 1;
        long v = ret ? -1 : cam_i2c(h, 1, reg, 0);
        if (v >= 0) printf("sensor reg 0x%02x = 0x%04lx (%ld)\n", reg & 0xFFu, v, v);
        else ret = 1;
    } else if (!strcmp(sub, "grab")) {
        if (argc != 2) { fprintf(stderr, "usage: nncore cam grab FILE.pgm\n"); ret = 2; }
        else ret = cam_grab(h, argv[1]);
    } else if (!strcmp(sub, "search")) {
        ret = cam_search(c, h, argc - 1, argv + 1);
    } else if (!strcmp(sub, "reinit")) {
        nn_hal_write32(h, CAM_REG_CTRL, nn_hal_read32(h, CAM_REG_CTRL) | CAM_CTRL_REINIT);
        nn_hal_barrier(h);
        uint32_t st = 0;
        for (int i = 0; i < 200 && !((st = nn_hal_read32(h, CAM_REG_STATUS)) & CAM_ST_CFG_DONE); i++) sleep_us(1000);
        if (!(st & CAM_ST_CFG_DONE)) { fprintf(stderr, "error: sensor configuration did not finish\n"); ret = 1; }
        cam_status(h, cam_base);
    } else {
        fprintf(stderr,
            "usage: nncore cam [status]                 sensor, frames, levels, feed, last digit, HDMI\n"
            "       nncore cam watch [-n N] [--every K] [--no-image] [--keep] [--pixels]\n"
            "                                           feed nn_core from the camera, print digits + image\n"
            "                        [--soft-scale [--qnet F]]   experiment: scale to MNIST size, classify on the CPU\n"
            "       nncore cam start                    feed on and return (digits on the HDMI preview)\n"
            "       nncore cam stop                     feed off (nn_core free for other commands)\n"
            "       nncore cam preview [levels|raw]     HDMI camera image: network's levels or linear\n"
            "       nncore cam center [on|off]          centre the digit by its centre of mass\n"
            "       nncore cam scale [on|off]           scale the digit's bounding box to 20 pixels (as MNIST)\n"
            "       nncore cam threshold [0..255|off]   clear stretched values below it (background)\n"
            "       nncore cam flatfield [calibrate [F]|on|off|show|save F|load F]  flat-field correction\n"
            "                                           (calibrate with a white page in front of the camera)\n"
            "       nncore cam margin [score|off]       unsure (HDMI \"?\") if the best score is less ahead (default 2.5)\n"
            "       nncore cam multi [on|off]           read several digits side by side as a number\n"
            "       nncore cam autoexposure [target]    exposure for the brightest block at target (default 3700 of 4095)\n"
            "       nncore cam mindigit [box [contrast]] no digit below: box side (of 28, default 6), frame\n"
            "                                           contrast (of 4095, default 1024); HDMI shows a dash\n"
            "       nncore cam hdmi [status | reg <addr> [value] | reinit]   ADV7513 transmitter\n"
            "       nncore cam exposure [rows]          sensor shutter width (default 480)\n"
            "       nncore cam levels [auto [min] | <black> <white>]   stretch levels, 12-bit units\n"
            "       nncore cam grab FILE.pgm            whole frame, 320x240 (2x2 quads), 10 bit, as PGM\n"
            "       nncore cam search [on|off|margin S] whole-image digit search (core 784 -> 11), last list\n"
            "       nncore cam reg <addr> [value]       read / write a sensor register (I2C)\n"
            "       nncore cam reinit                   sensor reset + configuration\n");
        ret = 2;
    }
    nn_hal_close(h);
    return ret;
}

static void usage(void)
{
    fprintf(stderr,
        "Usage: nncore [-b base] [-v] [--raw] <command>\n"
        "  info                     core ID, network hash, geometry, number format\n"
        "  run [x0 x1 ...]          one inference; without values: one per stdin line\n"
        "  mnist <file.csv> [-n N]  classify MNIST CSV rows (label,p0..p783), print accuracy\n"
        "  selftest <golden.txt>    bit-exact check against vectors from nn-train\n"
        "  probe                    diagnose bridge / loaded FPGA image (no ID check)\n"
        "  bench <qnet> <csv> [-n N] [-r R]  time the same network on the CPU (no FPGA)\n"
        "  cam [status|watch|start|stop|center|scale|threshold|preview|hdmi|exposure|levels|grab|search|reg|reinit]\n"
        "                           TRDB-D5M camera -> nn_core, HDMI preview\n"
        "Options: -b physical base (default 0x%08lx), --cam camera base (default 0x%08lx),\n"
        "         -v verbose, --raw print raw fixed-point\n"
        "Backend: %s\n", NNC_DEFAULT_BASE, CAM_DEFAULT_BASE, nn_hal_backend());
}

int main(int argc, char **argv)
{
    uint64_t base = NNC_DEFAULT_BASE, cam_base = CAM_DEFAULT_BASE;
    int i = 1;
    for (; i < argc && argv[i][0] == '-' && argv[i][1] != '\0' && !(argv[i][1] >= '0' && argv[i][1] <= '9'); i++) {
        if (!strcmp(argv[i], "-b") && i + 1 < argc) base = strtoull(argv[++i], NULL, 0);
        else if (!strcmp(argv[i], "--cam") && i + 1 < argc) cam_base = strtoull(argv[++i], NULL, 0);
        else if (!strcmp(argv[i], "-v")) verbose = 1;
        else if (!strcmp(argv[i], "--raw")) raw_output = 1;
        else { usage(); return strcmp(argv[i], "-h") && strcmp(argv[i], "--help") ? 2 : 0; }
    }
    if (i >= argc) { usage(); return 2; }
    const char *cmd = argv[i++];
    if (!strcmp(cmd, "probe"))
        return cmd_probe(base);
    if (!strcmp(cmd, "bench"))
        return cmd_bench(argc - i, argv + i);

    /* Before core_open() reads FILL and DONE_COUNT: they must not change behind our back. */
    if ((!strcmp(cmd, "run") || !strcmp(cmd, "mnist") || !strcmp(cmd, "selftest")) && cam_feed_state(cam_base) == 1) {
        fprintf(stderr, "error: the camera is feeding nn_core (camera CTRL.FEED is on); stop it with 'nncore cam stop'\n");
        return 1;
    }
    core_t c;
    if (core_open(&c, base))
        return 1;
    int ret;
    if (!strcmp(cmd, "info")) {
        int cam = cam_feed_state(cam_base);
        printf("backend  : %s\n", nn_hal_backend());
        printf("base     : 0x%llx\n", (unsigned long long)base);
        printf("network  : hash 0x%08x, %u layer(s), %u inputs -> %u outputs\n", c.hash, c.layers, c.n_in, c.n_out);
        printf("format   : Q%u.%u fixed point, %u bit\n", c.bits - c.frac, c.frac, c.bits);
        printf("lanes    : %u parallel MACs\n", c.lanes);
        printf("status   : 0x%x, last run %u cycles\n", rd(&c, NNC_REG_STATUS), rd(&c, NNC_REG_CYCLES));
        if (cam < 0) printf("camera   : no camera block at 0x%llx\n", (unsigned long long)cam_base);
        else printf("camera   : CAM1 at 0x%llx, feed %s ('nncore cam status' for details)\n",
                    (unsigned long long)cam_base, cam ? "ON (camera -> nn_core)" : "off");
        ret = 0;
    } else if (!strcmp(cmd, "run")) ret = cmd_run(&c, argc - i, argv + i);
    else if (!strcmp(cmd, "mnist")) ret = cmd_mnist(&c, argc - i, argv + i);
    else if (!strcmp(cmd, "selftest")) ret = cmd_selftest(&c, argc - i, argv + i);
    else if (!strcmp(cmd, "cam")) ret = cmd_cam(&c, cam_base, argc - i, argv + i);
    else { usage(); ret = 2; }
    nn_hal_close(c.hal);
    return ret;
}
