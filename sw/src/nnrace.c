/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception */
/*
 * nnrace - the same network on the ARM cores and on the FPGA, side by side.
 *
 * The ARM side is fixfold's C target (net.c / net.h, `fixfold c`, from the ONNX file the FPGA
 * core was generated from), compiled into this program. The FPGA side is nn_core, driven from
 * the HPS over the lightweight bridge: preloaded images, double-buffered (the next image is
 * written while the current one computes). Every FPGA result is compared with the C result.
 *
 *   nnrace mnist_test.csv [-n N] [-r passes] [--cpus 0,2] [--fpga-cpu C]
 *        per ARM core: us/inference; FPGA: compute (CYCLES) and over the bus; bit-exactness
 *   nnrace mnist_test.csv --live [--arm-cpu C] [--fpga-cpu C]
 *        a live race: one ARM core and the FPGA work through the same N images at the same
 *        time, with a progress bar each
 *
 * Images are parsed before any timing starts; only inference is timed.
 */
#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "net.h"
#include "nn_core_regs.h"
#include "nn_hal.h"

#define CLOCK_MHZ 100.0 /* nn_core's clock (CYCLES counts it) */
#define MAX_CPUS 16

typedef struct {
    long n;
    int16_t *in;     /* n x NET_INPUTS, raw Q8.8 */
    uint32_t *packed; /* n x NET_INPUTS/2: two inputs per bus word, as nn_core's INPUT_PACKED */
    uint8_t *label;
    int16_t *cpu_out; /* n x NET_OUTPUTS from net_forward */
    int32_t *fpga_out;
} images;

/* ---- helpers ---- */
static double now_us(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

static int pin_to(int cpu)
{
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof set, &set)) { perror("sched_setaffinity"); return -1; }
    return 0;
}

/* "Cortex-A76" etc. from /proc/cpuinfo's CPU part, or "cpu" if unknown. */
static const char *cpu_name(int cpu)
{
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f) return "cpu";
    char line[256];
    int cur = -1;
    unsigned part = 0;
    while (fgets(line, sizeof line, f)) {
        if (sscanf(line, "processor : %d", &cur) == 1) continue;
        if (cur == cpu && sscanf(line, "CPU part : %x", &part) == 1) break;
    }
    fclose(f);
    return part == 0xd05 ? "Cortex-A55" : part == 0xd0b ? "Cortex-A76"
         : part == 0xd03 ? "Cortex-A53" : part == 0xd08 ? "Cortex-A72" : "cpu";
}

/* MNIST CSV rows label,p0..p783 (0..255), normalised like the training data:
 * x / 252.45 + 0.01, to Q8.8 as nncore (floor(x * 2^f + 0.5), saturated). */
static int load_images(images *im, const char *path, long limit)
{
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); return -1; }
    im->in = malloc(sizeof(int16_t) * NET_INPUTS * (size_t)limit);
    im->packed = malloc(sizeof(uint32_t) * (NET_INPUTS / 2) * (size_t)limit);
    im->label = malloc((size_t)limit);
    im->cpu_out = malloc(sizeof(int16_t) * NET_OUTPUTS * (size_t)limit);
    im->fpga_out = malloc(sizeof(int32_t) * NET_OUTPUTS * (size_t)limit);
    if (!im->in || !im->packed || !im->label || !im->cpu_out || !im->fpga_out) { fclose(f); return -1; }
    char *line = NULL;
    size_t cap = 0;
    long n = 0;
    while (n < limit && getline(&line, &cap, f) > 0) {
        char *p = line, *end;
        double v[NET_INPUTS + 1];
        int k = 0;
        for (; k <= NET_INPUTS; k++) {
            v[k] = strtod(p, &end);
            if (end == p) break;
            p = end;
            while (*p == ',' || *p == ' ') p++;
        }
        if (k != NET_INPUTS + 1) continue; /* header or malformed line */
        int16_t *x = im->in + n * NET_INPUTS;
        for (int i = 0; i < NET_INPUTS; i++) {
            double s = floor((v[i + 1] / 252.45 + 0.01) * (1 << NET_FRAC) + 0.5);
            x[i] = (int16_t)(s > 32767 ? 32767 : s < -32768 ? -32768 : s);
        }
        for (int i = 0; i < NET_INPUTS; i += 2)
            im->packed[n * (NET_INPUTS / 2) + i / 2] = ((uint32_t)x[i] & 0xFFFFu) | ((uint32_t)x[i + 1] << 16);
        im->label[n] = (uint8_t)v[0];
        n++;
    }
    free(line);
    fclose(f);
    im->n = n;
    if (n == 0) { fprintf(stderr, "error: no MNIST rows in %s\n", path); return -1; }
    return 0;
}

/* ---- ARM: fixfold's C target ---- */
static atomic_long arm_done, fpga_done;

static void arm_pass(images *im, int count)
{
    for (long k = 0; k < im->n; k++) {
        net_forward(im->in + k * NET_INPUTS, im->cpu_out + k * NET_OUTPUTS);
        if (count) atomic_store_explicit(&arm_done, k + 1, memory_order_relaxed);
    }
}

/* ---- FPGA: nn_core over the lightweight bridge ---- */
typedef struct { nn_hal *hal; uint32_t fill, started; } core_t;

static uint32_t rd(core_t *c, uint32_t off) { return nn_hal_read32(c->hal, off); }
static void wr(core_t *c, uint32_t off, uint32_t v) { nn_hal_write32(c->hal, off, v); }

static int core_open(core_t *c, uint64_t base)
{
    c->hal = nn_hal_open(base, NNC_SPAN);
    if (!c->hal) return -1;
    uint32_t id = rd(c, NNC_REG_ID), hash = rd(c, NNC_REG_HASH);
    if (id != NNC_ID_VALUE) {
        fprintf(stderr, "error: no nn_core at 0x%llx (ID 0x%08x)\n", (unsigned long long)base, id);
        return -1;
    }
    if (hash != NET_HASH || rd(c, NNC_REG_NINPUTS) != NET_INPUTS || rd(c, NNC_REG_NOUTPUTS) != NET_OUTPUTS) {
        fprintf(stderr, "error: the FPGA runs network 0x%08x, net.c is 0x%08x (generate net.c from the same ONNX)\n",
                hash, NET_HASH);
        return -1;
    }
    for (int i = 0; i < 1000000 && (rd(c, NNC_REG_STATUS) & NNC_STATUS_BUSY); i++)
        ;
    c->fill = (rd(c, NNC_REG_STATUS) & NNC_STATUS_FILL) ? 1 : 0;
    c->started = rd(c, NNC_REG_COUNT);
    return 0;
}

static void load(core_t *c, const uint32_t *packed)
{
    for (int i = 0; i < NET_INPUTS / 2; i++) wr(c, NNC_INPUT_PACKED(i), packed[i]);
}

static int wait_idle(core_t *c)
{
    double t0 = now_us();
    while ((int32_t)(rd(c, NNC_REG_COUNT) - c->started) < 0)
        if (now_us() - t0 > 2e6) { fprintf(stderr, "error: timeout waiting for nn_core\n"); return -1; }
    return 0;
}

static int start(core_t *c, uint32_t *buf)
{
    if (wait_idle(c)) return -1;
    nn_hal_barrier(c->hal);
    wr(c, NNC_REG_CTRL, NNC_CTRL_START);
    nn_hal_barrier(c->hal);
    *buf = c->fill;
    c->fill ^= 1;
    c->started++;
    return 0;
}

static void collect(core_t *c, uint32_t buf, int32_t *out)
{
    for (int o = 0; o < NET_OUTPUTS; o++) out[o] = (int32_t)rd(c, NNC_OUTPUT(buf, o));
}

/* All images through the core: image k+1 is written while k computes. */
static int fpga_pass(core_t *c, images *im, int count)
{
    uint32_t buf_prev = 0, buf_cur;
    load(c, im->packed);
    for (long k = 0; k < im->n; k++) {
        if (start(c, &buf_cur)) return -1; /* waits until k-1 is done */
        if (k > 0) {
            collect(c, buf_prev, im->fpga_out + (k - 1) * NET_OUTPUTS);
            if (count) atomic_store_explicit(&fpga_done, k, memory_order_relaxed);
        }
        if (k + 1 < im->n) load(c, im->packed + (k + 1) * (NET_INPUTS / 2));
        buf_prev = buf_cur;
    }
    if (wait_idle(c)) return -1;
    collect(c, buf_prev, im->fpga_out + (im->n - 1) * NET_OUTPUTS);
    if (count) atomic_store_explicit(&fpga_done, im->n, memory_order_relaxed);
    return 0;
}

/* FPGA results against the C results; accuracy from the FPGA's outputs. */
static long check(const images *im, long *correct)
{
    long bad = 0;
    *correct = 0;
    for (long k = 0; k < im->n; k++) {
        const int16_t *a = im->cpu_out + k * NET_OUTPUTS;
        const int32_t *b = im->fpga_out + k * NET_OUTPUTS;
        int am = 0, diff = 0;
        for (int o = 0; o < NET_OUTPUTS; o++) {
            diff |= a[o] != b[o];
            if (b[o] > b[am]) am = o;
        }
        bad += diff;
        *correct += am == im->label[k];
    }
    return bad;
}

/* ---- live race ---- */
typedef struct { images *im; core_t *core; int cpu; double t_end; int err; } racer;
static atomic_int go;

static void *arm_thread(void *p)
{
    racer *r = p;
    pin_to(r->cpu);
    while (!atomic_load(&go)) ;
    arm_pass(r->im, 1);
    r->t_end = now_us();
    return NULL;
}

static void *fpga_thread(void *p)
{
    racer *r = p;
    pin_to(r->cpu);
    while (!atomic_load(&go)) ;
    r->err = fpga_pass(r->core, r->im, 1);
    r->t_end = now_us();
    return NULL;
}

static void bar(const char *name, long done, long n, double us)
{
    const int width = 40;
    int fill = (int)((double)done * width / n);
    printf("  %-24s [", name);
    for (int i = 0; i < width; i++) fputs(i < fill ? "#" : " ", stdout);
    printf("] %6ld/%ld", done, n);
    if (done == n) printf("  %8.1f ms\033[K\n", us / 1e3);
    else printf("\033[K\n");
}

static int race(images *im, core_t *core, int arm_cpu, int fpga_cpu)
{
    char arm_label[40];
    snprintf(arm_label, sizeof arm_label, "ARM %s (C)", cpu_name(arm_cpu));
    racer a = { im, core, arm_cpu, 0, 0 }, f = { im, core, fpga_cpu, 0, 0 };
    pthread_t ta, tf;
    pthread_create(&ta, NULL, arm_thread, &a);
    pthread_create(&tf, NULL, fpga_thread, &f);
    printf("%ld images, both at the same time (ARM on CPU %d, FPGA driven from CPU %d):\n\n\n", im->n, arm_cpu, fpga_cpu);
    double t0 = now_us();
    atomic_store(&go, 1);
    for (;;) {
        long da = atomic_load(&arm_done), df = atomic_load(&fpga_done);
        double now = now_us();
        printf("\033[2A");
        bar(arm_label, da, im->n, (a.t_end ? a.t_end : now) - t0);
        bar("FPGA nn_core", df, im->n, (f.t_end ? f.t_end : now) - t0);
        fflush(stdout);
        if (da == im->n && df == im->n && a.t_end && f.t_end) break;
        if (f.err) break;
        struct timespec ts = { 0, 30 * 1000000L };
        nanosleep(&ts, NULL);
    }
    pthread_join(ta, NULL);
    pthread_join(tf, NULL);
    if (f.err) return 1;
    double ua = (a.t_end - t0) / im->n, uf = (f.t_end - t0) / im->n;
    long correct, bad = check(im, &correct);
    printf("\nARM  %.1f us/image, FPGA %.1f us/image (over the bus): FPGA %.1fx %s\n",
           ua, uf, ua > uf ? ua / uf : uf / ua, ua > uf ? "faster" : "slower");
    printf("bit-exact: %ld/%ld images (%ld mismatches), accuracy %.2f %%\n",
           im->n - bad, im->n, bad, 100.0 * correct / im->n);
    return bad ? 1 : 0;
}

/* ---- main ---- */
static int parse_cpus(const char *s, int *cpus)
{
    int n = 0;
    while (*s && n < MAX_CPUS) {
        char *end;
        long v = strtol(s, &end, 10);
        if (end == s || v < 0 || v >= MAX_CPUS) return -1;
        cpus[n++] = (int)v;
        s = *end == ',' ? end + 1 : end;
        if (*end && *end != ',') return -1;
    }
    return n;
}

static void usage(void)
{
    fprintf(stderr,
        "usage: nnrace [-b base] <mnist.csv> [-n N] [-r passes] [--cpus 0,2] [--fpga-cpu C]\n"
        "       nnrace [-b base] <mnist.csv> --live [-n N] [--arm-cpu C] [--fpga-cpu C]\n"
        "The network: %s, hash 0x%08x (fixfold's C target). Backend: %s\n",
        "net.c", NET_HASH, nn_hal_backend());
}

int main(int argc, char **argv)
{
    uint64_t base = NNC_DEFAULT_BASE;
    const char *csv = NULL;
    long limit = 10000, passes = 5;
    int live = 0, cpus[MAX_CPUS], ncpus = 0, arm_cpu = -1, fpga_cpu = -1;
    for (int a = 1; a < argc; a++) {
        if (!strcmp(argv[a], "-b") && a + 1 < argc) base = strtoull(argv[++a], NULL, 0);
        else if (!strcmp(argv[a], "-n") && a + 1 < argc) limit = strtol(argv[++a], NULL, 10);
        else if (!strcmp(argv[a], "-r") && a + 1 < argc) passes = strtol(argv[++a], NULL, 10);
        else if (!strcmp(argv[a], "--cpus") && a + 1 < argc) { if ((ncpus = parse_cpus(argv[++a], cpus)) <= 0) { usage(); return 2; } }
        else if (!strcmp(argv[a], "--arm-cpu") && a + 1 < argc) arm_cpu = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--fpga-cpu") && a + 1 < argc) fpga_cpu = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--live")) live = 1;
        else if (argv[a][0] != '-' && !csv) csv = argv[a];
        else { usage(); return 2; }
    }
    if (!csv || limit < 1 || passes < 1) { usage(); return 2; }

    int online = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (online > MAX_CPUS) online = MAX_CPUS;
    if (ncpus == 0) for (; ncpus < online; ncpus++) cpus[ncpus] = ncpus;
    /* Defaults: the FPGA driven from the first core, the ARM race on the last (on the
     * DE25-Nano CPUs 0-1 are A55, 2-3 are A76) */
    if (fpga_cpu < 0) fpga_cpu = 0;
    if (arm_cpu < 0) arm_cpu = online - 1;

    images im;
    if (load_images(&im, csv, limit)) return 2;
    core_t core;
    if (core_open(&core, base)) return 1;

    if (live) return race(&im, &core, arm_cpu, fpga_cpu);

    printf("network  : 0x%08x, %d -> %d, fixfold C target (net.c) and nn_core\n", NET_HASH, NET_INPUTS, NET_OUTPUTS);
    printf("images   : %ld (parsed beforehand), best of %ld passes, one thread\n\n", im.n, passes);

    double best_arm = 1e30;
    for (int i = 0; i < ncpus; i++) {
        if (pin_to(cpus[i])) return 1;
        arm_pass(&im, 0); /* warm-up */
        double best = 1e30;
        for (long r = 0; r < passes; r++) {
            double t0 = now_us();
            arm_pass(&im, 0);
            double t = now_us() - t0;
            if (t < best) best = t;
        }
        double us = best / im.n;
        if (us < best_arm) best_arm = us;
        printf("ARM  CPU %-2d %-10s  : %8.2f us/inference\n", cpus[i], cpu_name(cpus[i]), us);
    }

    if (pin_to(fpga_cpu)) return 1;
    double best_bus = 1e30;
    for (long r = 0; r < passes; r++) {
        double t0 = now_us();
        if (fpga_pass(&core, &im, 0)) return 1;
        double t = now_us() - t0;
        if (t < best_bus) best_bus = t;
    }
    double us_bus = best_bus / im.n;
    uint32_t cycles = rd(&core, NNC_REG_CYCLES);
    double us_core = cycles / CLOCK_MHZ;
    printf("FPGA nn_core, compute   : %8.2f us/inference  (%u cycles at %.0f MHz, CYCLES register)\n",
           us_core, cycles, CLOCK_MHZ);
    printf("FPGA nn_core, from HPS  : %8.2f us/inference  (driven from CPU %d over the lightweight bridge,\n"
           "                                               next image written while one computes)\n",
           us_bus, fpga_cpu);

    long correct, bad = check(&im, &correct);
    printf("\nfastest ARM core against the FPGA: %.1fx (compute), %.1fx (from the HPS)\n",
           us_core > 0 ? best_arm / us_core : 0.0, best_arm / us_bus);
    printf("bit-exact FPGA vs. C: %ld/%ld images (%ld mismatches), accuracy %.2f %%\n",
           im.n - bad, im.n, bad, 100.0 * correct / im.n);
    return bad ? 1 : 0;
}
