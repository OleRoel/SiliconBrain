/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception */
/*
 * search.c - the whole-image digit search in C (search.h), a port of
 * pytorch/search/scripts/hw_model.py; see there for the rules. Integer arithmetic throughout,
 * bit-exact with hw_model and cam_search.
 */
#include "search.h"

#include <limits.h>
#include <string.h>
#include <time.h>

#include "net.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#define GRID 28
#define PAD 7             /* blocks a window may reach over the edge (outside: paper) */
#define BG 10             /* the background class */
#define MIN_CONTRAST 256  /* hi - lo of a window below it: skipped */
#define MIN_RANGE 16
#define CENTER_H 8        /* skipped as well if 8 (hi - min of the middle 16 x 16) < CENTER_F (hi - lo) */
#define CENTER_F 4

#if NET_INPUTS != GRID * GRID || NET_OUTPUTS != 11
#error "search.c needs the search network: 28 x 28 inputs, 11 outputs (10 = background)"
#endif

static const int LV_B[SEARCH_LEVELS] = {24, 16, 8, 4, 2};
static const int LV_STRIDE[SEARCH_LEVELS] = {2, 2, 4, 4, 5};

typedef struct {
    int nx, ny;       /* blocks */
    int npx, npy;     /* window positions */
    int px[80], py[60]; /* window origins in blocks (may be negative: over the edge) */
} level_t;

static level_t lv[SEARCH_LEVELS];
static int32_t blk0[20 * 26], blk1[30 * 40], blk2[60 * 80], blk3[120 * 160], blk4[240 * 320];
static int32_t *const blk[SEARCH_LEVELS] = {blk0, blk1, blk2, blk3, blk4};
static int16_t norm[256];
static int ready;

typedef struct {
    uint8_t li;
    int16_t bx, by;
} window_t;
static window_t win[SEARCH_MAX_WINDOWS];
static int n_win;

/* per window: low (skipped), argmax, margin */
static uint8_t w_low[SEARCH_MAX_WINDOWS], w_pred[SEARCH_MAX_WINDOWS];
static int32_t w_score[SEARCH_MAX_WINDOWS];

/* search_lib.positions: window origins spread evenly, PAD blocks over each edge */
static int positions(int n_px, int B, int st, int *out)
{
    int span = n_px / B - GRID + 2 * PAD;
    int n = span / st + 1;
    int off = (span - (n - 1) * st) / 2 - PAD;
    for (int i = 0; i < n; i++) out[i] = off + st * i;
    return n;
}

static void init(void)
{
    for (int v = 0; v < 256; v++)
        norm[v] = (int16_t)((256LL * (10000LL * v + 25245) + 1262250) / 2524500);
    n_win = 0;
    for (int li = 0; li < SEARCH_LEVELS; li++) {
        level_t *L = &lv[li];
        int B = LV_B[li], k = B / 2;
        L->nx = SEARCH_QW / k;
        L->ny = SEARCH_QH / k;
        L->npx = positions(640, B, LV_STRIDE[li], L->px);
        L->npy = positions(480, B, LV_STRIDE[li], L->py);
        for (int iy = 0; iy < L->npy; iy++)
            for (int ix = 0; ix < L->npx; ix++)
                win[n_win++] = (window_t){(uint8_t)li, (int16_t)L->px[ix], (int16_t)L->py[iy]};
    }
    ready = 1;
}

/* hw_model.level: block means, 10 bit; B = 24 as (sum * 455) >> 16 (~ / 144) */
static void levels(const uint16_t *q)
{
    for (int li = 0; li < SEARCH_LEVELS; li++) {
        const level_t *L = &lv[li];
        int k = LV_B[li] / 2, sh = 0;
        while ((1 << sh) < k) sh++;
        int32_t *b = blk[li];
        for (int by = 0; by < L->ny; by++)
            for (int bx = 0; bx < L->nx; bx++) {
                int32_t s = 0;
                for (int y = by * k; y < by * k + k; y++)
                    for (int x = bx * k; x < bx * k + k; x++) s += q[y * SEARCH_QW + x];
                b[by * L->nx + bx] = LV_B[li] == 24 ? (int32_t)(((int64_t)s * 455) >> 16) : s >> (2 * sh);
            }
    }
}

/* hw_model.preprocess of one window -> 1 if skipped, else the network's inputs in x */
static int prepare(const window_t *w, int threshold, net_value *x)
{
    const level_t *L = &lv[w->li];
    const int32_t *b = blk[w->li];
    int32_t lo = INT32_MAX, hi = -1, mc = INT32_MAX;
    for (int i = 0; i < GRID; i++) {
        int y = w->by + i;
        if (y < 0 || y >= L->ny) continue;
        for (int j = 0; j < GRID; j++) {
            int xx = w->bx + j;
            if (xx < 0 || xx >= L->nx) continue;
            int32_t v = b[y * L->nx + xx];
            if (v < lo) lo = v;
            if (v > hi) hi = v;
            if (i >= GRID / 2 - CENTER_H && i < GRID / 2 + CENTER_H && j >= GRID / 2 - CENTER_H &&
                j < GRID / 2 + CENTER_H && v < mc)
                mc = v;
        }
    }
    if (lo == INT32_MAX || hi - lo < MIN_CONTRAST) return 1;     /* nothing inside, or flat */
    if (mc == INT32_MAX || 8 * (hi - mc) < CENTER_F * (hi - lo)) return 1; /* no ink in the middle */
    int32_t r = hi - lo > MIN_RANGE ? hi - lo : MIN_RANGE;
    int32_t m = (255 << 16) / r;
    for (int i = 0; i < GRID; i++) {
        int y = w->by + i;
        for (int j = 0; j < GRID; j++) {
            int xx = w->bx + j;
            int32_t d = 0;
            if (y >= 0 && y < L->ny && xx >= 0 && xx < L->nx) {
                d = hi - b[y * L->nx + xx];
                if (d > r) d = r;
            }
            int32_t v = (d * m) >> 16;
            if (v < threshold) v = 0;
            x[i * GRID + j] = (net_value)norm[v];
        }
    }
    return 0;
}

/* argmax (the first of equal maxima) and its margin over the second best (0 if equal) */
static void decide(const int16_t *y, uint8_t *pred, int32_t *score)
{
    int best = 0;
    for (int o = 1; o < NET_OUTPUTS; o++)
        if (y[o] > y[best]) best = o;
    int32_t sec = INT32_MIN;
    for (int o = 0; o < NET_OUTPUTS; o++)
        if (o != best && y[o] > sec) sec = y[o];
    *pred = (uint8_t)best;
    *score = y[best] - sec;
}

static double ms_since(const struct timespec *a)
{
    struct timespec b;
    clock_gettime(CLOCK_MONOTONIC, &b);
    return 1e3 * (double)(b.tv_sec - a->tv_sec) + 1e-6 * (double)(b.tv_nsec - a->tv_nsec);
}

static int iabs(int v) { return v < 0 ? -v : v; }

/* hw_model.merge_online (PREFER_LARGE, LARGE_MODE half): fixed slots; a new candidate goes into
 * the first slot that is free or held by a conflicting entry; full list: the weakest (the first
 * of equals) drops out if the new one is stronger */
static void merge(search_det *slot, uint8_t *used, const search_det *c)
{
    int conf[SEARCH_MAX_DETS], nc = 0;
    for (int j = 0; j < SEARCH_MAX_DETS; j++) {
        if (!used[j]) continue;
        const search_det *e = &slot[j];
        int s = c->size > e->size ? c->size : e->size;
        if (2 * iabs(c->cx - e->cx) < s && 2 * iabs(c->cy - e->cy) < s) conf[nc++] = j;
    }
    for (int k = 0; k < nc; k++) {
        const search_det *e = &slot[conf[k]];
        if (e->margin >= c->margin) return;
        if (e->size > c->size && 2 * e->margin >= c->margin) return; /* part of a larger digit */
    }
    int free_j = -1;
    for (int j = 0; j < SEARCH_MAX_DETS && free_j < 0; j++) {
        int in_conf = 0;
        for (int k = 0; k < nc; k++) in_conf |= conf[k] == j;
        if (!used[j] || in_conf) free_j = j;
    }
    for (int k = 0; k < nc; k++) used[conf[k]] = 0;
    if (free_j >= 0) {
        slot[free_j] = *c;
        used[free_j] = 1;
        return;
    }
    int w = 0;
    for (int j = 1; j < SEARCH_MAX_DETS; j++)
        if (slot[j].margin < slot[w].margin) w = j;
    if (slot[w].margin < c->margin) slot[w] = *c;
}

void search_defaults(search_params *p)
{
    p->margin = 384;
    p->threshold = 96;
    p->threads = 0;
}

int search_parallel(void)
{
#if defined(_OPENMP) && defined(SEARCH_NET_THREAD_SAFE)
    return 1;
#else
    return 0;
#endif
}

uint32_t search_net_hash(void) { return NET_HASH; }

const int32_t *search_level(int li, int *nx, int *ny)
{
    if (!ready) init();
    *nx = lv[li].nx;
    *ny = lv[li].ny;
    return blk[li];
}

int search_run(const uint16_t *quads, const search_params *p, search_det *dets, search_stats *stats,
               int32_t *trace)
{
    if (!ready) init();
    struct timespec t0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    levels(quads);
    double t_lv = ms_since(&t0);

    int nt = 1;
#if defined(_OPENMP) && defined(SEARCH_NET_THREAD_SAFE)
    nt = p->threads > 0 ? p->threads : omp_get_max_threads();
#endif
    const int thr = p->threshold;
#if defined(_OPENMP) && defined(SEARCH_NET_THREAD_SAFE)
#pragma omp parallel for schedule(dynamic, 8) num_threads(nt)
#endif
    for (int i = 0; i < n_win; i++) {
        net_value x[NET_INPUTS];
        int16_t y[NET_OUTPUTS];
        w_low[i] = (uint8_t)prepare(&win[i], thr, x);
        if (!w_low[i]) {
            net_forward(x, y);
            decide(y, &w_pred[i], &w_score[i]);
        }
    }
    double t_win = ms_since(&t0) - t_lv;

    search_det slot[SEARCH_MAX_DETS];
    uint8_t used[SEARCH_MAX_DETS] = {0};
    int run = 0;
    for (int i = 0; i < n_win; i++) {
        if (w_low[i]) continue;
        if (trace) {
            trace[2 * run] = w_pred[i];
            trace[2 * run + 1] = w_score[i];
        }
        run++;
        if (w_pred[i] == BG || w_score[i] < p->margin) continue;
        int li = win[i].li, B = LV_B[li];
        search_det c = {w_pred[i], li, win[i].bx * B + GRID / 2 * B, win[i].by * B + GRID / 2 * B, 20 * B,
                        w_score[i]};
        merge(slot, used, &c);
    }
    int n = 0;
    for (int j = 0; j < SEARCH_MAX_DETS; j++)
        if (used[j]) dets[n++] = slot[j];
    if (stats) {
        stats->windows = n_win;
        stats->run = run;
        stats->threads = nt;
        stats->ms_levels = t_lv;
        stats->ms_windows = t_win;
        stats->ms_merge = ms_since(&t0) - t_lv - t_win;
    }
    return n;
}
