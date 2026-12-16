/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception */
/*
 * search.h - the whole-image digit search in C, bit-exact with cam_search (hw/cam/rtl) and its
 * model pytorch/search/scripts/hw_model.py.
 *
 * Input: the 320 x 240 quads of the camera preview (10 bit, q = (R + G + G + B) / 16 as
 * 'nncore cam grab' gives them, or from a webcam: see sw/webcam). Five levels of block means
 * (B = 24, 16, 8, 4, 2 camera pixels), 28 x 28 windows over each, every window with contrast
 * stretched into the network of fixfold's C target (net.c, net.h: the same ONNX as the FPGA
 * core), the candidates merged online into at most SEARCH_MAX_DETS detections.
 *
 * The windows run in parallel with OpenMP when built with -fopenmp and a net.c whose buffers are
 * thread-local (fixfold >= 0.2.1: FIXFOLD_STATE, built with -DFIXFOLD_STATE='static _Thread_local').
 * One search at a time per process (the level buffers are static).
 */
#ifndef SEARCH_H
#define SEARCH_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SEARCH_QW 320
#define SEARCH_QH 240
#define SEARCH_LEVELS 5
#define SEARCH_MAX_DETS 48
#define SEARCH_MAX_WINDOWS 4300

typedef struct {
    int digit;  /* 0..9 */
    int level;  /* 0..4: B = 24, 16, 8, 4, 2 */
    int cx, cy; /* centre in camera pixels (640 x 480) */
    int size;   /* box side, 20 B */
    int margin; /* best score - second best (Q8.8) */
} search_det;

typedef struct {
    int margin;    /* smallest margin of a detection (Q8.8), the board's SEARCH_MARGIN: 384 */
    int threshold; /* stretched values below it count as paper (0..255): 96 */
    int threads;   /* 0: OpenMP's default, 1: one thread */
} search_params;

typedef struct {
    int windows;     /* all windows of the five levels */
    int run;         /* windows through the network (the others: too little contrast or ink) */
    int threads;     /* threads used */
    double ms_levels, ms_windows, ms_merge;
} search_stats;

void search_defaults(search_params *p);

/* quads [SEARCH_QH][SEARCH_QW] -> number of detections in dets[SEARCH_MAX_DETS] (slot order, as
 * the hardware lists them). stats and trace may be NULL; trace[2 * i] = argmax, trace[2 * i + 1] =
 * margin of the i-th window through the network, in search order (stats->run of them). */
int search_run(const uint16_t *quads, const search_params *p, search_det *dets, search_stats *stats,
               int32_t *trace);

/* The block means of level li (0..4) of the last search_run: [*ny][*nx]. */
const int32_t *search_level(int li, int *nx, int *ny);

/* Network hash of the net.c built in (fixfold's, as in golden.txt) and whether the windows can run
 * on several threads. */
uint32_t search_net_hash(void);
int search_parallel(void);

#ifdef __cplusplus
}
#endif

#endif /* SEARCH_H */
