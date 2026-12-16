/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception */
/*
 * search_cli - the digit search in C (search.c) on one frame of quads.
 *
 *   search_cli [--margin N] [--threshold N] [--threads N] [--repeat N]
 *              [--trace FILE] [--levels FILE] INPUT
 *
 * INPUT: a grab (P5 PGM, 320 x 240, 16 bit, as 'nncore cam grab' and webcam_search.py write it)
 * or quads.txt (76800 values, hw_model.py's testbench files). Prints the detections as
 * hw_model.py's dets.txt (digit level cx cy margin, in slot order) on stdout and the times on
 * stderr (the fastest of --repeat runs). --trace and --levels write trace.txt and levels.txt as
 * hw_model.py does, to compare.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "search.h"

static uint16_t q[SEARCH_QH * SEARCH_QW];

static int read_input(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        return -1;
    }
    char magic[3] = {0};
    if (fread(magic, 1, 2, f) == 2 && !strcmp(magic, "P5")) {
        int w, h, maxv;
        if (fscanf(f, "%d %d %d", &w, &h, &maxv) != 3 || w != SEARCH_QW || h != SEARCH_QH || maxv < 256) {
            fprintf(stderr, "%s: not a 320 x 240 16-bit PGM\n", path);
            fclose(f);
            return -1;
        }
        fgetc(f);
        for (int i = 0; i < SEARCH_QW * SEARCH_QH; i++) {
            int hi = fgetc(f), lo = fgetc(f);
            if (lo == EOF) {
                fprintf(stderr, "%s: too short\n", path);
                fclose(f);
                return -1;
            }
            q[i] = (uint16_t)(hi << 8 | lo);
        }
    } else {
        rewind(f);
        for (int i = 0; i < SEARCH_QW * SEARCH_QH; i++) {
            int v;
            if (fscanf(f, "%d", &v) != 1) {
                fprintf(stderr, "%s: not 76800 quads\n", path);
                fclose(f);
                return -1;
            }
            q[i] = (uint16_t)v;
        }
    }
    fclose(f);
    return 0;
}

int main(int argc, char **argv)
{
    search_params p;
    search_defaults(&p);
    int repeat = 1;
    const char *trace_path = NULL, *levels_path = NULL, *in = NULL;
    for (int i = 1; i < argc; i++) {
        if (i + 1 < argc && !strcmp(argv[i], "--margin")) p.margin = atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--threshold")) p.threshold = atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--threads")) p.threads = atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--repeat")) repeat = atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--trace")) trace_path = argv[++i];
        else if (i + 1 < argc && !strcmp(argv[i], "--levels")) levels_path = argv[++i];
        else if (argv[i][0] != '-' && !in) in = argv[i];
        else {
            fprintf(stderr, "usage: search_cli [--margin N] [--threshold N] [--threads N] [--repeat N]\n"
                            "                  [--trace FILE] [--levels FILE] QUADS.pgm|quads.txt\n");
            return 2;
        }
    }
    if (!in || read_input(in)) return 2;
    if (repeat < 1) repeat = 1;

    static search_det dets[SEARCH_MAX_DETS];
    static int32_t trace[2 * SEARCH_MAX_WINDOWS];
    search_stats st, best = {0};
    int n = 0;
    double best_ms = 1e30;
    for (int r = 0; r < repeat; r++) {
        n = search_run(q, &p, dets, &st, trace_path ? trace : NULL);
        double ms = st.ms_levels + st.ms_windows + st.ms_merge;
        if (ms < best_ms) best_ms = ms, best = st;
    }
    for (int i = 0; i < n; i++)
        printf("%d %d %d %d %d\n", dets[i].digit, dets[i].level, dets[i].cx, dets[i].cy, dets[i].margin);
    fprintf(stderr, "net 0x%08x, %d threads%s: %d of %d windows through the network, %d detections; "
                    "%.2f ms (levels %.2f, windows %.2f, merge %.3f)%s\n",
            (unsigned)search_net_hash(), best.threads, search_parallel() ? "" : " (built without OpenMP)",
            best.run, best.windows, n, best_ms, best.ms_levels, best.ms_windows, best.ms_merge,
            repeat > 1 ? ", the fastest run" : "");

    if (trace_path) {
        FILE *f = fopen(trace_path, "w");
        if (!f) return perror(trace_path), 1;
        for (int i = 0; i < best.run; i++) fprintf(f, "%d %d\n", trace[2 * i], trace[2 * i + 1]);
        fclose(f);
    }
    if (levels_path) {
        FILE *f = fopen(levels_path, "w");
        if (!f) return perror(levels_path), 1;
        for (int li = 0; li < SEARCH_LEVELS; li++) {
            int nx, ny;
            const int32_t *b = search_level(li, &nx, &ny);
            for (int k = 0; k < nx * ny; k++) fprintf(f, "%d %d %d\n", li, k, b[k]);
        }
        fclose(f);
    }
    return 0;
}
