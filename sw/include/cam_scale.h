/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception */
/*
 * cam_scale.h - MNIST-style size normalisation of the camera's 28x28 image
 * in the integer arithmetic the fabric uses.
 *
 * MNIST digits are scaled so that the longer side of their bounding box is
 * 20 pixels (aspect ratio kept, anti-aliased), then centred by their centre
 * of mass in 28x28. cam_scale() does the first step on the camera image v
 * (0 = paper .. 255 = ink, after the background threshold, so the box is not
 * blown up by noise); cam_centre() is the centring of cam_nn_feeder.vhd.
 *
 * Scaling, exact in integers: the bounding box of the nonzero pixels has
 * width w, height h (pixels x0 .. x0+w-1, y0 .. y0+h-1), L = max(w, h). In
 * units of 1/20 source pixel, output pixel k (0..27) covers along x
 *     [Sx_k, Sx_k + L),  Sx_k = 20 x0 + 10 w + (k - 14) L
 * (the box becomes 20 w / L output pixels wide, centred on 14), likewise y.
 * With ox_j, oy_i = overlap of that interval with source pixel j, i
 * ([20 j, 20 j + 20)), each 0..L, the output is the area average
 *     u = floor((sum_i sum_j oy_i ox_j v(i, j) + L^2 / 2) / L^2)
 * Since L <= 28 < 40, an interval touches at most 3 source pixels per axis.
 * A box that is already 20 x 20 at (4, 4) comes out unchanged.
 */
#ifndef CAM_SCALE_H
#define CAM_SCALE_H

#include <stdint.h>
#include <string.h>

#define CAM_SCALE_N   28
#define CAM_SCALE_BOX 20

/* Overlap of [s, s + len) with source pixel j, in 1/20 pixel units. */
static inline uint32_t cam_scale_overlap(int s, int len, int j)
{
    int a = s > 20 * j ? s : 20 * j;
    int b = s + len < 20 * j + 20 ? s + len : 20 * j + 20;
    return b > a ? (uint32_t)(b - a) : 0u;
}

/* v -> u (both 28x28 row-major). Returns L (0: empty image, u all 0); box_w/box_h may be NULL. */
static inline int cam_scale(const uint8_t *v, uint8_t *u, int *box_w, int *box_h)
{
    const int N = CAM_SCALE_N;
    int x0 = N, x1 = -1, y0 = N, y1 = -1;
    for (int i = 0; i < N * N; i++)
        if (v[i]) {
            int x = i % N, y = i / N;
            if (x < x0) x0 = x;
            if (x > x1) x1 = x;
            if (y < y0) y0 = y;
            if (y > y1) y1 = y;
        }
    memset(u, 0, (size_t)N * N);
    if (x1 < 0) {
        if (box_w) *box_w = 0;
        if (box_h) *box_h = 0;
        return 0;
    }
    int w = x1 - x0 + 1, h = y1 - y0 + 1, L = w > h ? w : h;
    uint32_t L2 = (uint32_t)(L * L);
    for (int ky = 0; ky < N; ky++) {
        int sy = 20 * y0 + 10 * h + (ky - 14) * L;
        int iy0 = sy < 0 ? -1 : sy / 20;                 /* first source row touched */
        for (int kx = 0; kx < N; kx++) {
            int sx = 20 * x0 + 10 * w + (kx - 14) * L;
            int jx0 = sx < 0 ? -1 : sx / 20;
            uint32_t acc = 0;
            for (int i = iy0; i <= iy0 + 2; i++) {
                if (i < 0 || i >= N) continue;
                uint32_t oy = cam_scale_overlap(sy, L, i);
                if (!oy) continue;
                for (int j = jx0; j <= jx0 + 2; j++) {
                    if (j < 0 || j >= N) continue;
                    acc += oy * cam_scale_overlap(sx, L, j) * v[i * N + j];
                }
            }
            u[ky * N + kx] = (uint8_t)((acc + L2 / 2) / L2);
        }
    }
    if (box_w) *box_w = w;
    if (box_h) *box_h = h;
    return L;
}

/* Centre of mass to (14, 14) +- 0.5, rounded half up, 0 fill: as cam_nn_feeder.vhd (CENTER). */
/* Several digits side by side (cam_nn_feeder 2e, CTRL.MULTI): runs of columns with ink,
 * separated by empty columns, are segments; seg[k] = {x0, x1, y0, y1} (the segment's columns
 * and the first / last ink row in them), left to right, at most max; a segment whose longer
 * side is below min_side is dropped. Returns the number of segments. */
static inline int cam_segments(const uint8_t *v, int min_side, int seg[][4], int max)
{
    int n = 0, run = 0, x0 = 0, y0 = 0, y1 = 0;
    for (int x = 0; x <= CAM_SCALE_N; x++) {
        int c0 = -1, c1 = -1;
        for (int y = 0; x < CAM_SCALE_N && y < CAM_SCALE_N; y++)
            if (v[y * CAM_SCALE_N + x]) { if (c0 < 0) c0 = y; c1 = y; }
        if (c0 >= 0) {
            if (!run) { run = 1; x0 = x; y0 = c0; y1 = c1; }
            else { if (c0 < y0) y0 = c0; if (c1 > y1) y1 = c1; }
        } else if (run) {
            run = 0;
            int w = x - x0, h = y1 - y0 + 1, l = w > h ? w : h;
            if (l >= min_side && n < max) {
                seg[n][0] = x0; seg[n][1] = x - 1; seg[n][2] = y0; seg[n][3] = y1;
                n++;
            }
        }
    }
    return n;
}

static inline void cam_centre(const uint8_t *v, uint8_t *u, int *pdx, int *pdy)
{
    const int N = CAM_SCALE_N;
    uint32_t s = 0, sx = 0, sy = 0;
    for (int i = 0; i < N * N; i++) {
        s  += v[i];
        sx += (uint32_t)(i % N) * v[i];
        sy += (uint32_t)(i / N) * v[i];
    }
    int dx = 0, dy = 0;
    if (s) {
        dx = N / 2 - (int)((sx + s / 2) / s);
        dy = N / 2 - (int)((sy + s / 2) / s);
    }
    for (int i = 0; i < N * N; i++) {
        int x = i % N - dx, y = i / N - dy;
        u[i] = (x >= 0 && x < N && y >= 0 && y < N) ? v[y * N + x] : 0;
    }
    if (pdx) *pdx = dx;
    if (pdy) *pdy = dy;
}

/* Training normalisation of one camera pixel to Q8.8, exact (as cam_nn_feeder.vhd). */
static inline int32_t cam_norm_q88(uint8_t v)
{
    return (int32_t)((256ull * (10000u * v + 25245u) + 1262250u) / 2524500u);
}

#endif /* CAM_SCALE_H */
