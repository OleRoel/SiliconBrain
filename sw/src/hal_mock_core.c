/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception */
/*
 * hal_mock_core.c - software model of the Clash-generated nn_core for
 * testing nncore on a PC. Loads the quantized network written by nn-train
 * (network.qnet, path from $NNCORE_QNET, default ../nn/generated/network.qnet)
 * and implements the register map and arithmetic of nn/clash/NN/Engine.hs,
 * including the double-buffered inputs/outputs. An inference completes
 * instantly, so BUSY is never seen.
 *
 * Opened at CAM_DEFAULT_BASE, it models the camera block cam_0 instead
 * (hw/cam/rtl/cam_nn.vhd): a frame every ~29 ms of wall-clock time (exposure
 * 480 rows); with FEED on, each frame goes through the same integer math as
 * the hardware (16x16 block sums, stretch, normalisation) into the nn_core
 * model opened before. The scene is the next row of the MNIST CSV in
 * $NNCORE_CAM_CSV, or a fixed pattern. The HDMI side reports a set-up
 * ADV7513 with a monitor attached, 60 video frames per second, and keeps an
 * ADV7513 register file for the HDMI_I2C register.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "cam_regs.h"
#include "cam_scale.h"
#include "nn_core_regs.h"
#include "nn_hal.h"
#include "qnet.h"

typedef struct {
    uint32_t ctrl, black, white, min_range, threshold, min_digit, seq, result, nn_count, frames, good;
    uint16_t gain[784];       /* flat-field gains, Q3.13 */
    uint32_t flat_idx, cal_pend, min_margin, digits;
    uint32_t nn_cycles;       /* CYCLES of the last camera inference */
    uint32_t s_margin, det_idx; /* search registers (the mock runs no search: SEARCH_SEQ stays 0) */
    uint32_t grab, held, fb_addr; /* GRAB: preview buffer frozen on the next frame */
    uint16_t *fb;             /* preview buffer, CAM_FB_W x CAM_FB_H quads (allocated by the first grab) */
    int vignette;             /* $NNCORE_CAM_VIGNETTE: darken the corners like a lens */
    double bright;            /* $NNCORE_CAM_BRIGHT: scene brightness factor; levels follow the exposure */
    uint32_t sum_min, sum_max, i2c, status, tx_i2c, tx_setups;
    uint16_t sensor[256];
    uint8_t tx[256];          /* ADV7513 registers */
    uint8_t img[784];
    uint32_t res[8];          /* image words 196..203: scores, result, box, digits */
    double next_frame;        /* seconds, CLOCK_MONOTONIC */
    double t_open;
    FILE *csv;
    char *line;
    size_t cap;
} cam_model;

struct nn_hal {
    cam_model *cam; /* non-NULL: this window is the camera block */
    qnet net; /* network.qnet (qnet.h): dense layers, or a CNN from fixfold */
    int32_t input[2][NNC_MAX_INPUTS], output[2][NNC_MAX_OUTPUTS];
    uint32_t done, cycles, argmax[2], count, fill, buf;
};

static void compute(struct nn_hal *h)
{
    const qnet *q = &h->net;
    h->buf = h->fill;
    h->fill ^= 1;
    int32_t *out = h->output[h->buf];
    qnet_forward(q, h->input[h->buf], out);
    /* CYCLES: the engine's schedule for a dense chain (per group of 'lanes' neurons: in + 2
     * wait + 2 tail cycles; one write-back per neuron); 0 for a CNN (the stream core's CYCLES
     * comes from its golden file, measured in simulation by fixfold) */
    h->cycles = 0;
    if (qnet_dense_only(q))
        for (int l = 0; l < q->n; l++) {
            const qnet_op *L = &q->op[l];
            uint32_t groups = ((uint32_t)L->n_out + q->lanes - 1) / q->lanes;
            h->cycles += groups * (uint32_t)(L->n_in + 4) + (uint32_t)L->n_out;
        }
    int n_out = qnet_outputs(q);
    uint32_t am = 0;
    for (int o = 1; o < n_out; o++)
        if (out[o] > out[am]) am = (uint32_t)o;
    h->argmax[h->buf] = am;
    h->done = 1;
    h->count++;
}

/* ---- camera model ---------------------------------------------------------- */
static struct nn_hal *mock_core; /* nn_core window the camera feeds */

static double mono_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

/* cam_0's clock; tests set another one */
static double mock_clk_hz(void)
{
    const char *s = getenv("NNCORE_CLK_HZ");
    return s ? atof(s) : 100e6;
}

/* MT9P001 frame time (cam_regs.h): 15 ms with the cam_nn defaults */
static double cam_frame_s(const cam_model *m)
{
    unsigned long sw = (unsigned long)m->sensor[MT9P001_SHUTTER_UPPER] << 16 | m->sensor[MT9P001_SHUTTER_LOWER];
    return mt9p001_frame_rows(m->sensor[MT9P001_VBLANK], sw)
         * mt9p001_row_pclk(m->sensor[MT9P001_HBLANK], m->sensor[MT9P001_ROW_MODE], m->sensor[MT9P001_COL_MODE])
         / mt9p001_pixclk_hz(mt9p001_xclkin_hz(mock_clk_hz()), m->sensor[MT9P001_PLL_CTRL], m->sensor[MT9P001_PLL_CFG1], m->sensor[MT9P001_PLL_CFG2]);
}

/* Sensor registers after d5m_i2c_config with the cam_nn generics (sensor defaults otherwise 0). */
static void cam_sensor_init(cam_model *m)
{
    memset(m->sensor, 0, sizeof m->sensor);
    m->sensor[0x00] = 0x1801;
    m->sensor[0x03] = 0x077F;
    m->sensor[0x04] = 0x09FF;
    m->sensor[MT9P001_VBLANK] = 25;
    m->sensor[0x20] = 0xC040;
    m->sensor[MT9P001_ROW_MODE] = 0x0013;
    m->sensor[MT9P001_COL_MODE] = 0x0033;
    m->sensor[MT9P001_SHUTTER_LOWER] = 480;
    m->sensor[MT9P001_GAIN] = 0x0011;
    m->sensor[MT9P001_PLL_CTRL] = 0x0053;
    m->sensor[MT9P001_PLL_CFG1] = (uint16_t)((unsigned)(75e6 * 8 / mt9p001_xclkin_hz(mock_clk_hz())) << 8 | 1u);
    m->sensor[MT9P001_PLL_CFG2] = 0x0003;
}

/* Scene as 28x28 pixels, 0 = paper .. 255 = ink. */
static void cam_scene(cam_model *m, uint8_t *p)
{
    for (int pass = 0; m->csv && pass < 2; pass++) {
        while (getline(&m->line, &m->cap, m->csv) > 0) {
            char *s = m->line, *end;
            int n = 0;
            strtol(s, &end, 10); /* label */
            while (n < 784 && *end == ',') {
                long v = strtol(end + 1, &end, 10);
                p[n++] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
            }
            if (n == 784) return;
        }
        rewind(m->csv); /* wrap around */
    }
    for (int i = 0; i < 784; i++) { /* a "7": bar on top, diagonal stroke */
        int y = i / 28, x = i % 28;
        p[i] = ((y >= 6 && y <= 8 && x >= 8 && x <= 20) || (y > 8 && y <= 22 && abs(x - (20 - (y - 8) / 2)) <= 1)) ? 255 : 0;
    }
}

/* Scale (CTRL.SCALE), centre, classify one image v (after the threshold); the image copy,
 * scores and RESULT become this one's. Returns the argmax, *uns the unsure flag. */
static uint32_t cam_classify(cam_model *m, struct nn_hal *c, uint32_t *v, uint32_t nodig, uint32_t *uns)
{
    uint32_t q[784], sv = 0, sx = 0, sy = 0;
    uint32_t box = 0;
    if (m->ctrl & CAM_CTRL_SCALE) { /* as MNIST: longer side of the bounding box to 20 pixels */
        uint8_t v8[784], s8[784];
        int bw, bh;
        for (int i = 0; i < 784; i++) v8[i] = (uint8_t)v[i];
        if (cam_scale(v8, s8, &bw, &bh)) {
            int x0 = 28, y0 = 28;
            for (int i = 0; i < 784; i++)
                if (v8[i]) { if (i % 28 < x0) x0 = i % 28; if (i / 28 < y0) y0 = i / 28; }
            box = 0x80000000u | (uint32_t)y0 << 24 | (uint32_t)x0 << 16 | (uint32_t)bh << 8 | (uint32_t)bw;
            for (int i = 0; i < 784; i++) v[i] = s8[i];
        }
    }
    for (int i = 0; i < 784; i++) {
        sv += v[i];
        sx += (uint32_t)(i % 28) * v[i];
        sy += (uint32_t)(i / 28) * v[i];
    }
    int dx = 0, dy = 0; /* centring: centre of mass to (14, 14) +- 0.5, rounded half up (as MNIST) */
    if ((m->ctrl & CAM_CTRL_CENTER) && sv) {
        dx = 14 - (int)((sx + sv / 2) / sv);
        dy = 14 - (int)((sy + sv / 2) / sv);
    }
    for (int i = 0; i < 784; i++) {
        int x = i % 28 - dx, y = i / 28 - dy;
        uint32_t u = (x >= 0 && x < 28 && y >= 0 && y < 28) ? v[y * 28 + x] : 0;
        m->img[i] = (uint8_t)u;
        q[i] = (uint32_t)((256ull * (10000u * u + 25245u) + 1262250u) / 2524500u);
    }
    for (int k = 0; k < 392; k++)
        nn_hal_write32(c, NNC_INPUT_PACKED(k), q[2 * k] | q[2 * k + 1] << 16);
    uint32_t c0 = nn_hal_read32(c, NNC_REG_COUNT);
    nn_hal_write32(c, NNC_REG_CTRL, NNC_CTRL_START);
    m->nn_cycles = nn_hal_read32(c, NNC_REG_CYCLES);
    uint32_t buf = (nn_hal_read32(c, NNC_REG_STATUS) & NNC_STATUS_BUF) ? 1 : 0;
    /* unsure (feeder 3a): best score less than MIN_MARGIN ahead of the second (ties: margin 0) */
    int32_t m1 = 0, m2 = -32768;
    for (int o = 0; o < 10; o++) {
        int32_t v = (int16_t)nn_hal_read32(c, NNC_OUTPUT(buf, o));
        if (o == 0) m1 = v;
        else if (v > m1) { m2 = m1; m1 = v; }
        else if (v > m2) m2 = v;
    }
    uint32_t unsure = m1 - m2 < (int32_t)m->min_margin;
    m->result = nn_hal_read32(c, NNC_REG_ARGMAX(buf)) | buf << 16 | (nodig ? CAM_RESULT_NO_DIGIT : 0)
              | (unsure ? CAM_RESULT_UNSURE : 0);
    for (int k = 0; k < 5; k++)
        m->res[k] = (nn_hal_read32(c, NNC_OUTPUT(buf, 2 * k)) & 0xFFFFu)
                  | nn_hal_read32(c, NNC_OUTPUT(buf, 2 * k + 1)) << 16;
    m->res[6] = box;
    m->res[5] = 0x80000000u | (nodig ? CAM_RESULT2_NO_DIGIT : 0) | ((uint32_t)dy & 0x1Fu) << 25
              | ((uint32_t)dx & 0x1Fu) << 20 | (unsure ? CAM_RESULT2_UNSURE : 0) | (m->result & 0x1FFFFu);
    m->nn_count = nn_hal_read32(c, NNC_REG_COUNT);
    if (m->nn_count != c0 + 1) m->status |= CAM_ST_CONFLICT;
    *uns = unsure;
    return m->result & 0xFFFFu;
}

/* One frame, same integer math as cam_nn_feeder.vhd. */
static void cam_frame(cam_model *m)
{
    uint8_t p[784];
    uint32_t s[784], lo = 0xFFFFFFFFu, hi = 0;
    cam_scene(m, p);
    for (int i = 0; i < 784; i++) { /* every sample of the block: 4000 - 15 p */
        s[i] = CAM_BLOCK_SAMPLES * (4000u - 15u * p[i]);
        if (m->bright > 0) { /* $NNCORE_CAM_BRIGHT: light x exposure / 480 rows, clipped at 4095 */
            unsigned long sw = (unsigned long)m->sensor[MT9P001_SHUTTER_UPPER] << 16 | m->sensor[MT9P001_SHUTTER_LOWER];
            double v = (4000.0 - 15.0 * p[i]) * m->bright * (double)sw / 480.0;
            s[i] = CAM_BLOCK_SAMPLES * (uint32_t)(v > 4095 ? 4095 : v);
        }
        if (m->vignette) { /* light falls to 50 % at the corners (r^2 = 2 * 13.5^2) */
            int dx = 2 * (i % 28) - 27, dy = 2 * (i / 28) - 27;
            s[i] = (uint32_t)((uint64_t)s[i] * (1458u - (uint32_t)(dx * dx + dy * dy) / 2u) / 1458u);
        }
        if (s[i] < lo) lo = s[i];
        if (s[i] > hi) hi = s[i];
    }
    if (m->grab && !m->held) { /* preview buffer: quad (4 samples) / 16 in the window, paper-grey outside */
        if (!m->fb) m->fb = malloc(CAM_FB_W * CAM_FB_H * sizeof *m->fb);
        if (m->fb) {
            for (unsigned y = 0; y < CAM_FB_H; y++)
                for (unsigned x = 0; x < CAM_FB_W; x++) {
                    unsigned v = 1000, cx = 2 * x, cy = 2 * y;
                    if (cx >= 96 && cx < 96 + 448 && cy >= 16 && cy < 16 + 448)
                        v = s[((cy - 16) / 16) * 28 + (cx - 96) / 16] / CAM_BLOCK_SAMPLES / 4;
                    m->fb[y * CAM_FB_W + x] = (uint16_t)v;
                }
            m->held = 1;
        }
    }
    m->frames++;
    m->good++;
    m->sum_min = lo;
    m->sum_max = hi;
    if (m->cal_pend) { /* flat-field calibration on this frame (cam_nn_feeder 1a); not classified */
        for (int i = 0; i < 784; i++) {
            uint64_t g = s[i] ? ((uint64_t)hi << 13) / s[i] : 65535u;
            m->gain[i] = (uint16_t)(g > 65535u ? 65535u : g);
        }
        m->cal_pend = 0;
        return;
    }
    if (!(m->ctrl & CAM_CTRL_FEED) || !mock_core) return;
    if (m->ctrl & CAM_CTRL_FLAT) { /* corrected sums; lo/hi of the corrected frame */
        lo = 0xFFFFFFFFu;
        hi = 0;
        for (int i = 0; i < 784; i++) {
            uint64_t c = ((uint64_t)s[i] * m->gain[i]) >> 13;
            s[i] = (uint32_t)(c > 0xFFFFFu ? 0xFFFFFu : c);
            if (s[i] < lo) lo = s[i];
            if (s[i] > hi) hi = s[i];
        }
    }
    struct nn_hal *c = mock_core;
    if (qnet_inputs(&c->net) != 784 || c->net.frac != 8) { m->status |= CAM_ST_MISMATCH; return; }
    m->status &= ~CAM_ST_MISMATCH;
    uint32_t contrast = hi > lo ? hi - lo : 0; /* frame contrast, before MANUAL levels (as the feeder) */
    if (m->ctrl & CAM_CTRL_MANUAL) { hi = m->white; lo = m->black; }
    uint32_t r = hi > lo ? hi - lo : 0;
    if (r < m->min_range) r = m->min_range;
    if (r == 0) r = 1;
    uint32_t v[784];
    for (int i = 0; i < 784; i++) {
        uint32_t d = s[i] >= hi ? 0 : (hi - s[i] >= r ? r : hi - s[i]);
        v[i] = (uint32_t)(255ull * d / r);
        if (v[i] < m->threshold) v[i] = 0; /* background threshold */
    }
    /* no digit: no ink, or the box's longer side below MIN_DIGIT (cam_nn_feeder step 2d) */
    int bx0 = 28, bx1 = -1, by0 = 28, by1 = -1;
    for (int i = 0; i < 784; i++)
        if (v[i]) {
            if (i % 28 < bx0) bx0 = i % 28;
            if (i % 28 > bx1) bx1 = i % 28;
            if (i / 28 < by0) by0 = i / 28;
            by1 = i / 28;
        }
    int side = bx1 < 0 ? 0 : (bx1 - bx0 > by1 - by0 ? bx1 - bx0 : by1 - by0) + 1;
    uint32_t nodig = bx1 < 0 || side < (int)CAM_MIN_DIGIT_SIDE(m->min_digit)
                     || contrast < CAM_MIN_DIGIT_CONTRAST(m->min_digit) << 12;
    /* several digits (feeder 2e): each segment on its own, right to left (the leftmost ends in
     * RESULT and the image copy); none: as without MULTI */
    uint8_t v8[784];
    int seg[4][4], nseg = 0;
    for (int i = 0; i < 784; i++) v8[i] = (uint8_t)v[i];
    if ((m->ctrl & CAM_CTRL_MULTI) && (m->ctrl & CAM_CTRL_SCALE))
        nseg = cam_segments(v8, (int)CAM_MIN_DIGIT_SIDE(m->min_digit), seg, 4);
    m->digits = 0;
    if (nseg == 0) {
        uint32_t uns;
        cam_classify(m, c, v, nodig, &uns);
    } else {
        uint32_t w = CAM_DIGITS_MULTI | (uint32_t)nseg << 28;
        for (int k = nseg - 1; k >= 0; k--) {
            uint32_t vk[784], uns;
            for (int i = 0; i < 784; i++)
                vk[i] = (i % 28 >= seg[k][0] && i % 28 <= seg[k][1]) ? v[i] : 0;
            uint32_t d = cam_classify(m, c, vk, nodig, &uns);
            w |= (d & 0xFu) << (4 * k) | uns << (24 + k);
        }
        m->digits = w;
    }
    m->res[7] = m->digits;
    m->seq++;
}

static void cam_advance(cam_model *m)
{
    double now = mono_s(), period = cam_frame_s(m);
    if (now - m->next_frame > 3 * period) m->next_frame = now - period; /* no long catch-up */
    while (now >= m->next_frame) {
        cam_frame(m);
        m->next_frame += period;
    }
}

static struct nn_hal *cam_model_open(void)
{
    struct nn_hal *h = calloc(1, sizeof(*h));
    cam_model *m = calloc(1, sizeof(*m));
    if (!h || !m) { free(h); free(m); return NULL; }
    h->cam = m;
    cam_sensor_init(m);
    m->white = 0xFFFFF;
    m->min_range = 64 * CAM_BLOCK_SAMPLES;
    m->min_digit = CAM_MIN_DIGIT_DEFAULT | CAM_MIN_CONTRAST_DEFAULT << 8;
    for (int i = 0; i < 784; i++) m->gain[i] = CAM_FLAT_ONE;
    m->min_margin = CAM_MIN_MARGIN_DEFAULT;
    m->s_margin = CAM_SEARCH_MARGIN_DEFAULT;
    m->vignette = getenv("NNCORE_CAM_VIGNETTE") != NULL;
    m->bright = getenv("NNCORE_CAM_BRIGHT") ? atof(getenv("NNCORE_CAM_BRIGHT")) : 0;
    const char *gf = getenv("NNCORE_CAM_GAINS"); /* tests: gains after "power-up", as 'cam flatfield save' writes them */
    if (gf) {
        FILE *f = fopen(gf, "r");
        unsigned v;
        for (int i = 0; f && i < 784 && fscanf(f, "%u", &v) == 1; i++) m->gain[i] = (uint16_t)v;
        if (f) fclose(f);
    }
    m->status = CAM_ST_CFG_DONE | CAM_ST_ID_OK | CAM_ST_PIXCLK | CAM_ST_GEOM_OK
              | CAM_ST_TX_CFG | CAM_ST_TX_ID_OK | CAM_ST_HPD | CAM_ST_MONITOR;
    m->tx[0x41] = 0x10;
    m->tx[0x42] = 0x60;
    m->tx[0x3E] = 0x04;       /* VIC 1 */
    m->tx[0xF5] = 0x75;
    m->tx[0xF6] = 0x11;
    m->tx_setups = 1;
    m->t_open = mono_s();
    m->next_frame = m->t_open + cam_frame_s(m);
    const char *csv = getenv("NNCORE_CAM_CSV");
    if (csv && !(m->csv = fopen(csv, "r"))) perror(csv);
    const char *ctrl = getenv("NNCORE_CAM_CTRL"); /* tests: CTRL after "reset", e.g. 0x18 = CENTER + SCALE */
    if (ctrl) m->ctrl = (uint32_t)strtoul(ctrl, NULL, 0) & CAM_CTRL_MODE;
    return h;
}

static uint32_t cam_read(cam_model *m, uint32_t off)
{
    cam_advance(m);
    if (off >= CAM_IMAGE(0) && off < CAM_IMAGE(CAM_IMG_WORDS)) {
        const uint8_t *p = &m->img[off - CAM_IMAGE(0)];
        return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24;
    }
    if (off >= CAM_SCORES(0) && off <= CAM_DIGITS_WORD)
        return m->res[(off - CAM_SCORES(0)) / 4];
    uint32_t video = (uint32_t)((mono_s() - m->t_open) * 60.0);
    switch (off) {
    case CAM_REG_ID:         return CAM_ID_VALUE;
    case CAM_REG_CLK_HZ:     return (uint32_t)mock_clk_hz();
    case CAM_REG_CTRL:       return m->ctrl;
    case CAM_REG_STATUS:     return m->status | ((video >> 5) & 1u ? CAM_ST_VIDEO : 0u) | (m->cal_pend ? CAM_ST_FLAT_CAL : 0u);
    case CAM_REG_FLAT_INDEX: return m->flat_idx;
    case CAM_REG_FLAT_GAIN: {
        uint32_t g = m->flat_idx < 784 ? m->gain[m->flat_idx] : 0;
        m->flat_idx = (m->flat_idx + 1) & 0x3FFu;
        return g;
    }
    case CAM_REG_CHIP_ID:    return m->sensor[0];
    case CAM_REG_I2C:        return m->i2c;
    case CAM_REG_GEOMETRY:   return 480u << 16 | 640u;
    case CAM_REG_FRAMES:     return (m->good & 0xFFFFu) << 16 | (m->frames & 0xFFFFu);
    case CAM_REG_FRAME_TIME: return (uint32_t)(cam_frame_s(m) * 100e6 + 0.5);
    case CAM_REG_SUM_MIN:    return m->sum_min;
    case CAM_REG_SUM_MAX:    return m->sum_max;
    case CAM_REG_BLACK:      return m->black;
    case CAM_REG_WHITE:      return m->white;
    case CAM_REG_MIN_RANGE:  return m->min_range;
    case CAM_REG_THRESHOLD:  return m->threshold;
    case CAM_REG_MIN_DIGIT:  return m->min_digit;
    case CAM_REG_MIN_MARGIN: return m->min_margin;
    case CAM_REG_DIGITS:     return m->digits;
    case CAM_REG_NN_CYCLES:  return m->nn_cycles;
    case CAM_REG_GRAB:       return m->grab | (m->grab && m->held ? CAM_GRAB_FROZEN : 0u);
    case CAM_REG_FB_ADDR:    return m->fb_addr;
    case CAM_REG_SEARCH_MARGIN: return m->s_margin;
    case CAM_REG_DET_INDEX:  return m->det_idx;
    case CAM_REG_FB_DATA: {
        uint32_t w = CAM_FB_READY;
        for (unsigned k = 0; k < 3; k++) {
            unsigned a = m->fb_addr + k;
            if (m->fb && a < CAM_FB_W * CAM_FB_H) w |= (uint32_t)(m->fb[a] & 0x3FFu) << (10 * k);
        }
        return w;
    }
    case CAM_REG_SEQ:        return m->seq;
    case CAM_REG_RESULT:     return m->result;
    case CAM_REG_NN_COUNT:   return m->nn_count;
    case CAM_REG_HDMI_I2C:   return m->tx_i2c;
    case CAM_REG_VIDEO_FRAMES: return video;
    case CAM_REG_HDMI_INFO:  return (uint32_t)m->tx[0x3E] << 24 | (uint32_t)m->tx[0x41] << 16
                                  | (uint32_t)m->tx[0x42] << 8 | (m->tx_setups & 0xFFu);
    default:                 return 0;
    }
}

static void cam_write(cam_model *m, uint32_t off, uint32_t v)
{
    cam_advance(m);
    switch (off) {
    case CAM_REG_CTRL:
        m->ctrl = v & CAM_CTRL_MODE;
        if (v & CAM_CTRL_FLAT_CAL) m->cal_pend = 1;
        m->status &= ~CAM_ST_CONFLICT;
        if (v & CAM_CTRL_HDMI_REINIT)
            m->tx_setups++;
        if (v & CAM_CTRL_REINIT)
            cam_sensor_init(m);
        break;
    case CAM_REG_I2C: {
        unsigned reg = (v >> 16) & 0xFFu;
        if (v & CAM_I2C_READ) m->i2c = m->sensor[reg];
        else { m->sensor[reg] = (uint16_t)v; m->i2c = 0; }
        break;
    }
    case CAM_REG_HDMI_I2C: {
        unsigned reg = (v >> 8) & 0xFFu;
        if (v & CAM_I2C_READ) m->tx_i2c = m->tx[reg];
        else { if (reg != 0x42 && reg != 0xF5 && reg != 0xF6) m->tx[reg] = (uint8_t)v; m->tx_i2c = 0; }
        break;
    }
    case CAM_REG_BLACK:     m->black = v & 0xFFFFFu; break;
    case CAM_REG_WHITE:     m->white = v & 0xFFFFFu; break;
    case CAM_REG_MIN_RANGE: m->min_range = v & 0xFFFFFu; break;
    case CAM_REG_THRESHOLD: m->threshold = v & 0xFFu; break;
    case CAM_REG_MIN_DIGIT: m->min_digit = v & 0xFF1Fu; break;
    case CAM_REG_FLAT_INDEX: m->flat_idx = v & 0x3FFu; break;
    case CAM_REG_MIN_MARGIN: m->min_margin = v & 0xFFFFu; break;
    case CAM_REG_GRAB:
        m->grab = v & CAM_GRAB_FREEZE;
        if (!m->grab) m->held = 0;
        break;
    case CAM_REG_FB_ADDR:   m->fb_addr = v & 0x1FFFFu; break;
    case CAM_REG_SEARCH_MARGIN: m->s_margin = v & 0xFFFFu; break;
    case CAM_REG_DET_INDEX: m->det_idx = v & 0x3Fu; break;
    case CAM_REG_FLAT_GAIN:
        if (m->flat_idx < 784 && !m->cal_pend) m->gain[m->flat_idx] = (uint16_t)v;
        m->flat_idx = (m->flat_idx + 1) & 0x3FFu;
        break;
    default: break;
    }
}

/* ---- HAL ------------------------------------------------------------------- */
nn_hal *nn_hal_open(uint64_t phys_base, uint64_t span)
{
    (void)span;
    if (phys_base == CAM_DEFAULT_BASE)
        return cam_model_open();
    struct nn_hal *h = calloc(1, sizeof(*h));
    const char *path = getenv("NNCORE_QNET");
    if (!h || qnet_load(&h->net, path ? path : "../nn/generated/network.qnet")) { free(h); return NULL; }
    if (qnet_inputs(&h->net) > (int)NNC_MAX_INPUTS || qnet_outputs(&h->net) > (int)NNC_MAX_OUTPUTS) {
        fprintf(stderr, "network too large for the core's register map\n");
        free(h);
        return NULL;
    }
    mock_core = h;
    return h;
}

void nn_hal_close(nn_hal *h)
{
    if (!h) return;
    if (h->cam) {
        if (h->cam->csv) fclose(h->cam->csv);
        free(h->cam->line);
        free(h->cam->fb);
        free(h->cam);
    }
    if (h == mock_core) mock_core = NULL;
    for (int l = 0; l < h->net.n; l++) { free(h->net.op[l].wt); free(h->net.op[l].b); }
    free(h);
}

uint32_t nn_hal_read32(nn_hal *h, uint32_t off)
{
    if (h->cam) return cam_read(h->cam, off);
    int n_in = qnet_inputs(&h->net), n_out = qnet_outputs(&h->net);
    if (off >= NNC_INPUT(0) && off < NNC_INPUT(n_in)) return (uint32_t)h->input[h->fill][(off - NNC_INPUT(0)) / 4];
    for (unsigned b = 0; b < 2; b++)
        if (off >= NNC_OUTPUT(b, 0) && off < NNC_OUTPUT(b, n_out)) return (uint32_t)h->output[b][(off - NNC_OUTPUT(b, 0)) / 4];
    switch (off) {
    case NNC_REG_ID:       return NNC_ID_VALUE;
    case NNC_REG_STATUS:   return (h->done ? NNC_STATUS_DONE : 0) | (h->buf ? NNC_STATUS_BUF : 0) | (h->fill ? NNC_STATUS_FILL : 0);
    case NNC_REG_HASH:     return h->net.hash;
    case NNC_REG_NINPUTS:  return (uint32_t)n_in;
    case NNC_REG_NOUTPUTS: return (uint32_t)n_out;
    case NNC_REG_FORMAT: {
        uint32_t layers = 0; /* dense layers and convolutions, as the cores count them */
        for (int l = 0; l < h->net.n; l++) layers += h->net.op[l].kind != QNET_POOL;
        return h->net.frac | (h->net.bits << 8) | (layers << 16) | (h->net.lanes << 24);
    }
    case NNC_REG_CYCLES:   return h->cycles;
    case NNC_REG_ARGMAX(0): return h->argmax[0];
    case NNC_REG_ARGMAX(1): return h->argmax[1];
    case NNC_REG_COUNT:    return h->count;
    default:               return 0;
    }
}

void nn_hal_write32(nn_hal *h, uint32_t off, uint32_t v)
{
    if (h->cam) { cam_write(h->cam, off, v); return; }
    int n_in = qnet_inputs(&h->net);
    if (off >= NNC_INPUT(0) && off < NNC_INPUT(n_in)) {
        /* The hardware stores the low 16 bits (sign-extended on read). */
        h->input[h->fill][(off - NNC_INPUT(0)) / 4] = qnet_sat((int16_t)(v & 0xFFFF), h->net.bits);
    } else if (off >= NNC_INPUT_PACKED(0) && off < NNC_INPUT_PACKED((n_in + 1) / 2)) {
        int k = (int)(off - NNC_INPUT_PACKED(0)) / 4;
        h->input[h->fill][2 * k] = qnet_sat((int16_t)(v & 0xFFFF), h->net.bits);
        if (2 * k + 1 < n_in)
            h->input[h->fill][2 * k + 1] = qnet_sat((int16_t)(v >> 16), h->net.bits);
    } else if (off == NNC_REG_CTRL && (v & NNC_CTRL_START)) {
        compute(h);
    }
}

void nn_hal_barrier(nn_hal *h)
{
    (void)h;
}

const char *nn_hal_backend(void)
{
    return "mock-core";
}
