/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception */
/*
 * cam_regs.h - Register map of the TRDB-D5M camera block cam_0
 * (hw/cam/rtl/cam_nn.vhd). Byte offsets, 32-bit accesses only.
 *
 * The block turns each 640x480 frame into a 28x28 gray image (16x16 block
 * sums of the raw Bayer samples, inverted and stretched to 0..255, ink =
 * 255), writes it into nn_core's input buffer through its own bus master,
 * starts the core and keeps the result. Feeding is off after reset, so
 * nn_core is free for the other nncore commands until CTRL.FEED is set.
 * The HDMI preview (ADV7513, 640x480 @ 60 Hz) runs without the HPS: live
 * camera image, network window, network input, digit and scores.
 */
#ifndef CAM_REGS_H
#define CAM_REGS_H

/* LWH2F bridge 0x2000_0000 + cam_0 base 0x0101_0000 (quartus/add_cam.tcl) */
#define CAM_DEFAULT_BASE  0x21010000UL
#define CAM_SPAN          0x800UL

#define CAM_ID_VALUE      0x43414D31u /* "CAM1" */

#define CAM_REG_ID         0x000u /* RO */
#define CAM_REG_CTRL       0x004u /* RW  bit0 FEED, bit1 MANUAL, bit8 REINIT (write 1) */
#define CAM_REG_STATUS     0x008u /* RO  see CAM_ST_* */
#define CAM_REG_CHIP_ID    0x00Cu /* RO  sensor CHIP_VERSION (0x1801) */
#define CAM_REG_I2C        0x010u /* W: [31] read, [23:16] reg, [15:0] value; R: [15:0] data, [16] NACK, [31] busy */
#define CAM_REG_GEOMETRY   0x014u /* RO  [15:0] pixels per line, [31:16] lines per frame */
#define CAM_REG_FRAMES     0x018u /* RO  [15:0] frames seen, [31:16] frames with a complete window */
#define CAM_REG_FRAME_TIME 0x01Cu /* RO  clk cycles (CLK_HZ) between the last two frames */
#define CAM_REG_SUM_MIN    0x020u /* RO  smallest 16x16 block sum of the last complete frame */
#define CAM_REG_SUM_MAX    0x024u /* RO  largest */
#define CAM_REG_BLACK      0x028u /* RW  manual level for ink (block sum) */
#define CAM_REG_WHITE      0x02Cu /* RW  manual level for paper (block sum) */
#define CAM_REG_MIN_RANGE  0x030u /* RW  smallest stretch range (block sum) */
#define CAM_REG_SEQ        0x034u /* RO  frames classified; RESULT, NN_COUNT, IMAGE change with it */
#define CAM_REG_RESULT     0x038u /* RO  [15:0] argmax, [16] nn_core output buffer of that run, [17] no digit */
#define CAM_REG_NN_COUNT   0x03Cu /* RO  nn_core DONE_COUNT after that run */
#define CAM_REG_HDMI_I2C   0x040u /* W: [31] read, [15:8] reg, [7:0] value; R: [7:0] data, [16] NACK, [31] busy */
#define CAM_REG_VIDEO_FRAMES 0x044u /* RO  video frames sent (60 per second) */
#define CAM_REG_HDMI_INFO  0x048u /* RO  [7:0] setups, [15:8] ADV7513 0x42, [23:16] 0x41, [31:24] 0x3E */
#define CAM_REG_THRESHOLD  0x04Cu /* RW  [7:0] stretched values below it become 0 (background); 0 = off */
#define CAM_REG_MIN_DIGIT  0x050u /* RW  [4:0] smallest longer box side (of 28) that is a digit (default 6; 0 = off),
                                     [15:8] smallest frame contrast in 16ths of a sample level (default 64 = 1024 of 4095; 0 = off) */
#define CAM_REG_FLAT_INDEX 0x054u /* RW  [9:0] block index (by*28 + bx) for FLAT_GAIN */
#define CAM_REG_FLAT_GAIN  0x058u /* RW  [15:0] gain of block FLAT_INDEX, Q3.13 (8192 = 1.0); each access increments FLAT_INDEX */
#define CAM_FLAT_ONE       8192u
#define CAM_REG_MIN_MARGIN 0x05Cu /* RW  [15:0] smallest best - second score (Q8.8) that is sure (default 640 = 2.5; 0 = off) */
#define CAM_MIN_MARGIN_DEFAULT 640u
#define CAM_RESULT_UNSURE  (1u << 18) /* RESULT: best score less than MIN_MARGIN ahead of the second */
#define CAM_RESULT2_UNSURE (1u << 17)
#define CAM_REG_DIGITS     0x060u /* RO  several digits (MULTI): [31] multi, [30:28] count, [27:24] unsure, [15:0] digits (leftmost in [3:0]) */
#define CAM_REG_NN_CYCLES  0x064u /* RO  nn_core CYCLES of the last camera inference (HDMI info box) */
#define CAM_REG_GRAB       0x068u /* RW  [0] FREEZE: keep the next complete frame in the preview buffer, [1] FROZEN (RO) */
#define CAM_REG_FB_ADDR    0x06Cu /* RW  [16:0] word y*320 + x: a write starts reading words FB_ADDR .. FB_ADDR + 2 */
#define CAM_REG_FB_DATA    0x070u /* RO  [31] READY, word FB_ADDR in [9:0], + 1 in [19:10], + 2 in [29:20] */
#define CAM_GRAB_FREEZE    (1u << 0)
#define CAM_GRAB_FROZEN    (1u << 1)
#define CAM_FB_READY       (1u << 31)
#define CAM_FB_W           320u   /* preview buffer: 2x2 Bayer quads of the 640x480 frame, */
#define CAM_FB_H           240u   /* each (R + G + G + B) / 16, 10 bit */
/* whole-image search (CTRL.SEARCH, hw/cam/rtl/cam_search.vhd; core 784 -> 11, output 10 = background) */
#define CAM_REG_SEARCH_SEQ    0x074u /* RO  searches finished; the list changes with it */
#define CAM_REG_SEARCH_INFO   0x078u /* RO  [6:0] detections, [8] BUSY, [9] MISMATCH, [31:16] windows through the network */
#define CAM_REG_SEARCH_CYCLES 0x07Cu /* RO  clk cycles of that search */
#define CAM_REG_SEARCH_MARGIN 0x080u /* RW  [15:0] smallest margin of a detection, Q8.8 (default 384) */
#define CAM_REG_DET_INDEX     0x084u /* RW  [5:0] list entry for DET_A / DET_B */
#define CAM_REG_DET_A         0x088u /* RO  [31] valid, [30:28] level, [27:24] digit, [21:11] cy, [10:0] cx */
#define CAM_REG_DET_B         0x08Cu /* RO  [16:0] margin, Q8.8 */
#define CAM_REG_CLK_HZ        0x090u /* RO  frequency of the block's clock (0 on older images: 100 MHz) */
#define CAM_SEARCH_N(i)       ((i) & 0x7Fu)
#define CAM_SEARCH_BUSY       (1u << 8)
#define CAM_SEARCH_MISMATCH   (1u << 9)
#define CAM_SEARCH_RUN(i)     ((i) >> 16)
#define CAM_SEARCH_MAX_DETS   48u
#define CAM_SEARCH_MARGIN_DEFAULT 384u
#define CAM_DET_VALID         (1u << 31)
#define CAM_DET_LEVEL(a)      (((a) >> 28) & 7u)
#define CAM_DET_DIGIT(a)      (((a) >> 24) & 0xFu)
#define CAM_DET_CY(a)         (((a) >> 11) & 0x7FFu)
#define CAM_DET_CX(a)         ((a) & 0x7FFu)
#define CAM_DIGITS_MULTI   (1u << 31)
#define CAM_DIGITS_COUNT(w) (((w) >> 28) & 7u)
#define CAM_DIGITS_UNSURE(w, k) (((w) >> (24 + (k))) & 1u)
#define CAM_DIGITS_DIGIT(w, k)  (((w) >> (4 * (k))) & 0xFu)
#define CAM_RESULT_NO_DIGIT (1u << 17) /* RESULT: no ink, or its box below MIN_DIGIT (the frame is still classified) */
#define CAM_MIN_DIGIT_DEFAULT 6u
#define CAM_MIN_CONTRAST_DEFAULT 64u /* 1024 of 4095 */
#define CAM_MIN_DIGIT_SIDE(r)     ((r) & 0x1Fu)
#define CAM_MIN_DIGIT_CONTRAST(r) (((r) >> 8) & 0xFFu)
/* RO: pixels 4w..4w+3 of the last classified image in bytes 0..3, w = 0..195 */
#define CAM_IMAGE(w)       (0x400u + 4u * (unsigned)(w))
/* RO: scores of that image, output 2k in bits 15..0 and 2k+1 in bits 31..16 (Q8.8 raw) */
#define CAM_SCORES(k)      CAM_IMAGE(196u + (unsigned)(k))
#define CAM_RESULT2        CAM_IMAGE(201u) /* [31] valid, [30] no digit, [29:25] dy, [24:20] dx, [16] nn_core buffer, [15:0] argmax */
#define CAM_RESULT2_NO_DIGIT (1u << 30)
/* [31] scaled (CTRL.SCALE and some ink); bounding box before scaling: [28:24] y0, [20:16] x0, [12:8] h, [4:0] w */
#define CAM_BOX            CAM_IMAGE(202u)
#define CAM_DIGITS_WORD    CAM_IMAGE(203u) /* as CAM_REG_DIGITS, for the HDMI panel */
#define CAM_BOX_SCALED(w)  (((w) >> 31) & 1u)
#define CAM_BOX_X0(w)      ((int)(((w) >> 16) & 0x1Fu))
#define CAM_BOX_Y0(w)      ((int)(((w) >> 24) & 0x1Fu))
#define CAM_BOX_W(w)       ((int)((w) & 0x1Fu))
#define CAM_BOX_H(w)       ((int)(((w) >> 8) & 0x1Fu))
/* signed 5-bit centring shift in CAM_RESULT2 (0 unless CTRL.CENTER) */
#define CAM_RESULT2_DX(w)  ((int)(((w) >> 20) & 0x1Fu) - (int)(((w) >> 20) & 0x10u) * 2)
#define CAM_RESULT2_DY(w)  ((int)(((w) >> 25) & 0x1Fu) - (int)(((w) >> 25) & 0x10u) * 2)

#define CAM_IMG_SIZE       28
#define CAM_IMG_WORDS      196
#define CAM_N_SCORES       10
#define CAM_BLOCK_SAMPLES  256u   /* raw 12-bit samples per block: levels = mean * 256 */
#define CAM_SATURATED      4090.0 /* brightest block mean at or above: white clipped */
#define CAM_AUTOEXP_TARGET 3700.0 /* 'nncore cam autoexposure': brightest block about 90 % */
#define CAM_EXPOSURE_MAX   480L   /* default rows: longer exposure would lower the frame rate */

#define CAM_CTRL_FEED      (1u << 0)
#define CAM_CTRL_MANUAL    (1u << 1)
#define CAM_CTRL_RAW       (1u << 2) /* HDMI camera image linear, not stretched like the network input */
#define CAM_CTRL_CENTER    (1u << 3) /* shift the image so its centre of mass is at (14, 14) +- 0.5 */
#define CAM_CTRL_SCALE     (1u << 4) /* before centring, scale the digit's bounding box to 20 pixels (as MNIST) */
#define CAM_CTRL_FLAT      (1u << 5) /* correct each block sum with its flat-field gain (vignetting, uneven light) */
#define CAM_CTRL_MULTI     (1u << 6) /* several digits side by side (with SCALE): split at empty columns */
#define CAM_CTRL_SEARCH    (1u << 7) /* whole-image search instead of the 28x28 window (FEED ignored) */
#define CAM_CTRL_REINIT    (1u << 8)
#define CAM_CTRL_HDMI_REINIT (1u << 9)
#define CAM_CTRL_FLAT_CAL  (1u << 10) /* write 1: compute the gains from the next frame (white page) */
#define CAM_CTRL_MODE      (CAM_CTRL_FEED | CAM_CTRL_MANUAL | CAM_CTRL_RAW | CAM_CTRL_CENTER | CAM_CTRL_SCALE | CAM_CTRL_FLAT | CAM_CTRL_MULTI | CAM_CTRL_SEARCH) /* read back */

#define CAM_ST_CFG_DONE    (1u << 0) /* I2C init finished */
#define CAM_ST_ID_OK       (1u << 1) /* CHIP_VERSION = 0x1801 */
#define CAM_ST_NACK        (1u << 2) /* sensor did not acknowledge (sticky until REINIT) */
#define CAM_ST_I2C_BUSY    (1u << 3)
#define CAM_ST_PIXCLK      (1u << 4) /* PIXCLK / 2^24 heartbeat */
#define CAM_ST_FVAL        (1u << 5)
#define CAM_ST_GEOM_OK     (1u << 6) /* last frame was 640 x 480 */
#define CAM_ST_BUSY        (1u << 7) /* a frame is being sent / classified */
#define CAM_ST_CONFLICT    (1u << 8) /* nn_core ran other inferences around a camera run (sticky) */
#define CAM_ST_MISMATCH    (1u << 9) /* nn_core is not a 784-input network in the expected format */
#define CAM_ST_TX_CFG      (1u << 10) /* ADV7513 set up */
#define CAM_ST_TX_ID_OK    (1u << 11) /* ADV7513 chip ID 0x7511 */
#define CAM_ST_TX_NACK     (1u << 12) /* no acknowledge from the ADV7513 in the last setup or poll */
#define CAM_ST_HPD         (1u << 13) /* ADV7513: hot plug detect */
#define CAM_ST_MONITOR     (1u << 14) /* ADV7513: monitor sense (a powered sink is connected) */
#define CAM_ST_VIDEO       (1u << 15) /* video frame counter / 32 (toggles every ~0.5 s) */
#define CAM_ST_FLAT_CAL    (1u << 16) /* flat-field calibration pending / running */

#define CAM_I2C_READ       (1u << 31)
#define CAM_I2C_NACK       (1u << 16)
#define CAM_I2C_BUSY       (1u << 31)

/* MT9P001 registers used by nncore */
#define MT9P001_HBLANK        0x05
#define MT9P001_VBLANK        0x06
#define MT9P001_SHUTTER_UPPER 0x08
#define MT9P001_SHUTTER_LOWER 0x09
#define MT9P001_ROW_MODE      0x22 /* [5:4] row bin - 1, [2:0] row skip - 1 */
#define MT9P001_COL_MODE      0x23
#define MT9P001_GAIN          0x35 /* global gain, 8 = 1x */
#define MT9P001_PLL_CTRL      0x10 /* [1] use the PLL, [0] power it */
#define MT9P001_PLL_CFG1      0x11 /* [15:8] M, [5:0] N - 1 */
#define MT9P001_PLL_CFG2      0x12 /* [4:0] P1 - 1 */

/* XCLKIN as cam_nn makes it: the block's clock by an even number, at most 25 MHz */
static inline double mt9p001_xclkin_hz(double clk_hz)
{
    unsigned half = 1;
    while (clk_hz / (2 * half) > 25e6) half++;
    return clk_hz / (2 * half);
}

/* PIXCLK from the PLL registers: XCLKIN, or XCLKIN / N * M / P1 (cam_nn: 75 MHz) */
static inline double mt9p001_pixclk_hz(double xclkin_hz, unsigned ctrl, unsigned cfg1, unsigned cfg2)
{
    if (!(ctrl & 2u)) return xclkin_hz;
    return xclkin_hz / ((cfg1 & 0x3Fu) + 1u) * (cfg1 >> 8) / ((cfg2 & 0x1Fu) + 1u);
}

/* Row time in PIXCLKs for the 640-column output (MT9P001 data sheet, frame timing):
 * 2 * max(320 + max(HB, HBmin), 41 + 346 (row_bin + 1) + 99), HBmin = 346 (row_bin + 1) + 64 + 40 / (col_bin + 1).
 * Rows bin 4x: 3556 (142.2 us at 25 MHz), bin 2x: 2172 (86.9 us), only skipped: 1480 (59.2 us);
 * frame rates 13.9 / 22.7 / 33.4 fps measured 2026-11-23. Bin 2x at 37.5 MHz: 57.9 us,
 * 34.1 fps; at 50 MHz 43.4 us, 45.5 fps (measured 2026-12-17);
 * at 75 MHz 29.0 us, 68.3 fps (measured 2026-12-18). */
static inline unsigned mt9p001_row_pclk(unsigned hblank, unsigned row_mode, unsigned col_mode)
{
    unsigned rb = (row_mode >> 4) & 3u, cb = (col_mode >> 4) & 3u;
    unsigned hb = hblank + 1u, hbmin = 346u * (rb + 1u) + 64u + 40u / (cb + 1u);
    unsigned a = 320u + (hb > hbmin ? hb : hbmin), b = 41u + 346u * (rb + 1u) + 99u;
    return 2u * (a > b ? a : b);
}
/* Rows per frame: max(480 + VB, exposure + 1), VB = vertical blank + 1. */
static inline unsigned long mt9p001_frame_rows(unsigned vblank, unsigned long shutter)
{
    unsigned long r = 480ul + vblank + 1ul;
    return shutter + 1ul > r ? shutter + 1ul : r;
}

#endif /* CAM_REGS_H */
