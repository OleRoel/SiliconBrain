/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception */
/*
 * nn_accel_regs.h - Register map of the nn_accel_avmm FPGA component.
 *
 * MUST be kept in sync with hw/rtl/nn_accel_pkg.vhd.
 * All offsets are byte offsets relative to the component base address.
 * All registers are 32 bit wide and must be accessed with 32-bit accesses.
 */
#ifndef NN_ACCEL_REGS_H
#define NN_ACCEL_REGS_H

/* Physical base of the Agilex 5 lightweight HPS-to-FPGA bridge. */
#define NN_LWH2F_BASE        0x20000000UL
/* Offset of the component inside the LWH2F window (set in Platform Designer). */
#define NN_ACCEL_OFFSET      0x00000000UL
#define NN_ACCEL_DEFAULT_BASE (NN_LWH2F_BASE + NN_ACCEL_OFFSET)
#define NN_ACCEL_SPAN        0x100UL

#define NN_ID_VALUE          0x4E4E0100u /* "NN" v1.0 */
#define NN_MAX_INPUTS        16u
#define NN_FRAC_BITS         16

#define NN_REG_ID            0x00u /* RO */
#define NN_REG_CTRL          0x04u /* WO  bit0 START, bit1 CLEAR */
#define NN_REG_STATUS        0x08u /* RO  bit0 BUSY,  bit1 DONE */
#define NN_REG_OPCODE        0x0Cu /* RW */
#define NN_REG_A             0x10u /* RW  Q16.16 */
#define NN_REG_B             0x14u /* RW  Q16.16 */
#define NN_REG_RESULT        0x18u /* RO  Q16.16 */
#define NN_REG_CYCLES        0x1Cu /* RO  clock cycles of last operation */
#define NN_REG_NINPUTS       0x20u /* RW  1..16 */
#define NN_REG_BIAS          0x24u /* RW  Q16.16 */
#define NN_REG_ACT           0x28u /* RW  activation */
#define NN_REG_X(i)          (0x40u + 4u * (unsigned)(i)) /* RW x[0..15] */
#define NN_REG_W(i)          (0x80u + 4u * (unsigned)(i)) /* RW w[0..15] */

#define NN_CTRL_START        (1u << 0)
#define NN_CTRL_CLEAR        (1u << 1)
#define NN_STATUS_BUSY       (1u << 0)
#define NN_STATUS_DONE       (1u << 1)

enum nn_opcode {
    NN_OP_PASS   = 0, /* RESULT = A */
    NN_OP_ADD    = 1, /* RESULT = A + B (saturating) */
    NN_OP_MUL    = 2, /* RESULT = A * B (saturating) */
    NN_OP_NEURON = 3, /* RESULT = act(sum x[i]*w[i] + bias) */
};

enum nn_activation {
    NN_ACT_NONE = 0,
    NN_ACT_RELU = 1,
};

#endif /* NN_ACCEL_REGS_H */
