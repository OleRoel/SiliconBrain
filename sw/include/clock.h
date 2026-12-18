/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception */
/* The clock of nn_core and cam_0, which all their cycle registers count. */
#ifndef CLOCK_H
#define CLOCK_H

#include "cam_regs.h"
#include "nn_hal.h"

/* cam_0's CLK_HZ register; 100 MHz without a camera block or on images older than the
 * register (it reads 0 there; reads of an unmapped address are harmless). */
static inline double fabric_clock_hz(void)
{
    static double hz;
    if (hz == 0) {
        uint32_t v = 0;
        nn_hal *h = nn_hal_open(CAM_DEFAULT_BASE, CAM_SPAN);
        if (h) {
            if (nn_hal_read32(h, CAM_REG_ID) == CAM_ID_VALUE) v = nn_hal_read32(h, CAM_REG_CLK_HZ);
            nn_hal_close(h);
        }
        hz = v ? v : 100e6;
    }
    return hz;
}

#endif /* CLOCK_H */
