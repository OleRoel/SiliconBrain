/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception */
/*
 * fixed_point.h - Q16.16 helpers shared by the driver and the CLI.
 */
#ifndef FIXED_POINT_H
#define FIXED_POINT_H

#include <math.h>
#include <stdint.h>

#define Q16_ONE  65536.0
#define Q16_MAX  ((double)INT32_MAX / Q16_ONE)
#define Q16_MIN  ((double)INT32_MIN / Q16_ONE)

/* Convert a double to Q16.16 (round to nearest, saturating). */
static inline int32_t q16_from_double(double v)
{
    double s = round(v * Q16_ONE);
    if (s >= (double)INT32_MAX) return INT32_MAX;
    if (s <= (double)INT32_MIN) return INT32_MIN;
    return (int32_t)s;
}

static inline double q16_to_double(int32_t q)
{
    return (double)q / Q16_ONE;
}

#endif /* FIXED_POINT_H */
