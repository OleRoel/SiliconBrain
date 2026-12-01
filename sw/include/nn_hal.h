/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception */
/*
 * nn_hal.h - Minimal hardware abstraction for 32-bit register access.
 *
 * Two backends exist:
 *   hal_devmem.c - real hardware: mmap() of /dev/mem on the DE25 HPS
 *   hal_mock.c   - software model of the FPGA component for host testing
 */
#ifndef NN_HAL_H
#define NN_HAL_H

#include <stdint.h>

typedef struct nn_hal nn_hal;

/* Map the register window at physical address 'phys_base'. Returns NULL on error. */
nn_hal  *nn_hal_open(uint64_t phys_base, uint64_t span);
void     nn_hal_close(nn_hal *hal);
uint32_t nn_hal_read32(nn_hal *hal, uint32_t offset);
void     nn_hal_write32(nn_hal *hal, uint32_t offset, uint32_t value);
/* Wait until previously issued register writes have completed (Arm DSB).
 * Device writes may be acknowledged early, and AXI reads and writes travel on
 * separate channels, so a read issued after a write can otherwise overtake it. */
void     nn_hal_barrier(nn_hal *hal);
/* Human-readable backend name ("devmem" or "mock"). */
const char *nn_hal_backend(void);

#endif /* NN_HAL_H */
