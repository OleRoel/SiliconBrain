/* SPDX-FileCopyrightText: 2026 Ole Roel
 * SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception */
/*
 * hal_devmem.c - Register access via mmap() of /dev/mem (runs on the DE25 HPS).
 *
 * Requires root (or CAP_SYS_RAWIO) and a kernel that allows /dev/mem access
 * to the bridge window (CONFIG_STRICT_DEVMEM only restricts System RAM, the
 * FPGA bridge region at 0x2000_0000 is I/O memory and is allowed).
 * The LWH2F bridge must be enabled (released from reset) - this is done by
 * U-Boot / Linux when the FPGA is configured with the HPS bridges enabled.
 */
#define _DEFAULT_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "nn_hal.h"

struct nn_hal {
    int                fd;
    void              *map_base;  /* page aligned mapping */
    size_t             map_len;
    volatile uint8_t  *regs;      /* component base inside the mapping */
};

nn_hal *nn_hal_open(uint64_t phys_base, uint64_t span)
{
    long page = sysconf(_SC_PAGESIZE);
    uint64_t aligned = phys_base & ~((uint64_t)page - 1);
    uint64_t delta = phys_base - aligned;

    nn_hal *hal = calloc(1, sizeof(*hal));
    if (!hal)
        return NULL;

    hal->fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (hal->fd < 0) {
        fprintf(stderr, "open(/dev/mem): %s (are you root?)\n", strerror(errno));
        free(hal);
        return NULL;
    }

    hal->map_len = (size_t)(delta + span);
    hal->map_base = mmap(NULL, hal->map_len, PROT_READ | PROT_WRITE, MAP_SHARED,
                         hal->fd, (off_t)aligned);
    if (hal->map_base == MAP_FAILED) {
        fprintf(stderr, "mmap(0x%llx): %s\n", (unsigned long long)aligned,
                strerror(errno));
        close(hal->fd);
        free(hal);
        return NULL;
    }
    hal->regs = (volatile uint8_t *)hal->map_base + delta;
    return hal;
}

void nn_hal_close(nn_hal *hal)
{
    if (!hal)
        return;
    munmap(hal->map_base, hal->map_len);
    close(hal->fd);
    free(hal);
}

uint32_t nn_hal_read32(nn_hal *hal, uint32_t offset)
{
    return *(volatile uint32_t *)(hal->regs + offset);
}

void nn_hal_write32(nn_hal *hal, uint32_t offset, uint32_t value)
{
    *(volatile uint32_t *)(hal->regs + offset) = value;
}

void nn_hal_barrier(nn_hal *hal)
{
    (void)hal;
#if defined(__aarch64__)
    __asm__ __volatile__("dsb sy" ::: "memory");
#else
    __sync_synchronize();
#endif
}

const char *nn_hal_backend(void)
{
    return "devmem";
}
