# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# CLIs for the DE25 FPGA accelerators
#   nnfpga - hand-written VHDL MAC unit (hw/rtl)
#   nncore - Clash-generated network core (nn/, quartus/)
#
#   make            cross-compile both for the DE25 HPS (aarch64, /dev/mem backend)
#   make mock       native builds with software models of the FPGA (no board needed)
#   make test       build the mocks and run the self tests
#   make race      nnrace (FPGA against ARM) with fixfold's C target from NET_C_DIR (default
#                  ../build/c-stream, made by the top-level `make race`), board and mock build
#   make search    the digit search in C (search.c, search_cli, libsearch.so for sw/webcam) with
#                  fixfold's C target of the search network from SEARCH_C_DIR (default
#                  ../build/c-search, made by the top-level `make search-c`), native
#   make search-arm  search_cli for the DE25-Nano's HPS (aarch64, static)
#   make clean
#
# Override the cross compiler if needed, e.g.:
#   make CROSS_COMPILE=aarch64-linux-gnu-

CROSS_COMPILE ?= aarch64-none-linux-gnu-
CFLAGS  ?= -O2
CFLAGS  += -std=c11 -Wall -Wextra -Wpedantic -D_POSIX_C_SOURCE=200809L -Iinclude
LDLIBS  += -lm

COMMON_SRC := src/main.c src/nn_accel.c src/nn_model.c
HDRS       := $(wildcard include/*.h)

BUILD := build

NET_C_DIR ?= ../build/c-stream
# the C network for both core types of the DE25-Nano's HPS
RACE_CFLAGS := -O3 -std=c11 -Wall -Wextra -Iinclude -I$(NET_C_DIR)
RACE_SRC    := src/nnrace.c $(NET_C_DIR)/net.c

# The search network: with a net.c whose buffers are FIXFOLD_STATE (fixfold after 0.2.0.0) the
# windows run on all cores (OpenMP, thread-local buffers); an older net.c runs on one thread.
SEARCH_C_DIR ?= ../build/c-search
SEARCH_MT    := $(shell grep -qs FIXFOLD_STATE $(SEARCH_C_DIR)/net.c && echo 1)
SEARCH_CFLAGS := -O3 -std=c11 -Wall -Wextra -Wpedantic -D_POSIX_C_SOURCE=200809L -Iinclude -I$(SEARCH_C_DIR) \
                 $(if $(SEARCH_MT),-fopenmp -DSEARCH_NET_THREAD_SAFE '-DFIXFOLD_STATE=static _Thread_local')
SEARCH_SRC   := src/search.c $(SEARCH_C_DIR)/net.c
SEARCH_DEPS  := $(SEARCH_SRC) $(SEARCH_C_DIR)/net.h include/search.h

.PHONY: all target mock test clean race search search-arm

all: target

target: $(BUILD)/nnfpga $(BUILD)/nncore

mock: $(BUILD)/nnfpga-mock $(BUILD)/nncore-mock

# Static linking avoids glibc version mismatches with the board's root fs.
$(BUILD)/nnfpga: $(COMMON_SRC) src/hal_devmem.c $(HDRS) | $(BUILD)
	$(CROSS_COMPILE)gcc $(CFLAGS) -static -o $@ $(COMMON_SRC) src/hal_devmem.c $(LDLIBS)

$(BUILD)/nnfpga-mock: $(COMMON_SRC) src/hal_mock.c $(HDRS) | $(BUILD)
	$(CC) $(CFLAGS) -g -o $@ $(COMMON_SRC) src/hal_mock.c $(LDLIBS)

$(BUILD)/nncore: src/nncore.c src/hal_devmem.c $(HDRS) | $(BUILD)
	$(CROSS_COMPILE)gcc $(CFLAGS) -static -o $@ src/nncore.c src/hal_devmem.c $(LDLIBS)

$(BUILD)/nncore-mock: src/nncore.c src/hal_mock_core.c $(HDRS) | $(BUILD)
	$(CC) $(CFLAGS) -g -o $@ src/nncore.c src/hal_mock_core.c $(LDLIBS)

race: $(BUILD)/nnrace $(BUILD)/nnrace-mock

$(BUILD)/nnrace: $(RACE_SRC) $(NET_C_DIR)/net.h src/hal_devmem.c $(HDRS) | $(BUILD)
	$(CROSS_COMPILE)gcc $(RACE_CFLAGS) -mcpu=cortex-a76.cortex-a55 -static -pthread -o $@ $(RACE_SRC) src/hal_devmem.c -lm

$(BUILD)/nnrace-mock: $(RACE_SRC) $(NET_C_DIR)/net.h src/hal_mock_core.c $(HDRS) | $(BUILD)
	$(CC) $(RACE_CFLAGS) -O2 -g -pthread -o $@ $(RACE_SRC) src/hal_mock_core.c -lm

search: $(BUILD)/search_cli $(BUILD)/libsearch.so
	@$(if $(SEARCH_MT),true,echo "search: $(SEARCH_C_DIR)/net.c has static buffers (fixfold <= 0.2.0.0): one thread")

$(BUILD)/search_cli: src/search_cli.c $(SEARCH_DEPS) | $(BUILD)
	$(CC) $(SEARCH_CFLAGS) -o $@ src/search_cli.c $(SEARCH_SRC)

$(BUILD)/libsearch.so: $(SEARCH_DEPS) | $(BUILD)
	$(CC) $(SEARCH_CFLAGS) -fPIC -shared -o $@ $(SEARCH_SRC)

search-arm: $(BUILD)/search_cli-aarch64

$(BUILD)/search_cli-aarch64: src/search_cli.c $(SEARCH_DEPS) | $(BUILD)
	$(CROSS_COMPILE)gcc $(SEARCH_CFLAGS) -mcpu=cortex-a76.cortex-a55 -static -o $@ src/search_cli.c $(SEARCH_SRC)

test: mock
	./tests/run_tests.sh $(BUILD)/nnfpga-mock
	./tests/run_nncore_tests.sh $(BUILD)/nncore-mock

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)
