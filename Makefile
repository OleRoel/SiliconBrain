# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# End-to-end flow: train (Haskell + DuckDB) -> Clash -> VHDL -> Quartus
# bitstream -> program the DE25-Nano -> run on the HPS via shared memory.
#
#   make train                 train MNIST (default) and generate nn/generated/NNCore.hs
#   make train DATASET=switch  the four-switch POC instead
#   make generate LANES=16     regenerate the core from nn/generated/network.qnet
#                              (no retraining) with another number of MAC lanes
#   make onnx                  import ONNX (default nn/generated/network.onnx, the adopted network)
#                              -> build/onnx/ (ONNX_OUT=nn/generated to adopt it); Q8.8
#   make onnx-test             ONNX importer checks: round trip of nn/generated, operator variants
#   make vhdl                  Clash -> build/vhdl/NNCore.topEntity/*.vhdl
#   make sim                   cycle-accurate Clash simulation vs. golden vectors
#
# CORE=stream (default CORE=engine): nn_core from fixfold (from Hackage through nn/, or a checkout
# at FIXFOLD)
# instead of NN.Engine: the network of ONNX (default nn/cnn/network.onnx, the camera-trained CNN; the
# engine cannot run a CNN) as a streaming pipeline behind the same register
# map, generated into nn/generated-stream/ (STREAM_ARGS, e.g. "--in-beat 4 --simd 4,1"), with
# its own golden.txt (same vectors, its cycles). vhdl, sim, check-core, bitstream (into
# build/ghrd-stream), timing, program, flash and deploy (with the stream golden.txt) follow
# CORE; the engine's nn/generated/, build/ghrd/ and the ASIC flow are not touched.
#   make stream                regenerate nn/generated-stream/ (also done on demand)
#   make check-core            quick Quartus synth/fit/timing of the core alone
#   make bitstream             GHRD + nn_core + camera with HDMI preview (cam_0, hdmi_pll)
#                              -> build/ghrd/output_files/golden_top_hps.sof
#                              (WITH_CAM=0: without the camera block; CLK_MHZ, default 100:
#                              clock of nn_core and the camera block, check 'make timing')
#   make timing                worst setup/hold slack of the bitstream build (nn_core vs. GHRD)
#   make sw                    cross-compile sw/build/nncore for the HPS
#   make program               JTAG-program the board (lost on power-cycle)
#   make flash                 write the image to QSPI flash (persistent)
#   make deploy                copy nncore + golden vectors, run selftest on the board
#                              (BOARD=user@host, default terasic@192.168.1.100)
#   make race                  nnrace: the network as fixfold C on the ARM cores against nn_core
#                              (C from ONNX into build/c-stream; sw/build/nnrace)
#   make race-run              copy nnrace to the board, measure per core and the FPGA
#                              (RACE_ARGS, e.g. "-n 1000"; RACE_ARGS=--live for the race view)
#   make autostart             start live camera classification at every boot of the board
#                              (systemd nncore-camfeed.service; quartus/autostart.sh --off removes it)
#   make flatfield-get         copy the board's flat-field calibration to quartus/board/flatfield.txt
#   make all                   train vhdl sim bitstream sw
#   make cam-sim               simulate the camera blocks (hw/cam): bring-up test, the pixel
#                              pipeline + nn_core bit-exact against golden.txt, the HDMI
#                              preview pixel-exact (SIM=ghdl: GHDL instead of Questa)
#   make check-cam             quick Quartus synth/fit/timing of the camera block alone
#   make cam-bitstream         standalone camera test -> build/cam_test/output_files/cam_test.sof
#   make cam-program           JTAG-program the camera test (replaces the HPS image until reprogrammed)
#
# ASIC flow (sky130A, LibreLane container via podman; see hw/asic/):
#   make asic-verilog          core with ASIC_LANES (default 8) lanes, ASIC_WBITS (default 8)
#                              bit weights -> build/asic/verilog<N>/
#   make asic-sim              RTL sim of the SPI top vs. golden vectors (Icarus)
#   make asic                  LibreLane RTL-to-GDS -> hw/asic/runs/lanes<N>/final/gds/
#   make asic-gls              gate-level sim of the final netlist (ASIC_GLS_VECTORS, default 3)
#   make asic-render           PNG of the GDS of run ASIC_TAG (hw/asic/render_gds.py; RENDER_STYLE,
#                              RENDER_BOX=x1,y1,x2,y2 in um, RENDER_SIZE=WxH, RENDER_OUT)
#   make asic-render3d         3D render (Blender on the host) of RENDER_BOX of the run's GDS
#   make asic-view             open the GDS of run ASIC_TAG in KLayout (from the LibreLane
#                              container, on $DISPLAY; ASIC_GDS=<file> for another GDS)

# Machine settings (GHRD = path to Terasic's DE25-Nano GHRD, ...) in an optional, git-ignored local.mk
-include local.mk

DATASET    ?= mnist
TRAIN_ARGS ?=
BOARD      ?= terasic@192.168.1.100
SIM_VECTORS ?= 1000
LANES      ?= 64
WITH_CAM   ?= 1
CORE        ?= engine
# The adopted networks: the engine's MLP, and for CORE=stream fixfold's CNN
ifeq ($(CORE),stream)
ONNX       ?= nn/cnn/network.onnx
else
ONNX       ?= nn/generated/network.onnx
endif
ONNX_OUT   ?= build/onnx
ONNX_ARGS  ?= --frac 8

# fixfold: by default from Hackage, the versions nn/silicon-brain.cabal allows (exe clash builds the
# generator as a build tool and has the blocks, fixfold-blocks, as a dependency). FIXFOLD=DIR
# (e.g. ../fixfold in local.mk): a checkout of fixfold instead, its generator and clash/src.
FIXFOLD  ?=
STREAM_DIR  := nn/generated-stream
# Folds of the adopted CNN: 9 / 8 / 1 inputs per cycle in conv 1 / conv 2 / dense (210 MACs,
# 1,220 cycles = 12.2 us instead of 107 us with simd 1); other networks get fixfold's defaults
ifeq ($(ONNX),nn/cnn/network.onnx)
STREAM_ARGS ?= --simd 9,8,1
# what that core is on the board (fixfold-check compares; other networks: not compared)
ADOPTED_HASH   = 0x99f60646
ADOPTED_CYCLES = 1223
else
STREAM_ARGS ?=
endif
# input vectors of the core's golden file: NETWORK_golden.txt next to the network (8-bit networks need
# their own), else the engine's
STREAM_GOLDEN ?= $(or $(wildcard $(ONNX:.onnx=_golden.txt)),nn/generated/golden.txt)
STREAM_VHDL := build/vhdl-stream/NNCore.topEntity

ifeq ($(CORE),stream)
VHDL_DIR := $(STREAM_VHDL)
GHRD_DIR := build/ghrd-stream
GOLDEN   := $(STREAM_DIR)/golden.txt
QNET     := $(STREAM_DIR)/network.qnet
else ifeq ($(CORE),engine)
VHDL_DIR := build/vhdl/NNCore.topEntity
GHRD_DIR := build/ghrd
GOLDEN   := nn/generated/golden.txt
QNET     := nn/generated/network.qnet
else
$(error CORE must be engine or stream, not '$(CORE)')
endif
CLASH     = cd nn && cabal exec -v0 -- "$$(cabal list-bin -v0 exe:clash)"
# The extension set Clash enables by default (as the clash-sim test-suite), for ghc on Clash code
CLASH_EXTS = BinaryLiterals ConstraintKinds DataKinds DeriveAnyClass DeriveGeneric \
             DeriveLift FlexibleContexts KindSignatures NoStarIsType ScopedTypeVariables \
             TemplateHaskell TupleSections TypeApplications TypeFamilies TypeOperators
# The blocks' source for the VHDL build and the simulation: FIXFOLD's clash/src, or the
# fixfold-blocks version of nn/'s plan, fetched into BLOCKS_DIR (nn/tests/fixfold.sh)
BLOCKS_DIR  := build/fixfold-blocks
ifneq ($(FIXFOLD),)
STREAM_SRC  = $(abspath $(FIXFOLD))/clash/src
BLOCKS_DEPS = $(wildcard $(STREAM_SRC)/Blocks/*.hs)
else
STREAM_SRC  = $(abspath $(BLOCKS_DIR))/src
BLOCKS_DEPS = $(BLOCKS_DIR)/.version
endif

.PHONY: race race-run search-c search-c-test
.PHONY: all train generate onnx onnx-test vhdl stream fixfold-check FORCE asic-verilog asic-sim asic-core asic asic-gls asic-view asic-render asic-render3d sim check-core bitstream timing sw program flash autostart flatfield-get deploy test clean \
        cam-sim check-cam cam-bitstream cam-program cam-cards cam-hitrate cam-ipad-server cam-ipad-demo cam-record

all: train vhdl sim bitstream sw

train:
	cd nn && cabal run -v0 nn-train -- $(DATASET) $(TRAIN_ARGS) --lanes $(LANES) --out generated

generate:
	cd nn && cabal run -v0 nn-train -- generate --lanes $(LANES) --out generated

onnx:
	cd nn && cabal run -v0 nn-train -- onnx $(abspath $(ONNX)) $(ONNX_ARGS) --lanes $(LANES) --out $(abspath $(ONNX_OUT))

onnx-test:
	nn/tests/onnx_import.sh

vhdl: $(VHDL_DIR)/nn_core.vhdl

# ---- CORE=stream: fixfold's generated network behind the nn_core register map ----
# (regenerated when ONNX or STREAM_ARGS change, or with `make stream`)
$(STREAM_DIR)/.args: FORCE
	@mkdir -p $(STREAM_DIR)
	@echo '$(ONNX) $(STREAM_ARGS)' | cmp -s - $@ || echo '$(ONNX) $(STREAM_ARGS)' > $@

$(STREAM_DIR)/NNCore.hs: $(STREAM_DIR)/.args $(ONNX) $(STREAM_GOLDEN)
	FIXFOLD=$(FIXFOLD) nn/tests/fixfold.sh generate $(abspath $(ONNX)) --out $(abspath $(STREAM_DIR)) \
	  --top nncore --qnet --golden $(abspath $(STREAM_GOLDEN)) $(STREAM_ARGS)
	FIXFOLD=$(FIXFOLD) nn/tests/fixfold.sh --describe > $(STREAM_DIR)/fixfold.version

stream:
	rm -f $(STREAM_DIR)/.args
	$(MAKE) $(STREAM_DIR)/NNCore.hs

# fixfold (its docs/formats.md) against this project's references: hash, CYCLES, the C mock
# core, and the same core as nn/generated-stream (nn/tests/fixfold_check.sh)
fixfold-check:
	FIXFOLD=$(FIXFOLD) ONNX=$(ONNX) STREAM_ARGS="$(STREAM_ARGS)" STREAM_GOLDEN=$(STREAM_GOLDEN) \
	  ADOPTED_HASH=$(ADOPTED_HASH) ADOPTED_CYCLES=$(ADOPTED_CYCLES) nn/tests/fixfold_check.sh

$(BLOCKS_DIR)/.version: nn/silicon-brain.cabal nn/cabal.project
	FIXFOLD= nn/tests/fixfold.sh --get-blocks $(BLOCKS_DIR)
	@touch $@

$(STREAM_VHDL)/nn_core.vhdl: $(STREAM_DIR)/NNCore.hs $(BLOCKS_DEPS)
	cd nn && cabal build -v0 exe:clash
	rm -rf $(STREAM_VHDL)
	$(CLASH) --vhdl -package array -i$(STREAM_SRC) -igenerated-stream generated-stream/NNCore.hs -fclash-hdldir ../build/vhdl-stream

FORCE:

ENGINE_VHDL := build/vhdl/NNCore.topEntity

$(ENGINE_VHDL)/nn_core.vhdl: nn/generated/NNCore.hs nn/clash/NN/Engine.hs $(wildcard nn/generated/NNCore.weights)
	cd nn && cabal build -v0 exe:clash
	rm -rf $(ENGINE_VHDL)
	$(CLASH) --vhdl -iclash -igenerated generated/NNCore.hs -fclash-hdldir ../build/vhdl

# ASIC flow (sky130A, LibreLane in a podman container). The core is regenerated
# from nn/generated/network.qnet with ASIC_LANES lanes into build/asic/gen<N>w<B>,
# so nn/generated (the FPGA build) is never touched. With ASIC_WBITS < 16 the
# weights are requantized to that width there (own network.qnet, hash, golden).
ASIC_LANES ?= 8
# 4 bit: the 8- and 16-bit weight ROMs do not route on the 2.8 mm die (docs/design.md).
ASIC_WBITS ?= 4
# Two-stage weight ROM with 2^ASIC_ROMSPLIT rows (0: one ROM). The ROM is
# synthesised as logic; one deep address decode fails timing at the ss corner.
ASIC_ROMSPLIT ?= 8
ASIC_VECTORS ?= 23
ASIC_DIR  := build/asic
# (lanes, weight width and ROM split in the directory names, e.g. gen8w4r8)
ASIC_SFX  := $(ASIC_LANES)w$(ASIC_WBITS)$(if $(filter-out 0,$(ASIC_ROMSPLIT)),r$(ASIC_ROMSPLIT))
ASIC_GEN  := $(ASIC_DIR)/gen$(ASIC_SFX)
ASIC_CORE := $(ASIC_DIR)/verilog$(ASIC_SFX)/NNCore.topEntity/nn_core.v
# The core is generated with --sram-banks: its input banks (module nn_in_bank)
# are replaced by hw/asic/rtl/sb_in_bank_sram.v, one OpenRAM macro per bank.
# With ASIC_ROMSPLIT > 0 the weight ROM's column address registers (module
# nn_rom_areg) come from hw/asic/rtl/sb_rom_areg.v (parameter W = ASIC_ROMSPLIT,
# default 8; change the default there if ASIC_ROMSPLIT changes).
SRAM_MODEL = $(PDK_PATH)/libs.ref/sky130_sram_macros/verilog/sky130_sram_2kbyte_1rw1r_32x512_8.v
# Simulation copy of the OpenRAM model: iverilog needs `mem` declared before
# its first use, and VERBOSE=0 silences the per-access $display.
SRAM_V     = $(ASIC_DIR)/sram_model.v
# All modules of the core (Clash puts the body next to nn_core.v) in one file;
# hw/asic/config.json reads it from this fixed path.
ASIC_CORE_V := $(ASIC_DIR)/nn_core.v
ASIC_RTL  := hw/asic/rtl/sb_asic_top.v hw/asic/rtl/sb_spi_avmm.v $(ASIC_CORE_V) hw/asic/rtl/sb_in_bank_sram.v \
             hw/asic/rtl/sb_rom_areg.v
LL_IMAGE  ?= ghcr.io/librelane/librelane:3.0.17
PDK_ROOT  ?= $(HOME)/.ciel
# sky130A itself (ciel's enabled link, else the unpacked version directory)
PDK_PATH  ?= $(firstword $(wildcard $(PDK_ROOT)/sky130A $(PDK_ROOT)/ciel/sky130/versions/*/sky130A))
LL_RUN     = mkdir -p $(PDK_ROOT) && podman run --rm --security-opt label=disable \
             -v $(CURDIR):$(CURDIR) -v $(PDK_ROOT):$(PDK_ROOT) -w $(CURDIR) \
             -e PDK_ROOT=$(PDK_ROOT) -e ASIC_LANES=$(ASIC_LANES) $(LL_IMAGE)

asic-verilog: $(ASIC_CORE)

$(ASIC_GEN)/NNCore.hs: nn/generated/network.qnet nn/train/NN/CodeGen.hs nn/train/NN/Fixed.hs nn/app/Train.hs
	mkdir -p $(ASIC_GEN)
	cp nn/generated/network.qnet $(ASIC_GEN)/
	cd nn && cabal run -v0 nn-train -- generate --lanes $(ASIC_LANES) --sram-banks \
	  $(if $(filter-out 16,$(ASIC_WBITS)),--weight-bits $(ASIC_WBITS) --requant) --rom-split $(ASIC_ROMSPLIT) \
	  --out ../$(ASIC_GEN)

$(ASIC_CORE): $(ASIC_GEN)/NNCore.hs nn/clash/NN/Engine.hs
	cd nn && cabal build -v0 exe:clash
	rm -rf $(dir $(ASIC_CORE))
	$(CLASH) --verilog -iclash -i../$(ASIC_GEN) ../$(ASIC_GEN)/NNCore.hs -fclash-hdldir ../$(ASIC_DIR)/verilog$(ASIC_SFX)

$(SRAM_V): $(SRAM_MODEL)
	mkdir -p $(ASIC_DIR)
	sed -e '/^reg \[DATA_WIDTH-1:0\] *mem \[/d' \
	    -e 's/^  reg  csb0_reg;/  reg [DATA_WIDTH-1:0] mem [0:RAM_DEPTH-1];\n&/' \
	    -e 's/VERBOSE = 1/VERBOSE = 0/' $< > $@

$(ASIC_GEN)/golden.hex: $(ASIC_GEN)/NNCore.hs hw/asic/tb/golden2hex.py
	python3 -I hw/asic/tb/golden2hex.py $(ASIC_GEN)/golden.txt $@

# (SRAM_V comes after sb_in_bank_sram.v so that it inherits its 1 ns timescale)
asic-sim: asic-core $(ASIC_GEN)/golden.hex $(SRAM_V)
	$(LL_RUN) sh -c 'iverilog -g2005 -o $(ASIC_DIR)/rtl.vvp $(ASIC_RTL) $(SRAM_V) hw/asic/tb/sb_asic_tb.v && \
	  vvp -n $(ASIC_DIR)/rtl.vvp +golden=$(ASIC_GEN)/golden.hex +vectors=$(ASIC_VECTORS)'

# (rewritten only if it changed, so LibreLane runs are not invalidated needlessly)
asic-core: $(ASIC_CORE)
	cat $(dir $(ASIC_CORE))*.v > $(ASIC_CORE_V).tmp
	cmp -s $(ASIC_CORE_V).tmp $(ASIC_CORE_V) && rm $(ASIC_CORE_V).tmp || mv $(ASIC_CORE_V).tmp $(ASIC_CORE_V)

# Full RTL-to-GDS run -> hw/asic/runs/<ASIC_TAG>/final/gds/sb_asic_top.gds
# (ASIC_TO=<step id> stops early, e.g. ASIC_TO=Yosys.Synthesis for an area estimate;
#  ASIC_FROM=<step id> ASIC_STATE=<earlier step>/state_out.json resumes into a new tag)
ASIC_TAG   ?= lanes$(ASIC_LANES)
ASIC_TO    ?=
ASIC_FROM  ?=
ASIC_STATE ?=
ASIC_CONFIG ?= hw/asic/config.json
asic: asic-core
	$(LL_RUN) librelane --pdk-root $(PDK_ROOT) --run-tag $(ASIC_TAG) --overwrite \
	  $(if $(ASIC_TO),--to $(ASIC_TO)) $(if $(ASIC_FROM),--from $(ASIC_FROM)) \
	  $(if $(ASIC_STATE),--with-initial-state $(ASIC_STATE)) $(ASIC_CONFIG)

# Gate-level sim of the final netlist of run ASIC_TAG (functional cell models, no SDF)
ASIC_GLS_VECTORS ?= 3
ASIC_NL  = hw/asic/runs/$(ASIC_TAG)/final/nl/sb_asic_top.nl.v
SC_HD    = $(PDK_PATH)/libs.ref/sky130_fd_sc_hd/verilog
asic-gls: $(ASIC_GEN)/golden.hex $(SRAM_V)
	$(LL_RUN) sh -c 'iverilog -g2005 -DFUNCTIONAL -DUNIT_DELAY=\#1 -o $(ASIC_DIR)/gls.vvp \
	  $(SC_HD)/primitives.v $(SC_HD)/sky130_fd_sc_hd.v $(SRAM_V) $(ASIC_NL) hw/asic/tb/sb_asic_tb.v && \
	  vvp -n $(ASIC_DIR)/gls.vvp +golden=$(ASIC_GEN)/golden.hex +vectors=$(ASIC_GLS_VECTORS)'

# KLayout GUI on the GDS of run ASIC_TAG, with the sky130 layer colours. Default GDS:
# final/gds (after signoff), else the newest KLayout streamout step of the run.
# KLayout runs in the LibreLane container and draws on the host's X server
# ($DISPLAY, XWayland works; if it cannot open the display: xhost +local:).
ASIC_RUN_DIR = hw/asic/runs/$(ASIC_TAG)
ASIC_GDS ?= $(firstword $(wildcard $(ASIC_RUN_DIR)/final/gds/sb_asic_top.klayout.gds \
              $(ASIC_RUN_DIR)/final/gds/sb_asic_top.gds) \
              $(lastword $(sort $(wildcard $(ASIC_RUN_DIR)/*-klayout-streamout/sb_asic_top.klayout.gds))))
asic-view:
	@test -n "$(ASIC_GDS)" || { echo "no GDS in $(ASIC_RUN_DIR) (set ASIC_TAG or ASIC_GDS)"; exit 1; }
	@echo "KLayout: $(ASIC_GDS)"
	podman run --rm --security-opt label=disable \
	  -e DISPLAY=$$DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix \
	  $$( [ -n "$$XAUTHORITY" ] && echo "-e XAUTHORITY=/tmp/xauth -v $$XAUTHORITY:/tmp/xauth:ro" ) \
	  -v $(CURDIR):$(CURDIR) -v $(PDK_ROOT):$(PDK_ROOT) -w $(CURDIR) $(LL_IMAGE) \
	  klayout -l $(PDK_PATH)/libs.tech/klayout/tech/sky130A.lyp $(ASIC_GDS)

# Presentation render of the same GDS (KLayout batch mode, no display needed).
# RENDER_STYLE=overview (routing only, default) or closeup (all layers).
RENDER_STYLE ?= overview
RENDER_SIZE  ?= 2400x2400
RENDER_BOX   ?=
RENDER_OUT   ?= build/asic/render/$(ASIC_TAG)_$(RENDER_STYLE).png
asic-render:
	@test -n "$(ASIC_GDS)" || { echo "no GDS in $(ASIC_RUN_DIR) (set ASIC_TAG or ASIC_GDS)"; exit 1; }
	mkdir -p $(dir $(RENDER_OUT))
	$(LL_RUN) klayout -b -r hw/asic/render_gds.py -rd gds=$(ASIC_GDS) -rd out=$(RENDER_OUT) \
	  -rd style=$(RENDER_STYLE) -rd size=$(RENDER_SIZE) $(if $(RENDER_BOX),-rd box=$(RENDER_BOX))

# 3D render of a small crop (RENDER_BOX, ~30 x 30 um) with Blender/Cycles on the host:
# hw/asic/gds3d_export.py (KLayout, container) -> JSON -> hw/asic/gds3d_blender.py.
# RENDER3D_ZSCALE exaggerates the height, RENDER3D_TOP is the highest layer drawn,
# RENDER3D_DEVICE=HIP (default) renders on the AMD GPU via rocm-hip, CPU on the processor.
RENDER3D_SAMPLES ?= 128
RENDER3D_ZSCALE  ?= 2.5
RENDER3D_TOP     ?= met3
RENDER3D_DEVICE  ?= HIP
RENDER3D_OUT     ?= build/asic/render/$(ASIC_TAG)_3d.png
asic-render3d:
	@test -n "$(ASIC_GDS)" || { echo "no GDS in $(ASIC_RUN_DIR) (set ASIC_TAG or ASIC_GDS)"; exit 1; }
	@test -n "$(RENDER_BOX)" || { echo "set RENDER_BOX=x1,y1,x2,y2 (um, ~30 um square)"; exit 1; }
	mkdir -p $(dir $(RENDER3D_OUT))
	$(LL_RUN) klayout -b -r hw/asic/gds3d_export.py -rd gds=$(ASIC_GDS) -rd box=$(RENDER_BOX) \
	  -rd out=$(RENDER3D_OUT:.png=.json)
	RENDER3D_DEVICE=$(RENDER3D_DEVICE) blender -b -P hw/asic/gds3d_blender.py -- $(RENDER3D_OUT:.png=.json) $(RENDER3D_OUT) $(RENDER_SIZE) \
	  $(RENDER3D_SAMPLES) $(RENDER3D_ZSCALE) $(RENDER3D_TOP)

ifeq ($(CORE),stream)
# ClashSim (unchanged) against the stream core; ghc directly, since NNCore.hs is not part of
# the cabal package (the blocks: from source, STREAM_SRC)
sim: $(STREAM_DIR)/NNCore.hs $(BLOCKS_DEPS)
	mkdir -p build/sim-stream
	cd nn && cabal exec -v0 -- ghc -O1 $(addprefix -X,$(CLASH_EXTS)) -package array \
	  -itests -iclash -igenerated-stream -i$(STREAM_SRC) -outputdir ../build/sim-stream/obj \
	  -o ../build/sim-stream/clash-sim tests/ClashSim.hs
	cd nn && NN_SIM_VECTORS=$(SIM_VECTORS) NN_SIM_GOLDEN=generated-stream/golden.txt ../build/sim-stream/clash-sim
else
sim:
	cd nn && NN_SIM_VECTORS=$(SIM_VECTORS) cabal test -v0 clash-sim --test-show-details=direct
endif

check-core: vhdl
	./quartus/check_core.sh $(VHDL_DIR)

CLK_MHZ ?= 100
# cam_nn's number format: Q1.7 for an 8-bit search network (STREAM_ARGS with --bits 8 --frac 7)
CAM_FRAC ?= $(if $(findstring --bits 8 --frac 7,$(STREAM_ARGS)),7,8)
bitstream: vhdl
	CAM_FRAC=$(CAM_FRAC) WITH_CAM=$(WITH_CAM) CLK_MHZ=$(CLK_MHZ) GHRD="$(GHRD)" GHRD_OUT=$(abspath $(GHRD_DIR)) ./quartus/build_ghrd.sh $(VHDL_DIR)

timing:
	cd $(GHRD_DIR) && quartus_sta -t ../../quartus/timing_report.tcl

sw:
	$(MAKE) -C sw target

program:
	./quartus/program.sh $(GHRD_DIR)/output_files/golden_top_hps.sof

flash:
	./quartus/flash.sh $(GHRD_DIR)/output_files/golden_top_hps.sof

# boot-time start of live camera classification on the board (with the image in flash: no laptop needed)
autostart:
	./quartus/autostart.sh $(BOARD)

# the board's flat-field calibration (nncore cam flatfield calibrate flatfield.txt) into the repo;
# autostart puts it back on a board that has none
flatfield-get:
	scp $(BOARD):/home/terasic/nncore/flatfield.txt quartus/board/flatfield.txt

deploy: sw
	GOLDEN=$(abspath $(GOLDEN)) QNET=$(abspath $(QNET)) ./quartus/deploy.sh $(BOARD)

# fixfold's C target of the same ONNX as the core: the ARM side of nnrace
RACE_C_DIR := build/c-stream
$(RACE_C_DIR)/net.c: $(STREAM_DIR)/.args $(ONNX)
	@mkdir -p $(RACE_C_DIR)
	FIXFOLD=$(FIXFOLD) nn/tests/fixfold.sh c $(abspath $(ONNX)) --out $(abspath $(RACE_C_DIR))

race: $(RACE_C_DIR)/net.c
	$(MAKE) -C sw race NET_C_DIR=$(abspath $(RACE_C_DIR))

# The whole-image digit search in C (sw/src/search.c) with fixfold's C target of the search
# network: native search_cli + libsearch.so (sw/webcam), search-c-test against hw_model.py on
# the real grabs. fixfold >= 0.2.1 (FIXFOLD_STATE): the windows on all cores.
SEARCH_ONNX  ?= pytorch/search/runs/realdct8_sep.onnx
SEARCH_C_DIR := build/c-search
$(SEARCH_C_DIR)/net.c: $(SEARCH_ONNX) FORCE
	@mkdir -p $(SEARCH_C_DIR)
	FIXFOLD=$(FIXFOLD) nn/tests/fixfold.sh c $(abspath $(SEARCH_ONNX)) --out $(abspath $(SEARCH_C_DIR)) > $(SEARCH_C_DIR)/fixfold.log
	@grep -h "network hash" $(SEARCH_C_DIR)/fixfold.log

search-c: $(SEARCH_C_DIR)/net.c
	$(MAKE) -C sw search SEARCH_C_DIR=$(abspath $(SEARCH_C_DIR))

search-c-test: search-c
	cd pytorch && uv run --no-sync python ../sw/webcam/check_c.py search/runs/realdct8.pt

# nncore's deploy copies mnist_test.csv there; the camera feed owns nn_core, so it is stopped
# (make deploy, or a reboot with make autostart, turns it on again)
RACE_ARGS ?=
race-run: race
	scp sw/build/nnrace $(BOARD):/home/terasic/nncore/
	ssh -t $(BOARD) "cd /home/terasic/nncore && { sudo ./nncore cam stop >/dev/null 2>&1 || true; } && sudo ./nnrace mnist_test.csv $(RACE_ARGS)"

test:
	$(MAKE) -C sw test

cam-sim: vhdl
	hw/cam/sim/run_sim.sh

check-cam:
	./quartus/check_cam.sh

cam-bitstream:
	./quartus/build_cam_test.sh

cam-program:
	./quartus/program.sh build/cam_test/output_files/cam_test.sof

# Centring test on the board: printable MNIST test cards with a digital
# prediction per card, then an interactive hit-rate measurement over SSH (centring off vs. on).
CAM_CARDS ?= build/cam_cards
cam-cards:
	uv run --project pytorch python hw/cam/test/make_cards.py --out $(CAM_CARDS)

# e.g. make cam-hitrate CAM_RESULTS=build/cam_cards/results_ringlight.csv HITRATE_ARGS="--thresholds 0,64"
# iPad test bench (docs/design.md): make cam-ipad-server, then e.g.
#   make cam-hitrate CAM_RESULTS=build/cam_cards/ipad.csv HITRATE_ARGS="--display ipad --mnist 1000 --thresholds 64 --modes on,soft"
CAM_RESULTS  ?= $(CAM_CARDS)/results.csv
HITRATE_ARGS ?=
IPAD_PORT    ?= 8765
cam-hitrate:
	uv run --project pytorch python hw/cam/test/cam_hitrate.py --board $(BOARD) --cards $(CAM_CARDS)/cards.csv --out $(CAM_RESULTS) $(HITRATE_ARGS)

cam-ipad-server:
	uv run --project pytorch python hw/cam/test/ipad_server.py --port $(IPAD_PORT)

# Demo for filming: random digits on the iPad at a fixed rate, no measurement (the HDMI monitor
# shows the board's answers), e.g. make cam-ipad-demo DEMO_ARGS="--rate 5 --multi 2"
DEMO_ARGS ?=
cam-ipad-demo:
	uv run --project pytorch python hw/cam/test/ipad_demo.py --ipad http://localhost:$(IPAD_PORT) $(DEMO_ARGS)

# Record the network's camera input for MNIST training images on the iPad bench
CAM_RECORD_ARGS ?=
cam-record:
	uv run --project pytorch python hw/cam/test/cam_record.py --board $(BOARD) $(CAM_RECORD_ARGS)

clean:
	rm -rf build
	$(MAKE) -C sw clean
