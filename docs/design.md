<!-- SPDX-FileCopyrightText: 2026 Ole Roel
     SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception -->
# SiliconBrain design

Why SiliconBrain is built the way it is, how the camera pipeline finds a digit, and what was
measured. How to build and run it, the register maps and the commands are in the
[README](../README.md).

## Overview

```
PyTorch (pytorch/) ──ONNX──> nn-train onnx ─┐
                                            ├─> quantize (Q8.8) ─> NN.CodeGen ─> NNCore.hs + ROMs + network.qnet + golden.txt
nn-train mnist (Haskell, DuckDB) ───────────┘                                         │ Clash (with NN.Engine)
                                                                                       v
          TRDB-D5M camera ─> cam_0 (hw/cam) ──Avalon-MM──> nn_core <──LWH2F── HPS: nncore (sw/)
                                   │                                              FPGA (Quartus GHRD)
                                   └─> HDMI preview                               ASIC (LibreLane, sky130A)

ONNX ─> fixfold ─> streaming nn_core (CORE=stream, same register map)
```

## Decisions

**One fixed engine instead of one block per layer.** `nn/clash/NN/Engine.hs` is a generic,
time-multiplexed MAC engine: N lanes (64 by default) work on N neurons of a layer at once, and a
layer table plus weight ROMs describe the network. A fully parallel 784×64 layer would need about
50,000 multipliers; the engine needs N. The generator (`NN.CodeGen`) writes only the layer table
and the ROM contents, so a new network or another lane count (`make generate LANES=N`) needs no
change to the hardware description. Networks that do not fit this shape (convolutions) are built
by [fixfold](https://github.com/OleRoel/fixfold) instead, which generates one folded block per
operator behind the same register map (`CORE=stream`).

**Fixed point, bit-exact everywhere.** Weights, activations and inputs are signed 16-bit Q8.8
(the format can be chosen per network; the camera feeder needs Q8.8). Products are accumulated
without rounding, shifted back and saturated to 16 bit. The same integer arithmetic exists in
Haskell (`NN.Fixed`), Clash (`NN.Engine`), C (`sw/include/qnet.h`, the mock core) and Python
(`pytorch/src/mnist_mlp/fixed.py`), so every result can be checked bit for bit: the Clash
simulation, the camera testbenches, the board and the ASIC gate-level simulation all compare
against the same `golden.txt`.

**A network hash ties the pieces together.** `nn-train` hashes structure, number format and
all weights. The hash is compiled into the core (register `HASH`, offset `0x00C`), written into
`network.qnet` and `golden.txt`, and `nncore` refuses a golden file or reference network whose
hash differs from the core's. A bitstream, its golden vectors and the C reference can therefore
not be mixed up.

**Shared memory with double buffering.** The core sits on the lightweight HPS-to-FPGA bridge.
Inputs and outputs are double-buffered and a `DONE_COUNT` register counts finished runs, so the
host can write the next image and read the previous result while the core computes. The camera
block is a second bus master on the same port and uses the same registers, so the HPS software
stays the same whether images come from a file or from the camera.

**Activations as one type.** `none`, `relu` and `leaky<k>` (negative x → x >> k, slope 2⁻ᵏ) are
one type in Haskell (`NN.Network.Act`), Clash (`NN.Engine.Activation`), C (`enum nnc_act`) and
Python. An unknown activation name is an error everywhere. Further operators (Sigmoid, Tanh as
tables, Conv, MaxPool) belong to fixfold; the engine keeps these three.

**ONNX import with its own decoder.** `nn-train onnx` (`nn/train/NN/Onnx.hs`) reads the protobuf
wire format itself (no protoc), follows the graph from input to output and produces the same
float network as `nn-train mnist`; quantization and code generation are shared. Operators that
the engine cannot run are rejected with the node named. `make onnx-test` checks a round trip:
`network.qnet` → ONNX (`mnist-qnet2onnx`) → import reproduces `golden.txt`, `network.qnet` and
`NNCore.hs` byte for byte.

## Camera pipeline (`hw/cam/`)

The camera block `cam_0` turns each frame of a Terasic TRDB-D5M (Micron MT9P001, 12-bit Bayer)
into a 28×28 network input in the fabric, writes it into the core's free input buffer and starts
the core. The HPS only reads results.

1. **Sensor** (`d5m_i2c_config`): 640×480 from the full 2560×1920 array, columns binned 4×, rows
   binned 2× and skipped 4× (register `0x22 = 0x0013`), gain 2.125×, exposure 480 rows, rows and
   columns mirrored. `PIXCLK` 75 MHz from the sensor's PLL (25 MHz `XCLKIN` / 2 · 24 / 4;
   with a 120 MHz system clock 20 / 2 · 30 / 4).
2. **Block sums** (`d5m_gray28`, `PIXCLK` domain): the centre 448×448 pixels as 28×28 sums of
   16×16 blocks, accumulated while the pixels arrive, with the frame's minimum and maximum; handed
   to the 100 MHz domain through a two-bank dual-clock RAM.
3. **Feeder** (`cam_nn_feeder`, 100 MHz, Avalon-MM master), in this order, each step switchable
   by a control bit:
   - **Flat field** (`FLAT`): one gain per block (Q3.13), calibrated on a white page
     (`FLAT_CAL`), corrects lens vignetting and uneven light before anything else.
   - **Stretch:** invert and stretch the frame's (corrected) range to 0…255, with a minimum
     range so that an empty page stays white instead of amplified noise.
   - **Threshold** (`THRESHOLD`, 64 in use): values below it become 0, so a grey background does
     not count as ink.
   - **Scaling** (`SCALE`): the bounding box of the ink is scaled so that its longer side is 20
     pixels (integer area averaging, at most 3×3 source pixels per output pixel), as MNIST digits
     are.
   - **Centring** (`CENTER`): the centre of mass is moved to (14, 14), as in MNIST, with
     `dx = 14 − round(Σx·v / Σv)`.
   - **Several digits** (`MULTI`): the ink is split at empty columns into up to four segments,
     each scaled, centred and classified on its own.
   - **Input ROM:** `v / 252.45 + 0.01` in Q8.8, computed in exact integers, then 392 packed
     writes and START.
   - **Flags:** *no digit* (no ink, a bounding box under 6 pixels, or a frame contrast under
     1024 of 4095) and *unsure* (the best score less than `MIN_MARGIN`, 2.5, ahead of the second).
4. **HDMI preview** (`d5m_preview_buf`, `hdmi_preview`, `adv7513_config`): a 320×240 frame
   buffer, 640×480 at 60 Hz through the ADV7513, showing the camera image (flat-field corrected),
   the network's window, its 28×28 input, the digit (a dash for no digit, "?" for unsure) and the
   scores. No HPS software is needed for it.

**Frame rate.** The row time of the MT9P001 is `2 · max(320 + HBmin, 486 + 346 · row_bin)`
pixel clocks with `HBmin = 346 · (row_bin + 1) + 64 + 40 / (col_bin + 1)` (data sheet). With rows
binned 4× a frame took 72 ms (13.9 fps); binning rows 2× gave 22.7 fps and the same accuracy,
while skipping rows without binning (33.4 fps) lets thin strokes of small digits alias and costs
two points (all at a `PIXCLK` of 25 MHz). Processing one window is not the limit: the feeder needs
about 0.3 ms per frame and the core 9.3 µs (MLP) or 12.2 µs (CNN).

The sensor's PLL raises `PIXCLK` to 75 MHz: 68 fps (50 MHz and 45 fps until 2026-12-18). At run time 25, 37.5 and 50 MHz were compared
on one sheet (`hw/cam/test/cam_pixclk.py`, 100 searches each): no outlier pixels, the same noise
and the same digits at every clock, with the ring light making up for the shorter row (43.4 µs
instead of 86.9) by more exposure rows alone. In dim light the longest exposure at the full frame
rate is half of that at 25 MHz. On 2026-12-18 75 MHz was compared with 50 MHz the same way: 68.3 fps,
no outlier pixels in 8 frames, 19 of 19 digits and no false alarm in 100 searches, every frame searched;
with at most 480 exposure rows (29.0 µs each) the gain went from 1.625× to 2.125×, and the noise from
0.24 to 0.30 %. The whole-image search (`hw/cam/rtl/cam_search.vhd`) keeps up: 9.1 ms
for a full sheet of 2607 windows at a system clock of 120 MHz, against 14.7 ms per frame; with the
network in 8 bits and four pixels per cycle, 5.6 ms for 2465 windows (2026-12-18). In 60 s on
the board at 50 MHz, 2746 frames arrived and 2745 searches ended (2026-12-17). Until then it took 24.7 ms and the sensor ran at 37.5 MHz;
the core's two-pixel input, the search's second output buffer and its wider read of the image
pyramid (eight blocks per cycle), the faster system clock and overlapping windows made the difference
(`pytorch/search/README.md`).

**Why scaling, not only centring.** With printed test cards, centring alone left small digits
behind (6 of 10 at 70 % size). Scaling the bounding box to 20 pixels, first on the CPU
(`sw/include/cam_scale.h`, `nncore cam watch --soft-scale`) and then in the fabric with the same
integer arithmetic, made the size almost irrelevant: 94.5–96.2 % in every size bucket on the
iPad bench, against 74.5 % for the smallest digits with centring alone. The 28×28 block grid was
enough; no finer grid was needed.

**Verification.** `make cam-sim` runs `cam_nn` with the real Clash `nn_core` behind a bus model
(random wait states, read latency, a protocol checker): frames bit-exact against `golden.txt`,
centring, scaling (against a VHDL port of `cam_scale.h`), threshold, flat field, the flags and
several digits; the HDMI testbench checks the ADV7513 setup, the video timing and two screens
pixel by pixel. The C mock core (`sw/src/hal_mock_core.c`) models the same pipeline for
`make test`.

## Test bench with an iPad (`hw/cam/test/`)

Printed cards need someone to change them. `ipad_server.py` shows MNIST test digits on an iPad
under the camera instead (a web page with a small JSON API; the page reports when an image is on
screen), and `cam_hitrate.py --display ipad` drives it: for each image it sets the image, waits
until it is shown, and measures five camera frames over SSH. `make_cards.py` models the camera
pipeline (rendering, block sums, stretch, threshold, scaling, centring) bit-exactly, so each image
also gets a digital prediction. 1000 images take about 30 minutes.

- `make cam-ipad-server`, then open the printed URL on the iPad (full screen via "Add to Home
  Screen"); turn off Auto-Lock, Auto-Brightness, True Tone and Night Shift.
- Align the square with the green window of the HDMI preview (the page starts in alignment
  mode), then check with a centred digit: `nncore cam watch` should show a box of about 16×21 and
  a shift within ±1. A misaligned square in daylight made one edge dark after the stretch and cost
  up to 12 points.
- `make cam-hitrate HITRATE_ARGS="--display ipad --mnist 1000 --seed 1 --modes scale"`; the
  benchmark below uses these 1000 images (random shift up to ±4 pixels, scale 0.7–1.3).
- `make cam-record` records the camera's view of MNIST training images as CSV, the training data
  for the camera-trained networks below. `make cam-ipad-demo` shows random digits for filming.

## Results

MNIST networks on the DE25-Nano (Agilex 5), 100 MHz, all bit-exact against the C reference on
the 10,000 MNIST test images:

| Network | Hash | Parameters | MNIST test | iPad camera (1000) | Time per inference |
|---|---|---|---|---|---|
| MLP 784-64-10, Haskell-trained | `0xcc6ba8e2` | 50,890 | 96.65 % | – | 9.3 µs (engine, 64 lanes) |
| MLP 784-64-10, PyTorch, MNIST only | `0x94bd002a` | 50,890 | 97.19 % | 95.7 % | 9.3 µs (engine) |
| MLP 784-64-10, + camera images (`nn/generated`) | `0xcaf88a6b` | 50,890 | 97.58 % | 96.6 % | 9.3 µs (engine) |
| CNN conv 8 → pool → conv 16 → pool → dense 10 (`nn/cnn`) | `0x99f60646` | 5,258 | 98.80 % | **98.9 %** | 106.7 µs, 12.2 µs with `--simd 9,8,1` (fixfold) |

- The camera-trained networks use MNIST plus 20,000 camera recordings of MNIST training images
  and 60,000 images run through the camera model (`make_camsim.py`). The offline score on the
  recorded benchmark images predicted the board's result to within 0.7 points.
- A bigger CNN (conv 8,16 + dense 64, 27,562 parameters) scored better on held-out recordings
  from the training sessions but not on the benchmark (984 against 988 of 1000): rows from the same
  sessions reward networks that fit those sessions. Most remaining errors are at the extremes of
  the size range, which points at capture rather than network size.
- Several digits side by side (two random test digits at scale 0.6): 183 of 200 numbers read
  exactly; 14 had one digit marked unsure, 3 were split wrongly; no number was read with a wrong
  digit.
- CPU comparison on the board (MLP, 1000 images, one thread): Cortex-A55 117.5 µs with NEON,
  Cortex-A76 20.2 µs with NEON, the FPGA 9.3 µs (about 12.6× and 2.2× faster).

Resources (Quartus Prime Pro 26.1, A5EB013BB23BE4SCS): the engine alone 3,794 ALMs, 32 DSP
blocks, 593,728 block-memory bits, +4.3 ns setup slack at 100 MHz; the whole image with camera
and HDMI preview about 18,000 ALMs (38 %), timing met at all four corners.

## ASIC flow demo (`hw/asic/`)

The engine also goes through an open-source RTL-to-GDS flow (LibreLane 3.0.17 in podman, sky130A).
It is a flow demonstration, not a tapeout. The ASIC variant differs from the FPGA core only where
the PDK needs it, and every change is cycle-exact (same golden vectors, same cycle count):

- **Weight storage dominates.** 50,816 weights × 16 bit are about 813 kbit, and open PDKs have no
  mask ROM, so the ROM is synthesized as logic. With 64 lanes the ROM word is 1024 bits wide; with
  8 lanes and 4-bit stored weights (one shift per layer, `nn-train generate --weight-bits 4
  --requant`) it routes. 8- and 16-bit weight ROMs did not route, even on a 2.8 mm die.
- The weight ROM is split into 25 column ROMs of 256 × 32 bit, each with its own address register
  (`sb_rom_areg.v` instantiates sky130 flip-flops so Yosys cannot merge them), so the address
  fanout does not limit timing; the multiplication moved into the accumulate stage.
- The input banks are OpenRAM macros (`sky130_sram_2kbyte_1rw1r_32x512_8`).
- An SPI slave (`sb_spi_avmm.v`, mode 0, 56-bit frames) replaces the Avalon-MM bus; the top
  (`sb_asic_top.v`) adds a reset with asynchronous assert and synchronous release.

Reference run `w4r8s` (built from the network `0xcc6ba8e2`): die 2.8 × 2.8 mm, 25 ns clock,
setup slack +4.20 ns at the slow corner, hold ≥ +0.064 ns, Netgen LVS clean, KLayout DRC 0,
antenna 0, gate-level simulation bit-exact. Magic reports DRC boxes only inside the vendor SRAM
macros (normally waived). Open: the SRAM macro has a typical-corner timing library only, and some
max-slew warnings remain at the slow corner. The ASIC targets regenerate the core from the
current `network.qnet`; the 4-bit accuracy and routability of the newer networks were not
checked.

The PDK is found through `PDK_ROOT` (default `~/.ciel`, the location `ciel` uses); a sky130A
unpacked by hand into `$PDK_ROOT/ciel/sky130/versions/<hash>/` works too.

## Board notes

- The board runs Terasic's Ubuntu image (user `terasic`, an SSH key and passwordless `sudo` for
  `/dev/mem`). It announces `de25-nano.local` over mDNS; on a direct cable without DHCP it keeps
  the fixed address `192.168.1.100/24`, the `BOARD` default. Right after `make program` the network
  needs about 30 s.
- JTAG as a normal user needs a udev rule for the on-board USB-Blaster (`09fb:6026`):
  `SUBSYSTEM=="usb", ENV{DEVTYPE}=="usb_device", ATTR{idVendor}=="09fb", ATTR{idProduct}=="6026", MODE="0666"`.
- The camera goes on header JP2 (GPIO 1), pin 1 at the LED end; JP1 and JP2 are rotated 180° to
  each other, and the camera reversed puts its ground pins on 3.3 V and 5 V. D5M pin n is
  `GPIO1_D[n-1]` for n = 1–10 and `GPIO1_D[n-3]` for n = 13–28 (FPGA pins in
  `hw/cam/syn/cam_test.qsf`).
- After every FPGA configuration the camera feed, threshold, centring, scaling and the flat-field
  gains are off. `make autostart` installs a systemd service that turns them on at boot (with the
  calibration in `flatfield.txt`), so the board classifies after power-on without a PC.
- Expected Quartus warnings: RAM depths that are not a power of two (784-word input bank),
  Clash `to_integer` warnings, Terasic SDC lines for ports the GHRD does not use, and 0.000 ns
  hold slack inside Intel's HPS bridge adapters.
