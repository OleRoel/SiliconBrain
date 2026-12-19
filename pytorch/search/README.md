# search – whole-image digit search (PC side)

Training and bit-exact model for the camera digit search (`hw/cam/rtl/cam_search.vhd`):
28 x 28 windows over a five-level block pyramid of the 640 x 480 frame, an 11-class CNN
(digits + background) in `nn_core`, online merge into 48 detection slots (`MAX_DETS`; the HDMI preview draws up to 16
boxes per line).

```sh
cd pytorch
# train realdct8, the base of the network on the board: [8,32] channels, the second convolution
# as 3 of the 9 DCT basis images per kernel
uv run python search/scripts/train_search.py --scenes 15000 --pad --stride 16:2,8:4,4:4,2:5,24:2 \
    --levels 24,16,8,4,2 --distract --hard 20 --lmax 460 --channels 8,32 --dct1 3 \
    --rows 0.4 --letter-rows 0.5 --more-letters --real search/data/real_bal.npz --real-p 0.15 \
    --out search/runs/realdct8
# the hardware form: a fixed depthwise 3 x 3 (the integer basis, no multipliers) + a 1 x 1
uv run python search/scripts/export_dct_sep.py search/runs/realdct8.pt search/runs/realdct8_sep.onnx
# the network on the board, runs/mag6_32: realdct8 pruned to [6,32] by scripts/prune_search.py
# evaluate with the integer hardware model: real sheets + synthetic scenes
# (--stride=2:4,4:3 tries a finer grid on some levels without retraining)
CENTER_H=8 uv run python search/scripts/hw_eval.py search/runs/mag6_32.pt --margins 384 --rows --letters
# expected values for the testbench (hw/cam/tb/cam_search_tb.vhd)
uv run python search/scripts/hw_model.py search/runs/mag6_32.pt search/grabs/real/r010.pgm OUTDIR
```

The same network in 8 bits (Q1.7), `runs/mag6_32_q8.onnx`: `scripts/quant8.py make` rescales inputs,
activations and weights per channel so that they fill the 8 bits (ReLU and max pooling commute with
positive factors), without retraining: real sheets 106/107 with 19 false alarms, as in Q8.8 (106, 20).
The core takes four pixels per cycle and needs 92 DSP blocks instead of 162; a sheet of 2,465 windows
took 5.6 ms on the board (2026-12-18) instead of 8.7 ms. The frame rate stays the camera's 68 per second.
Build it with
`make bitstream CORE=stream CLK_MHZ=120 ONNX=pytorch/search/runs/mag6_32_q8.onnx STREAM_ARGS="--bits 8 --frac 7 --in-beat 4 --pe 6,18,32,11 --simd 9,9,9,4"`;
it needs fixfold >= 0.4 and fixfold-blocks >= 0.1.6 (INPUT_PACKED4), which `nn/silicon-brain.cabal` requires.
`quant8.py tb` writes the testbench's files (`cam_search_tb -gNNFRAC=7`).

Build the 16-bit core from the repository root with
`make bitstream CORE=stream CLK_MHZ=120 ONNX=pytorch/search/runs/mag6_32.onnx STREAM_ARGS="--in-beat 2 --pe 6,18,32,11 --simd 9,9,6,4"`
(`--in-beat 2`: two pixels per cycle; 162 DSP blocks; a full sheet of 2607 windows takes 9.1 ms, so
every camera frame is searched, 68 per second with the sensor at 75 MHz). It needs fixfold >= 0.3
(`--in-beat 2`) and fixfold-blocks >= 0.1.5 (overlapping runs, below).

Until 2026-12-17 `cam_search` started a window only when the core was idle, so the time per window
followed the core's **latency**, not its throughput. With two pixels per cycle the latency is 443 cycles
(throughput 402) instead of 861. `cam_search` then needs two output buffers: with one, normalising a
window and writing it to the core wait for each other (about 800 cycles per window). Windows without ink are
not free either: each is read to find that out, and after a run of them the core waits. So the pyramid
(`d5m_levels`) returns eight neighbouring blocks per cycle, 112 cycles per window, and window buffers
(four at first) hold a reserve. On r010 (2387 of 4209 windows through the network) the testbench counts 1,165,741 cycles;
with four blocks per cycle (196 per window) and two window buffers it was 1,371,043, and a full sheet took
15.3 ms on the board. The wider read costs 19 M20K blocks (328 of 358 in the whole design).

Since 2026-12-18 the windows overlap. On the board a window took 512 cycles, more than the core needs:
reading the outputs (each read takes about 7 cycles through the interconnect), merging and writing the
next window came one after the other. Now

- the core takes the next window as soon as it has read the last one (START with OVERLAP, 403 cycles
  after the START before),
- the 11 outputs are read in a pipeline, and a window is merged while the next one is written,
- windows are read without a gap (113 instead of about 122 cycles each), into eight buffers.

On a real frame with 2606 windows that is 1,091,217 instead of 1,336,102 cycles (testbench with a read
latency of 7 cycles, `RDLAT`), 9.1 instead of 11.1 ms at 120 MHz, and the board measures the same two times.
r010 takes 1,011,093 cycles (`RDLAT` 1). It costs two M20K blocks (330 of 358) and no DSP block.

`CLK_MHZ=120` raises the system clock from 100 MHz (setup slack +0.50 ns, so there is little room above
it): before the windows overlapped, the same sheet took 11.1 instead of 13.4 ms. The sensor's clock, the times on the HDMI panel and
those `nncore` prints follow the clock (register `CLK_HZ`).

With one pixel per cycle (`--pe 6,18,32,P --simd 9,9,3,S`, 81 DSP blocks with the folds used until
2026-12-17) the latency depends on the folds of the last layer:

| last layer | multipliers there | latency | full sheet on the board |
|---|---|---|---|
| pe 1, simd 16 | 16 | 1331 cycles | 35.2 ms (2555 windows) |
| pe 11, simd 1 | 11 | 1100 cycles | |
| pe 1, simd 32 | 32 | 1080 cycles | |
| pe 11, simd 2 | 22 | 861 cycles | 24.7 ms (2651 windows) |
| pe 11, simd 4 | 44 | 837 cycles | |
| pe 11, simd 8 | 88 | 833 cycles | |

| Path | Content |
|---|---|
| `scripts/search_lib.py` | synthetic scenes: MNIST digits, dense digit rows, letters/symbols/scribbles as background, European 1s/7s (`SEARCH_EURO`), real digits (`set_real`) |
| `scripts/train_search.py` | window sampling and training, ONNX export |
| `scripts/hw_model.py`, `hw_eval.py` | integer model of `d5m_levels` + `cam_search` and its evaluation |
| `scripts/eval_search.py`, `eval_real.py`, `detect_frames.py` | float search, real sheets, boxes on frames |
| `scripts/grab_one.sh` | take a camera grab on the board and label it (`labels.csv`) |
| `scripts/seg_grab.py`, `real_glyphs.py` | find the digits of a labelled sheet and cut them out as 28 x 28 glyphs |
| `grabs/real/` | real camera sheets r001..r015 (320 x 240 quads, 10 bit) and `labels.csv`; r012 and r014 are training data, r013 (1/7) and r015 (all digits, with x ? π Δ S) held-out test sheets |
| `grabs/train17/` | grabs of the 1/7 sheet at other positions (with r012 the source of `data/real17.npz`) |
| `grabs/train14/` | grabs of the all-digits sheet r014 at other positions (source of `data/real14.npz`) |
| `data/real17.npz`, `real14.npz` | 108 real digits (1/7 sheet) and 342 (all-digits sheet), from `real_glyphs.py` |
| `data/real_bal.npz` | training set: `real17` three times plus `real14`, so that both sheets weigh about the same |
| `scripts/export_dct_sep.py` | ONNX export of a `--dct1` network as depthwise 3 x 3 (fixed basis) + 1 x 1 |
| `runs/mag6_32.*` | the network on the board (flash since 2026-12-17): `realdct8` pruned by weight magnitude to 6 + 32 channels and fine-tuned (`scripts/prune_search.py`, seed 1), hash 0xa6e8a0b6; real sheets 106/107 with 20 false alarms; 162 DSP blocks, 443 cycles |
| `runs/realdct8.*` | the previous network ([8,32] with DCT, hash 0x5d9b7079 of `realdct8_sep.onnx`, `STREAM_ARGS="--pe 8,24,32,11 --simd 9,9,4,2"`: 104 DSP blocks, 861 cycles) with training log and evaluation (margin 1.5): real sheets 105/107 with 20 false alarms |
| `runs/realbal8.*` | the previous [8,32] network (hash 0xb0e98159, 1292 cycles, 162 DSP blocks; 104/107, 25 false alarms) |
| `runs/realc8_32.*` | the previous [8,32] network (hash 0xa2759678; only the 1/7 sheet: 99/107 real digits vs 104/107) |
| `runs/real32.*` | the previous [16,32] network (hash 0x9c70afbb, 2253 cycles: a full sheet takes ~56 ms) |

Not tracked: the EMNIST letters (`data/emnist-letters-*-idx*-ubyte.gz`, from NIST), the camera
MNIST set `build/cam_data/camera_train.csv` (recorded with `make cam-record`,
`hw/cam/test/cam_record.py`), MNIST in `data/` (repository root) and older runs.

The glyphs are rebuilt with system Python (PIL) from `pytorch/search`:
```sh
python3 scripts/real_glyphs.py data/real17.npz 777121749191171771 grabs/real/r012.pgm grabs/train17/s{01,21,22,29,30}.pgm
python3 scripts/real_glyphs.py data/real14.npz 3145122378900659477 grabs/train14/s*.pgm
python3 -c "import numpy as np; a, b = np.load('data/real17.npz'), np.load('data/real14.npz'); \
  np.savez('data/real_bal.npz', x=np.concatenate([a['x']] * 3 + [b['x']]), y=np.concatenate([a['y']] * 3 + [b['y']]))"
```

## Webcam, without the FPGA (`sw/webcam/`)

The same search in software on a PC (later a Raspberry Pi) with a USB webcam, bit-exact with
`cam_search`: in C (`sw/src/search.c`, below) or in Python (`hw_model.search`). The frame becomes
the D5M quads as q = R + 2 G + B of a 640 x 480 crop (0..1020, about the 10 bit of
(R + G + G + B) / 16); the per-window contrast stretch absorbs the rest of the difference
between the cameras.

```sh
make search-c                            # the C search (sw/build/libsearch.so), see below
cd pytorch
uv pip install opencv-python-headless     # not in pyproject: run with --no-sync
uv run --no-sync python ../sw/webcam/webcam_search.py --list
# one frame: boxes (PNG), quads (PGM as 'nncore cam grab') and detections to --out
uv run --no-sync python ../sw/webcam/webcam_search.py --device C925e --size 1920x1080 --crop 725,0,800,600
# web interface on http://127.0.0.1:8025/ (live boxes, crop by mouse, margin/threshold, focus);
# the camera by name survives a USB reconnect (new /dev/videoN)
uv run --no-sync python ../sw/webcam/webcam_server.py --device C925e
```

`--engine auto` (the default) searches in C when `sw/build/libsearch.so` exists, else in Python
(`--engine c|python` forces one; `--threads N`). The digits should be about 80 px tall in the
640 x 480 crop: with a Logitech C925e on the ring light, a 800 x 600 crop of the 1920 x 1080
frame reads all 19 digits of a sheet (in some frames one 0 as 6, or one extra box on a 1), the
960 x 720 crop misses 2 of them. On a Ryzen 7 7840U the web interface runs at 15 frames/s with
the C search (~11 ms; the camera's 1080p frames take ~50 ms), 4 frames/s in Python (~200 ms).
`--host 0.0.0.0` makes the page visible on the network (no login).

### The search in C (`sw/src/search.c`, `sw/include/search.h`)

A port of `hw_model.py` with fixfold's C target of the same ONNX as the FPGA core (`net.c`,
hash `0x5d9b7079`): levels, contrast stretch, network and merge in integers, bit-exact. The
windows run on all cores with OpenMP: fixfold >= 0.2.1 (`nn/silicon-brain.cabal` asks for
>= 0.3) declares the buffers of `net.c` `FIXFOLD_STATE`, and the build makes them
thread-local; a `net.c` of an older fixfold (`FIXFOLD=` an old checkout) runs on one thread.

```sh
make search-c                       # build/c-search/net.c, sw/build/search_cli, sw/build/libsearch.so
make search-c-test                  # against hw_model.py: every grab + 20 scenes x 3 margins
sw/build/search_cli --repeat 20 [--threads N] [--trace F] [--levels F] QUADS.pgm|quads.txt
make -C sw search-arm SEARCH_C_DIR=$PWD/build/c-search   # static aarch64 for the board's HPS
```

`search_cli` prints the detections as `hw_model.py`'s `dets.txt`, and with `--trace` / `--levels`
the testbench files `trace.txt` / `levels.txt`: for r008 and r010 all three are identical to the
testbench's (also the aarch64 build under QEMU). `make search-c-test`: 288 of 288 searches
identical (76 grabs and 20 synthetic scenes, margins 0, 384, 640).

| r010 (2,387 of 4,209 windows through the network) | time per sheet |
|---|---|
| Python (`hw_model.search`, PyTorch on all cores) | ~300-450 ms |
| C, Ryzen 7 7840U, 1 thread | 56 ms (levels 0.4, windows 55, merge 0.01) |
| C, 2 / 4 / 8 / 16 threads | 28 / 15.5 / 9.7 / 9.8 ms (8 cores: 16 threads gain nothing) |
| FPGA (`cam_search` + `nn_core` at 100 MHz, testbench: 2,267,511 cycles) | 22.7 ms |

Ryzen: the fastest of 40 runs of `search_cli` with nothing else running (2026-12-16).

On the DE25-Nano (`make -C sw search-arm`, `search_cli` pinned with `taskset`, the fastest of 10
runs; CPU 0-1 Cortex-A55, CPU 2-3 Cortex-A76):

| r010 (2,387 windows through the network) | time per sheet | FPGA faster by |
|---|---|---|
| A55, 1 thread | 918 ms | 40x |
| A76, 1 thread | 528 ms | 23x |
| 2 x A55 / 2 x A76 | 463 / 266 ms | 20x / 12x |
| all 4 cores | 170 ms | 7.5x |
| FPGA | 22.7 ms | |

On a live grab of the same sheet (2,385 windows) the FPGA's list (`nncore cam search`, from the
frame after the grab: 19 detections, `SEARCH_CYCLES` 22.7 ms) and `search_cli` on the board are
identical: digits, positions, levels, slot order and margins. One A76 takes ~220 us per window
(the Ryzen ~23 us); the levels cost 2.5-6 ms on the board, the merge under 0.1 ms.

Energy per sheet (r010, the extra power over idle times the time per sheet; 2026-12-16):

| | time per sheet | extra power | energy per sheet | measured with |
|---|---|---|---|---|
| FPGA (searches every camera frame, 22.7 per second) | 22.7 ms | +0.03 .. +0.06 W | ~1-3 mJ | smart plug (Shelly Plug S, 0.1 W steps: at its limit) |
| HPS, all 4 ARM cores | 170 ms | +0.49 W | ~80 mJ | smart plug |
| Ryzen 7 7840U, 16 / 4 / 1 threads | 10 / 17 / 57 ms | +23.5 / +19.7 / +12.0 W | 240 / 330 / 680 mJ | the CPU package's energy counter (RAPL) |

The board, camera and HDMI included, draws 3.9 W at the wall; the laptop's CPU package idles at
4.2 W. The board's numbers include the power supply's losses, the laptop's only the CPU package:
the comparison favours the laptop. The FPGA's figure needs a finer meter (a bench supply on the
board's DC input) to be more than an estimate.
