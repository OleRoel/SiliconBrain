# search – whole-image digit search (PC side)

Training and bit-exact model for the camera digit search (`hw/cam/rtl/cam_search.vhd`):
28 x 28 windows over a five-level block pyramid of the 640 x 480 frame, an 11-class CNN
(digits + background) in `nn_core`, online merge into 48 detection slots (`MAX_DETS`; the HDMI preview draws up to 16
boxes per line).

```sh
cd pytorch
# train (the network on the board: realdct8, [8,32] channels, the second convolution as 3 of
# the 9 DCT basis images per kernel, 864 cycles per window)
uv run python search/scripts/train_search.py --scenes 15000 --pad --stride 16:2,8:4,4:4,2:5,24:2 \
    --levels 24,16,8,4,2 --distract --hard 20 --lmax 460 --channels 8,32 --dct1 3 \
    --rows 0.4 --letter-rows 0.5 --more-letters --real search/data/real_bal.npz --real-p 0.15 \
    --out search/runs/realdct8
# the hardware form: a fixed depthwise 3 x 3 (the integer basis, no multipliers) + a 1 x 1
uv run python search/scripts/export_dct_sep.py search/runs/realdct8.pt search/runs/realdct8_sep.onnx
# evaluate with the integer hardware model: real sheets + synthetic scenes
# (--stride=2:4,4:3 tries a finer grid on some levels without retraining)
CENTER_H=8 uv run python search/scripts/hw_eval.py search/runs/realdct8.pt --margins 384 --rows --letters
# expected values for the testbench (hw/cam/tb/cam_search_tb.vhd)
uv run python search/scripts/hw_model.py search/runs/realdct8.pt search/grabs/real/r010.pgm OUTDIR
```

Build the core from the repository root with
`make bitstream CORE=stream ONNX=pytorch/search/runs/realdct8_sep.onnx STREAM_ARGS="--pe 8,24,32,11 --simd 9,9,4,2"`
(fixfold >= 0.2 for the grouped layer; 104 DSP blocks; a full sheet of ~2700 windows takes
~25 ms, so every camera frame is searched).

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
| `runs/realdct8.*` | the network on the board ([8,32] with DCT, hash 0x5d9b7079 of `realdct8_sep.onnx`) with training log and evaluation (margin 1.5): real sheets 105/107 with 20 false alarms |
| `runs/realbal8.*` | the previous [8,32] network (hash 0xb0e98159, 1292 cycles, 162 DSP blocks; 104/107, 25 false alarms) |
| `runs/realc8_32.*` | the previous [8,32] network (hash 0xa2759678; only the 1/7 sheet: 99/107 real digits vs 104/107) |
| `runs/real32.*` | the previous [16,32] network (hash 0x9c70afbb, 2253 cycles: a full sheet takes ~56 ms) |

Not tracked: the EMNIST letters (`data/emnist-letters-*-idx*-ubyte.gz`, from NIST), the camera
MNIST set `build/cam_data/camera_train.csv` (see docs/STATUS.md), MNIST in `data/` (repository root)
and older runs.

The glyphs are rebuilt with system Python (PIL) from `pytorch/search`:
```sh
python3 scripts/real_glyphs.py data/real17.npz 777121749191171771 grabs/real/r012.pgm grabs/train17/s{01,21,22,29,30}.pgm
python3 scripts/real_glyphs.py data/real14.npz 3145122378900659477 grabs/train14/s*.pgm
python3 -c "import numpy as np; a, b = np.load('data/real17.npz'), np.load('data/real14.npz'); \
  np.savez('data/real_bal.npz', x=np.concatenate([a['x']] * 3 + [b['x']]), y=np.concatenate([a['y']] * 3 + [b['y']]))"
```

## Webcam, without the FPGA (`sw/webcam/`)

The same search in software on a PC (later a Raspberry Pi) with a USB webcam: `hw_model.search`,
bit-exact with `cam_search`. The frame becomes the D5M quads as q = R + 2 G + B of a 640 x 480
crop (0..1020, about the 10 bit of (R + G + G + B) / 16); the per-window contrast stretch
absorbs the rest of the difference between the cameras.

```sh
cd pytorch
uv pip install opencv-python-headless     # not in pyproject: run with --no-sync
uv run --no-sync python ../sw/webcam/webcam_search.py --list
# one frame: boxes (PNG), quads (PGM as 'nncore cam grab') and detections to --out
uv run --no-sync python ../sw/webcam/webcam_search.py --device C925e --size 1920x1080 --crop 725,0,800,600
# web interface on http://127.0.0.1:8025/ (live boxes, crop by mouse, margin/threshold, focus);
# the camera by name survives a USB reconnect (new /dev/videoN)
uv run --no-sync python ../sw/webcam/webcam_server.py --device C925e
```

The digits should be about 80 px tall in the 640 x 480 crop: with a Logitech C925e on the ring
light, a 800 x 600 crop of the 1920 x 1080 frame reads all 19 digits of a sheet (in some frames
one 0 as 6, or one extra box on a 1), the 960 x 720 crop misses 2 of them. On a Ryzen 7 7840U a frame takes ~200 ms (PyTorch, about 1,800 of 4,209
windows through the network), 4 frames/s. `--host 0.0.0.0` makes the page visible on the
network (no login).
