-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- TRDB-D5M camera -> nn_core, Platform Designer component "cam_nn" (pixel
-- pipeline, feeder, HDMI preview). Camera on GPIO1 (docs/design.md, "Board
-- notes"), ADV7513 HDMI transmitter.
--
--   sensor  : XCLKIN = clk / 4 (25 MHz; at 120 MHz clk / 6 = 20 MHz), RESET_N low for RESET_CYCLES after
--             reset or CTRL.REINIT, then d5m_i2c_config (640x480, exposure
--             SHUTTER rows, READ_MODE_2 = 0xC040: rows and columns mirrored
--             like the Terasic demos; ROW_MODE 0x0013: rows binned 2x (not
--             4x), GAIN 0x11 makes up for the shorter exposure; PIXCLK
--             75 MHz from the sensor's PLL, 68 fps) and host register
--             access through I2C
--   d5m_frame_stats : lines, pixels, frame counter, frame period
--   d5m_gray28      : PIXCLK domain, 448x448 centre -> 28x28 block sums
--   cam_nn_feeder   : stretch + normalise -> nn_core (Avalon-MM master m0),
--                     result, scores + image copy for the HPS
--   HDMI preview    : d5m_preview_buf (320x240 frame buffer), hdmi_preview
--                     (640x480 @ 60 Hz on vclk = 25.2 MHz), adv7513_config
--
-- Avalon-MM slave s0 (HPS, LWH2F 0x0101_0000 = HPS 0x2101_0000), 32 bit,
-- word addresses, readLatency 1. Byte offsets:
--   0x000 ID         RO  0x43414D31 ("CAM1")
--   0x004 CTRL       RW  bit0 FEED: send frames to nn_core (0 after reset)
--                        bit1 MANUAL: stretch between BLACK/WHITE, not frame min/max
--                        bit2 RAW: HDMI camera image linear (q / 4), not stretched
--                        bit3 CENTER: shift the 28x28 image so that its centre of
--                             mass lands on (14, 14) +- 0.5, as MNIST is centred
--                        bit4 SCALE: before centring, scale the digit so that the
--                             longer side of its bounding box (v > 0, after THRESHOLD)
--                             is 20 pixels, as MNIST digits are normalised
--                        bit5 FLAT: correct every block sum with its flat-field gain
--                             (lens vignetting, uneven light) before the stretch; the
--                             HDMI camera image too (pixels outside the window: the
--                             nearest edge block's gain)
--                        bit6 MULTI: several digits side by side (with SCALE): split the
--                             ink at empty columns, classify each part (DIGITS)
--                        bit8 REINIT (write 1): sensor reset + I2C init again
--                        bit9 HDMI_REINIT (write 1): set up the ADV7513 again
--                        bit10 FLAT_CAL (write 1): compute the gains from the next frame
--                             (a white page in front of the camera; also with FEED off):
--                             gain = largest block sum * 2^13 / block sum, at most 65535
--                        writing CTRL clears STATUS.CONFLICT
--   0x008 STATUS     RO  bit0 CFG_DONE, bit1 ID_OK (0x1801), bit2 NACK, bit3 I2C_BUSY,
--                        bit4 PIXCLK heartbeat, bit5 FVAL, bit6 GEOM_OK (640x480),
--                        bit7 BUSY (frame in flight), bit8 CONFLICT (sticky: nn_core
--                        ran other inferences around a camera run), bit9 MISMATCH
--                        (nn_core is not a 784-input Q.FRAC network, frames skipped),
--                        bit10 TX_CFG (ADV7513 set up), bit11 TX_ID_OK (0x7511),
--                        bit12 TX_NACK, bit13 HPD, bit14 MONITOR (monitor sense),
--                        bit15 VIDEO heartbeat (video frames / 32), bit16 FLAT_CAL busy
--   0x00C CHIP_ID    RO  CHIP_VERSION read during init
--   0x010 I2C        W   [31] 1 = read, [23:16] register, [15:0] value: one sensor
--                        register access (queued if the I2C master is busy)
--                    R   [15:0] value of the last read, [16] NACK, [31] busy
--   0x014 GEOMETRY   RO  [15:0] pixels per line, [31:16] lines per frame
--   0x018 FRAMES     RO  [15:0] frames seen, [31:16] frames with a complete window
--   0x01C FRAME_TIME RO  clk cycles between the last two frames
--   0x020 SUM_MIN    RO  smallest / largest block sum of the last complete frame
--   0x024 SUM_MAX    RO  (raw 12-bit samples summed over 16x16: 0 .. 1,048,320)
--   0x028 BLACK      RW  manual levels: block sum that maps to ink (255) ...
--   0x02C WHITE      RW  ... and to paper (0)
--   0x030 MIN_RANGE  RW  smallest stretch range (default 64 per sample = 16384)
--   0x034 SEQ        RO  frames classified; RESULT, NN_COUNT and IMAGE change with it
--   0x038 RESULT     RO  [15:0] ARGMAX, [16] nn_core output buffer of that run,
--                        [17] NO_DIGIT: no ink after THRESHOLD, the ink's bounding box is
--                        smaller than MIN_DIGIT on its longer side, or the frame's contrast
--                        is below MIN_DIGIT.CONTRAST (the frame is still classified),
--                        [18] UNSURE: best score - second best below MIN_MARGIN
--   0x03C NN_COUNT   RO  nn_core DONE_COUNT after that run
--   0x040 HDMI_I2C   W   [31] 1 = read, [15:8] register, [7:0] value: one ADV7513
--                        register access (queued if its I2C master is busy)
--                    R   [7:0] value of the last read, [16] NACK, [31] busy
--   0x044 VIDEO_FRAMES RO video frames sent (60 per second)
--   0x048 HDMI_INFO  RO  [7:0] setups run, [15:8] ADV7513 reg 0x42 (bit 6 HPD,
--                        bit 5 monitor sense), [23:16] reg 0x41 (bit 6 powered down),
--                        [31:24] reg 0x3E (bits 7:2 detected VIC), polled every 250 ms
--   0x04C THRESHOLD  RW  [7:0] background threshold: stretched values below it
--                        become 0 (paper) before centring and the network; 0 = off
--   0x050 MIN_DIGIT  RW  [4:0] smallest longer side of the ink's bounding box (of 28)
--                        that counts as a digit (default 6 after reset; 0 = off),
--                        [15:8] CONTRAST: smallest frame contrast (largest - smallest
--                        block sum) that can hold a digit, in 16ths of a sample level
--                        (default 64 = 1024 of 4095; 0 = off); otherwise RESULT.NO_DIGIT
--                        is set and the HDMI panel shows a dash
--   0x054 FLAT_INDEX RW  [9:0] gain index (block by*28 + bx) for FLAT_GAIN
--   0x058 FLAT_GAIN  RW  [15:0] gain of block FLAT_INDEX, Q3.13 (8192 = 1.0; all 1.0 after
--                        power-up); every read or write increments FLAT_INDEX, so the
--                        784 gains are read or written in a row (save / restore a
--                        calibration); writes during FLAT_CAL are ignored. The gain RAM
--                        is read one cycle ahead: a FLAT_GAIN read must come at least two
--                        cycles after the access that set FLAT_INDEX (the HPS bridge is
--                        far slower)
--   0x05C MIN_MARGIN RW  [15:0] smallest margin of the best score over the second (Q8.8, as
--                        the scores; default 640 = 2.5 after reset, 0 = off); below it
--                        RESULT.UNSURE is set and the HDMI panel shows "?" (the iPad
--                        benchmark: 7 of 11 errors, 18 of 989 right answers)
--   0x060 DIGITS     RO  several digits (MULTI) of the last frame: [31] MULTI, [30:28] count
--                        (0..4), [27:24] unsure per digit, [15:0] digits, the leftmost in
--                        [3:0]; RESULT and the image copy are the leftmost digit's
--   0x064 NN_CYCLES  RO  nn_core's CYCLES of the last camera inference (read by the feeder
--                        after each run); the HDMI info box shows it in us, FRAME_TIME in
--                        ms and FRAME_TIME / NN_CYCLES
--   0x068 GRAB       RW  [0] FREEZE: 1 = keep the next complete camera frame in the HDMI
--                        preview buffer (320x240 words, each the 2x2 Bayer quad
--                        (R + G + G + B) / 16, 10 bit; the preview shows it until FREEZE
--                        is 0 again), [1] FROZEN (RO): that frame is complete
--   0x06C FB_ADDR    RW  [16:0] word y * 320 + x: write starts reading words FB_ADDR ..
--                        FB_ADDR + 2 of the preview buffer (beyond 76,799: 0)
--   0x070 FB_DATA    RO  [31] READY: the words of the last FB_ADDR write are here, word
--                        FB_ADDR in [9:0], + 1 in [19:10], + 2 in [29:20]
--   Whole-image search (CTRL.SEARCH, cam_search; needs an nn_core with 784 inputs and
--   11 outputs, output 10 = background; FEED is then ignored):
--   0x074 SEARCH_SEQ    RO  searches finished; the list below changes with it
--   0x078 SEARCH_INFO   RO  [6:0] detections, [8] BUSY, [9] MISMATCH (core is not
--                           784 -> 11, Q8.8), [31:16] windows of that search through the network
--   0x07C SEARCH_CYCLES RO  clk cycles of that search
--   0x080 SEARCH_MARGIN RW  [15:0] smallest margin of a detection (Q8.8, default 384 = 1.5)
--   0x084 DET_INDEX     RW  [5:0] entry of the list (SEARCH_DETS) for DET_A / DET_B
--   0x088 DET_A         RO  [31] valid, [30:28] level (block size 24, 16, 8, 4, 2 px),
--                           [27:24] digit, [21:11] centre y, [10:0] centre x (camera px;
--                           box size 20 * block size)
--   0x08C DET_B         RO  [16:0] margin (Q8.8)
--   0x090 CLK_HZ        RO  frequency of clk, which the cycle registers count
--   The stretch threshold is THRESHOLD; CTRL bit7 SEARCH
--   0x400 IMAGE[w]   RO  w = 0..195: pixels 4w..4w+3 in bytes 0..3, row-major 28x28,
--                        0 = paper .. 255 = ink (what the network got, after scaling
--                        and centring; before the Q8.8 normalisation)
--                        w = 196..200: scores, output 2k in bits 15..0 and 2k+1 in
--                        bits 31..16 of word 196+k (Q8.8 raw, signed)
--                        w = 201: [31] valid, [29:25] dy, [24:20] dx (signed shift
--                        applied by CENTER), [16] nn_core buffer, [15:0] argmax
--                        w = 202: [31] scaled (SCALE and some ink), bounding box before
--                        scaling: [28:24] y0, [20:16] x0, [12:8] height, [4:0] width
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity cam_nn is
    generic(
        CLK_HZ         : positive := 100_000_000;
        I2C_HZ         : positive := 100_000;
        -- waits in clk cycles: the times given are those at 120 MHz, longer at 100 MHz
        RESET_CYCLES   : positive := 120_000;     -- sensor reset, 1 ms
        POWERUP_CYCLES : positive := 6_000_000;   -- 50 ms until the first I2C access
        SHUTTER        : natural  := 480;         -- exposure in rows (13.9 ms at 29.0 us per row)
        READ_MODE_2    : natural  := 16#C040#;    -- sensor reg 0x20: mirror rows + columns
        ROW_MODE       : natural  := 16#0013#;    -- sensor reg 0x22: rows bin 2x + skip 4x
        GAIN           : natural  := 16#0011#;    -- sensor reg 0x35: 2.125x
        PIXCLK_HZ      : natural  := 75_000_000;  -- XCLKIN / PLL_N * M / PLL_P1 (68 fps); 0: PLL off, XCLKIN
        PLL_N          : positive := 2;
        PLL_P1         : positive := 4;
        X0             : natural  := 96;          -- 448x448 window in 640x480
        Y0             : natural  := 16;
        BLOCK_LOG2     : positive := 4;           -- 16x16 blocks
        GEOM_PIXELS    : natural  := 640;
        GEOM_LINES     : natural  := 480;
        FRAC           : natural  := 8;           -- nn_core number format: 8 = Q8.8; 7 = Q1.7 (a search
                                                  -- network of 8 bits, 16 score steps = 1.0)
        HDMI_I2C_HZ    : positive := 100_000;
        HDMI_POWERUP   : positive := 24_000_000;  -- 200 ms before the first ADV7513 access
        HDMI_POLL      : positive := 30_000_000;  -- 250 ms between ADV7513 status polls
        HDMI_HOLDOFF   : positive := 6_000_000;   -- 50 ms between INT-triggered setups
        PUBLISH_LOG2   : positive := 16           -- display state to the video side every 655 us
    );
    port(
        clk               : in    std_logic;
        reset             : in    std_logic;
        -- Avalon-MM slave (HPS)
        avs_address       : in    std_logic_vector(8 downto 0);
        avs_read          : in    std_logic;
        avs_write         : in    std_logic;
        avs_writedata     : in    std_logic_vector(31 downto 0);
        avs_readdata      : out   std_logic_vector(31 downto 0);
        -- Avalon-MM master (nn_core_0.s0)
        avm_address       : out   std_logic_vector(13 downto 0);
        avm_read          : out   std_logic;
        avm_write         : out   std_logic;
        avm_writedata     : out   std_logic_vector(31 downto 0);
        avm_readdata      : in    std_logic_vector(31 downto 0);
        avm_waitrequest   : in    std_logic;
        avm_readdatavalid : in    std_logic;
        -- TRDB-D5M (conduit)
        d5m_pixclk        : in    std_logic;
        d5m_d             : in    std_logic_vector(11 downto 0);
        d5m_fval          : in    std_logic;
        d5m_lval          : in    std_logic;
        d5m_xclkin        : out   std_logic;
        d5m_reset_n       : out   std_logic;
        d5m_trigger       : out   std_logic;
        d5m_sclk          : out   std_logic;
        d5m_sdata         : inout std_logic;
        -- HDMI preview: video clock (25.2 MHz) and ADV7513 (conduit)
        vclk              : in    std_logic;
        hdmi_d            : out   std_logic_vector(23 downto 0);   -- R(23:16) G(15:8) B(7:0)
        hdmi_de           : out   std_logic;
        hdmi_hs           : out   std_logic;
        hdmi_vs           : out   std_logic;
        hdmi_scl          : out   std_logic;
        hdmi_sda          : inout std_logic;
        hdmi_int_n        : in    std_logic
    );
end entity cam_nn;

architecture rtl of cam_nn is
    -- the few multipliers here in logic: nn_core needs every DSP block of its clock region
    attribute multstyle : string;
    attribute multstyle of rtl : architecture is "logic";
    constant GRID   : positive := 28;
    constant SUM_W  : positive := 12 + 2 * BLOCK_LOG2;
    -- an nn_core of 8 bits: four inputs per bus word; its score steps of 1/16 to the registers' Q8.8
    constant PACK      : positive := 2 + 2 * boolean'pos(FRAC = 7);
    constant SCORE_SHL : natural  := 4 * boolean'pos(FRAC = 7);
    constant CAM_ID : std_logic_vector(31 downto 0) := x"43414D31";

    subtype sum_t is unsigned(SUM_W - 1 downto 0);

    -- sensor clock, reset, I2C
    -- XCLKIN: clk by an even number, at most 25 MHz (the sensor takes up to 27)
    constant XHALF     : positive := (CLK_HZ + 49_999_999) / 50_000_000;
    constant XCLK_HZ   : positive := CLK_HZ / (2 * XHALF);
    constant PLL_M     : natural  := PIXCLK_HZ / (XCLK_HZ / (PLL_N * PLL_P1));
    signal xdiv        : natural range 0 to XHALF - 1 := 0;
    signal xclk        : std_logic := '0';
    signal sens_rst_n  : std_logic := '0';
    signal sens_cnt    : natural range 0 to RESET_CYCLES := 0;
    signal cfg_rst     : std_logic;
    signal cfg_done    : std_logic;
    signal chip_id     : std_logic_vector(15 downto 0);
    signal nack_any    : std_logic;
    signal scl         : std_logic;
    signal sda_oe      : std_logic;
    signal sda_in      : std_logic;
    signal req_ready   : std_logic;
    signal req_rdata   : std_logic_vector(15 downto 0);
    signal req_nack    : std_logic;
    signal i2c_pend    : std_logic := '0';
    signal i2c_rd      : std_logic := '0';
    signal i2c_reg     : std_logic_vector(7 downto 0) := (others => '0');
    signal i2c_val     : std_logic_vector(15 downto 0) := (others => '0');

    -- frame statistics
    signal lines       : unsigned(15 downto 0);
    signal pixels      : unsigned(15 downto 0);
    signal center_pix  : std_logic_vector(11 downto 0);
    signal frame_cnt   : unsigned(15 downto 0);
    signal frame_pulse : std_logic;
    signal fval_live   : std_logic;
    signal pix_alive   : std_logic;
    signal period_cnt  : unsigned(31 downto 0) := (others => '0');
    signal frame_time  : unsigned(31 downto 0) := (others => '0');
    signal good_cnt    : unsigned(15 downto 0) := (others => '0');

    -- pixel pipeline
    signal frm_ready   : std_logic;
    signal frm_bank    : std_logic;
    signal frm_min     : sum_t;
    signal frm_max     : sum_t;
    signal last_min    : sum_t := (others => '0');
    signal last_max    : sum_t := (others => '0');
    signal sum_bank    : std_logic;
    signal sum_addr    : unsigned(9 downto 0);
    signal sum_data    : sum_t;

    -- feeder
    signal f_busy      : std_logic;
    signal f_mismatch  : std_logic;
    -- whole-image search
    constant SEARCH_DETS : positive := 48;   -- cam_search list slots = HDMI boxes
    signal search      : std_logic := '0';
    signal s_sel       : std_logic := '0';   -- the search owns the nn_core master
    signal s_feed      : std_logic;
    signal s_en        : std_logic;
    signal s_margin    : unsigned(15 downto 0) := to_unsigned(384, 16);
    signal s_didx      : natural range 0 to SEARCH_DETS - 1 := 0;
    signal s_busy, s_mismatch : std_logic;
    signal s_seq, s_cycles : unsigned(31 downto 0);
    signal s_ndets     : unsigned(6 downto 0);
    signal s_nrun      : unsigned(15 downto 0);
    signal s_deta, s_detb : std_logic_vector(31 downto 0);
    signal s_dets      : std_logic_vector(SEARCH_DETS * 30 - 1 downto 0);
    signal s_address   : std_logic_vector(13 downto 0);
    signal s_read, s_write : std_logic;
    signal s_wdata     : std_logic_vector(31 downto 0);
    signal f_address   : std_logic_vector(13 downto 0);
    signal f_read, f_write : std_logic;
    signal f_wdata     : std_logic_vector(31 downto 0);
    signal lq_we       : std_logic;
    signal lq_x        : unsigned(8 downto 0);
    signal lq_y        : unsigned(7 downto 0);
    signal lq_val      : unsigned(9 downto 0);
    signal lv_lvl      : natural range 0 to 4;
    signal lv_y        : natural range 0 to 255;
    signal lv_x        : integer range -16 to 511;
    -- selected name only: "use cam_search_pkg.all" would make unsigned & unsigned ambiguous
    signal lv_data     : work.cam_search_pkg.lv8_t;
    signal f_conflict  : std_logic;
    signal f_seq       : unsigned(31 downto 0);
    signal f_argmax    : unsigned(15 downto 0);
    signal f_buf       : std_logic;
    signal f_count     : unsigned(31 downto 0);
    signal f_cycles    : unsigned(31 downto 0);
    signal img_addr    : unsigned(7 downto 0);
    signal img_data    : std_logic_vector(31 downto 0);
    signal res_we      : std_logic;
    signal res_wa      : unsigned(8 downto 0);
    signal res_wd      : std_logic_vector(31 downto 0);
    signal res_front   : std_logic;

    -- HDMI preview
    signal fb_addr     : unsigned(16 downto 0);
    signal fb_data     : unsigned(9 downto 0);
    signal grab        : std_logic := '0';
    signal grab_held   : std_logic;
    signal hb_addr     : unsigned(16 downto 0) := (others => '0');
    signal hb_req      : std_logic := '0';
    signal hb_ack      : std_logic := '0';
    signal hb_ack_d    : std_logic := '0';
    signal hb_pend     : std_logic := '0';
    signal hb_data     : std_logic_vector(29 downto 0) := (others => '0');
    -- FB_ADDR reads come from level 4 of d5m_levels (the same quads, frozen with
    -- the preview), through the level port while the search does not use it
    signal g_req_d     : std_logic := '0';
    signal g_want      : std_logic := '0';
    signal g_act       : std_logic := '0';
    signal g_n         : natural range 0 to 2 := 0;
    type g_state_t is (G_IDLE, G_CONV, G_RD);
    signal g_st        : g_state_t := G_IDLE;
    signal g_a         : unsigned(16 downto 0) := (others => '0');
    signal g_ye        : natural range 0 to 255 := 0;
    signal g_y         : natural range 0 to 255 := 0;
    signal g_x         : natural range 0 to 319 := 0;
    signal g_t0, g_t1  : std_logic := '0';
    signal g_o0, g_o1  : std_logic := '0';
    signal g_k0, g_k1  : natural range 0 to 2 := 0;
    signal s_lv_lvl    : natural range 0 to 4;
    signal s_lv_y      : natural range 0 to 255;
    signal s_lv_x      : integer range -16 to 511;
    signal s_frame     : std_logic;
    signal vframes     : unsigned(31 downto 0);
    signal tx_scl      : std_logic;
    signal tx_sda_oe   : std_logic;
    signal tx_sda_in   : std_logic;
    signal tx_int_n    : std_logic;
    signal tx_cfg      : std_logic;
    signal tx_id_ok    : std_logic;
    signal tx_nack     : std_logic;
    signal tx_setups   : unsigned(7 downto 0);
    signal tx_st42     : std_logic_vector(7 downto 0);
    signal tx_st41     : std_logic_vector(7 downto 0);
    signal tx_st3e     : std_logic_vector(7 downto 0);
    signal tx_ready    : std_logic;
    signal tx_rdata    : std_logic_vector(7 downto 0);
    signal tx_rnack    : std_logic;
    signal tx_pend     : std_logic := '0';
    signal tx_rd       : std_logic := '0';
    signal tx_reg      : std_logic_vector(7 downto 0) := (others => '0');
    signal tx_val      : std_logic_vector(7 downto 0) := (others => '0');
    signal tx_reinit   : std_logic := '0';

    -- registers
    signal feed        : std_logic := '0';
    signal manual      : std_logic := '0';
    signal raw         : std_logic := '0';
    signal center      : std_logic := '0';
    signal scale       : std_logic := '0';
    signal black       : sum_t := (others => '0');
    signal white       : sum_t := (others => '1');
    signal min_range   : sum_t := to_unsigned(64 * 2 ** (2 * BLOCK_LOG2), SUM_W);
    signal threshold   : unsigned(7 downto 0) := (others => '0');
    signal min_digit   : unsigned(4 downto 0) := to_unsigned(6, 5);
    signal min_contr   : unsigned(7 downto 0) := to_unsigned(64, 8);
    signal f_nodigit   : std_logic;
    signal flat        : std_logic := '0';
    signal multi       : std_logic := '0';
    signal f_digits    : std_logic_vector(31 downto 0);
    signal min_margin  : unsigned(15 downto 0) := to_unsigned(640, 16);
    signal f_margin    : unsigned(15 downto 0);                           -- in the core's score steps
    signal f_unsure    : std_logic;
    signal cal_req     : std_logic := '0';
    signal cal_busy    : std_logic;
    signal g_idx       : unsigned(9 downto 0) := (others => '0');
    signal g_we        : std_logic := '0';
    signal g_wa        : unsigned(9 downto 0) := (others => '0');
    signal g_wd        : unsigned(15 downto 0) := (others => '0');
    signal g_rdata     : unsigned(15 downto 0);
    signal gw_we       : std_logic;
    signal gw_a        : unsigned(9 downto 0);
    signal gw_d        : unsigned(15 downto 0);
    signal lev_ready   : std_logic;
    signal lev_min     : unsigned(SUM_W - 1 downto 0);
    signal lev_max     : unsigned(SUM_W - 1 downto 0);
    signal conflict    : std_logic := '0';
    signal reinit      : std_logic := '0';
    signal rd_img      : std_logic := '0';
    signal rd_reg      : std_logic_vector(31 downto 0) := (others => '0');

    function b2l(b : boolean) return std_logic is
    begin
        if b then return '1'; else return '0'; end if;
    end function;
begin
    -- ---- Sensor clock and reset -------------------------------------------
    sensor : process(clk)
    begin
        if rising_edge(clk) then
            if xdiv = XHALF - 1 then
                xdiv <= 0;
                xclk <= not xclk;
            else
                xdiv <= xdiv + 1;
            end if;
            if reset = '1' or reinit = '1' then
                sens_rst_n <= '0';
                sens_cnt   <= 0;
            elsif sens_cnt /= RESET_CYCLES then
                sens_cnt <= sens_cnt + 1;
            else
                sens_rst_n <= '1';
            end if;
        end if;
    end process;

    assert PIXCLK_HZ = PLL_M * (XCLK_HZ / (PLL_N * PLL_P1)) and (PLL_M = 0 or PLL_M >= 16)
        report "PIXCLK_HZ is not reachable with this CLK_HZ, PLL_N and PLL_P1" severity failure;

    d5m_xclkin  <= xclk;
    d5m_reset_n <= sens_rst_n;
    d5m_trigger <= '1';
    cfg_rst     <= not sens_rst_n;

    i2c_cfg : entity work.d5m_i2c_config
        generic map(CLK_HZ => CLK_HZ, I2C_HZ => I2C_HZ, POWERUP_CYCLES => POWERUP_CYCLES,
                    SHUTTER => SHUTTER, READ_MODE_2 => READ_MODE_2,
                    ROW_MODE => ROW_MODE, GAIN => GAIN,
                    PLL_M => PLL_M, PLL_N => PLL_N, PLL_P1 => PLL_P1)
        port map(
            clk => clk, rst => cfg_rst,
            done => cfg_done, chip_id => chip_id, nack_any => nack_any,
            scl_o => scl, sda_oe => sda_oe, sda_i => sda_in,
            req_valid => i2c_pend, req_read => i2c_rd, req_reg => i2c_reg,
            req_wdata => i2c_val, req_ready => req_ready,
            req_rdata => req_rdata, req_nack => req_nack
        );

    d5m_sclk  <= scl;
    d5m_sdata <= '0' when sda_oe = '1' else 'Z';
    sda_in    <= '0' when d5m_sdata = '0' else '1';   -- also maps a simulated pull-up 'H' to '1'

    -- ---- Frame statistics ---------------------------------------------------
    stats : entity work.d5m_frame_stats
        port map(
            pixclk => d5m_pixclk, fval => d5m_fval, lval => d5m_lval, data => d5m_d,
            clk => clk, rst => reset,
            lines => lines, pixels => pixels, center_pix => center_pix,
            frame_cnt => frame_cnt, frame_pulse => frame_pulse,
            fval_live => fval_live, pix_alive => pix_alive
        );

    period : process(clk)
    begin
        if rising_edge(clk) then
            if reset = '1' then
                period_cnt <= (others => '0');
                frame_time <= (others => '0');
                good_cnt   <= (others => '0');
                last_min   <= (others => '0');
                last_max   <= (others => '0');
            else
                if frame_pulse = '1' then
                    frame_time <= period_cnt;
                    period_cnt <= to_unsigned(1, 32);
                elsif period_cnt /= x"FFFFFFFF" then
                    period_cnt <= period_cnt + 1;
                end if;
                if frm_ready = '1' then
                    good_cnt <= good_cnt + 1;
                    last_min <= frm_min;
                    last_max <= frm_max;
                end if;
            end if;
        end if;
    end process;

    -- ---- Pixel pipeline -----------------------------------------------------
    gray : entity work.d5m_gray28
        generic map(X0 => X0, Y0 => Y0, BLOCK_LOG2 => BLOCK_LOG2, GRID => GRID)
        port map(
            pixclk => d5m_pixclk, fval => d5m_fval, lval => d5m_lval, data => d5m_d,
            clk => clk, ready => frm_ready, bank => frm_bank,
            sum_min => frm_min, sum_max => frm_max,
            rd_bank => sum_bank, rd_addr => sum_addr, rd_data => sum_data
        );

    f_margin <= shift_right(min_margin, SCORE_SHL);
    feeder : entity work.cam_nn_feeder
        generic map(SUM_W => SUM_W, GRID => GRID, FRAC => FRAC)
        port map(
            clk => clk, rst => reset,
            feed => s_feed, manual => manual, center => center, scale => scale, multi => multi, black => black, white => white,
            min_range => min_range, threshold => threshold, min_side => min_digit, min_contrast => min_contr,
            flat => flat, cal_req => cal_req, cal_busy => cal_busy, min_margin => f_margin,
            g_we => g_we, g_wa => g_wa, g_wd => g_wd, g_raddr => g_idx, g_rdata => g_rdata,
            gw_we => gw_we, gw_a => gw_a, gw_d => gw_d,
            lev_ready => lev_ready, lev_min => lev_min, lev_max => lev_max,
            frm_ready => frm_ready, frm_bank => frm_bank, frm_min => frm_min,
            frm_max => frm_max, sum_bank => sum_bank, sum_addr => sum_addr,
            sum_data => sum_data,
            avm_address => f_address, avm_read => f_read, avm_write => f_write,
            avm_writedata => f_wdata, avm_readdata => avm_readdata,
            avm_waitrequest => avm_waitrequest, avm_readdatavalid => avm_readdatavalid,
            busy => f_busy, mismatch => f_mismatch, conflict => f_conflict,
            seq => f_seq, argmax => f_argmax, no_digit => f_nodigit, unsure => f_unsure, digits => f_digits, nn_buf => f_buf, nn_count => f_count,
            nn_cycles => f_cycles,
            img_addr => img_addr, img_data => img_data,
            res_we => res_we, res_wa => res_wa, res_wd => res_wd, res_front => res_front
        );
    img_addr <= unsigned(avs_address(7 downto 0));

    -- ---- HDMI preview ---------------------------------------------------------
    preview_buf : entity work.d5m_preview_buf
        generic map(PIXELS => GEOM_PIXELS, LINES => GEOM_LINES)
        port map(
            pixclk => d5m_pixclk, fval => d5m_fval, lval => d5m_lval, data => d5m_d,
            rd_clk => vclk, rd_addr => fb_addr, rd_data => fb_data,
            host_clk => clk, freeze => grab, frozen => grab_held,
            q_we => lq_we, q_x => lq_x, q_y => lq_y, q_val => lq_val
        );

    -- ---- Whole-image search ---------------------------------------------------
    levels : entity work.d5m_levels
        port map(pixclk => d5m_pixclk, q_we => lq_we, q_x => lq_x, q_y => lq_y, q_val => lq_val,
                 clk => clk, rd_lvl => lv_lvl, rd_y => lv_y, rd_x => lv_x, rd_data => lv_data);

    searcher : entity work.cam_search
        generic map(FRAC => FRAC, PACK => PACK, SCORE_SHL => SCORE_SHL, MAX_DETS => SEARCH_DETS)
        port map(
            clk => clk, rst => reset, enable => s_en, frame_pulse => s_frame,
            threshold => threshold, min_margin => s_margin,
            lv_lvl => s_lv_lvl, lv_y => s_lv_y, lv_x => s_lv_x, lv_data => lv_data,
            avm_address => s_address, avm_read => s_read, avm_write => s_write,
            avm_writedata => s_wdata, avm_readdata => avm_readdata,
            avm_waitrequest => avm_waitrequest, avm_readdatavalid => avm_readdatavalid,
            busy => s_busy, mismatch => s_mismatch, seq => s_seq, n_dets => s_ndets,
            n_run => s_nrun, cycles => s_cycles, det_idx => s_didx, det_a => s_deta,
            det_b => s_detb, dets_flat => s_dets, dbg_valid => open, dbg_arg => open, dbg_margin => open);

    -- FB_ADDR reads: three words from level 4, started only while no search runs
    -- or is about to start (a search start waits while the read is under way)
    s_frame <= frm_ready and not g_act;
    lv_lvl <= 4   when g_act = '1' else s_lv_lvl;
    lv_y   <= g_y when g_act = '1' else s_lv_y;
    lv_x   <= g_x when g_act = '1' else s_lv_x;

    grab_rd : process(clk)
        variable xa : integer;
    begin
        if rising_edge(clk) then
            g_req_d <= hb_req;
            if hb_req /= g_req_d then
                g_want <= '1';
            end if;
            g_t0 <= '0';
            case g_st is
                when G_IDLE =>
                    if g_want = '1' and s_busy = '0' and frm_ready = '0' and g_t0 = '0' and g_t1 = '0' then
                        g_want <= '0';
                        g_act  <= '1';
                        g_a    <= hb_addr;
                        -- y = hb_addr / 320 or one more (6554 / 2^21 is a bit over 1 / 320)
                        g_ye   <= to_integer(shift_right(hb_addr * to_unsigned(6554, 13), 21)(7 downto 0));
                        g_st   <= G_CONV;
                    end if;
                when G_CONV =>
                    xa := to_integer(g_a) - 320 * g_ye;
                    if g_a >= 320 * 240 then   -- beyond the frame: reads 0 (g_o0)
                        g_y <= 0;
                        g_x <= 0;
                    elsif xa < 0 then
                        g_y <= g_ye - 1;
                        g_x <= xa + 320;
                    else
                        g_y <= g_ye;
                        g_x <= xa;
                    end if;
                    g_n  <= 0;
                    g_st <= G_RD;
                when G_RD =>                   -- block 0 of the read at (g_x, g_y) is word g_a
                    g_t0 <= '1';
                    g_k0 <= g_n;
                    if g_a < 320 * 240 then g_o0 <= '0'; else g_o0 <= '1'; end if;
                    g_a <= g_a + 1;
                    if g_x = 319 then
                        g_x <= 0;
                        if g_y < 255 then g_y <= g_y + 1; end if;
                    else
                        g_x <= g_x + 1;
                    end if;
                    if g_n = 2 then
                        g_act <= '0';
                        g_st  <= G_IDLE;
                    else
                        g_n <= g_n + 1;
                    end if;
            end case;
            -- level-port data arrive two clocks after the address
            g_t1 <= g_t0; g_k1 <= g_k0; g_o1 <= g_o0;
            if g_t1 = '1' then
                case g_k1 is
                    when 0 =>      hb_data(9 downto 0)   <= std_logic_vector(lv_data(0));
                    when 1 =>      hb_data(19 downto 10) <= std_logic_vector(lv_data(0));
                    when others => hb_data(29 downto 20) <= std_logic_vector(lv_data(0));
                end case;
                if g_o1 = '1' then
                    case g_k1 is
                        when 0 =>      hb_data(9 downto 0)   <= (others => '0');
                        when 1 =>      hb_data(19 downto 10) <= (others => '0');
                        when others => hb_data(29 downto 20) <= (others => '0');
                    end case;
                end if;
                if g_k1 = 2 then
                    hb_ack <= not hb_ack;
                end if;
            end if;
            if reset = '1' then
                g_want <= '0';
                g_act  <= '0';
                g_st   <= G_IDLE;
                g_t0   <= '0';
                g_t1   <= '0';
            end if;
        end if;
    end process;

    -- the nn_core master changes hands only while neither user has a frame in flight
    master_sel : process(clk)
    begin
        if rising_edge(clk) then
            if reset = '1' then
                s_sel <= '0';
            elsif f_busy = '0' and s_busy = '0' and frm_ready = '0' then
                s_sel <= search;
            end if;
        end if;
    end process;
    s_feed <= feed and not s_sel;
    s_en   <= search and s_sel;
    avm_address   <= s_address when s_sel = '1' else f_address;
    avm_read      <= s_read    when s_sel = '1' else f_read;
    avm_write     <= s_write   when s_sel = '1' else f_write;
    avm_writedata <= s_wdata   when s_sel = '1' else f_wdata;

    video : entity work.hdmi_preview
        generic map(CAM_W => GEOM_PIXELS, CAM_H => GEOM_LINES, X0 => X0, Y0 => Y0,
                    WIN => GRID * 2 ** BLOCK_LOG2, BLOCK_LOG2 => BLOCK_LOG2,
                    PUBLISH_LOG2 => PUBLISH_LOG2, N_BOX => SEARCH_DETS, CLK_HZ => CLK_HZ)
        port map(
            clk => clk, rst => reset,
            frm_ready => frm_ready, frm_min => frm_min, frm_max => frm_max,
            manual => manual, black => black, white => white, min_range => min_range,
            raw => raw, feed => feed, flat => flat, g_we => gw_we, g_wa => gw_a, g_wd => gw_d,
            lev_ready => lev_ready, lev_min => lev_min, lev_max => lev_max,
            res_we => res_we, res_wa => res_wa, res_wd => res_wd, res_front => res_front,
            nn_cycles => f_cycles, frame_time => frame_time, vframes => vframes,
            srch_on => search, srch_dets => s_dets,
            vclk => vclk, fb_addr => fb_addr, fb_data => fb_data,
            rgb => hdmi_d, de => hdmi_de, hs => hdmi_hs, vs => hdmi_vs
        );

    tx_cfg_i : entity work.adv7513_config
        generic map(CLK_HZ => CLK_HZ, I2C_HZ => HDMI_I2C_HZ, POWERUP_CYCLES => HDMI_POWERUP,
                    POLL_CYCLES => HDMI_POLL, HOLDOFF_CYCLES => HDMI_HOLDOFF)
        port map(
            clk => clk, rst => reset, reinit => tx_reinit, int_n => tx_int_n,
            scl_o => tx_scl, sda_oe => tx_sda_oe, sda_i => tx_sda_in,
            configured => tx_cfg, id_ok => tx_id_ok, nack => tx_nack, setups => tx_setups,
            st_status => tx_st42, st_power => tx_st41, st_vic => tx_st3e,
            req_valid => tx_pend, req_read => tx_rd, req_reg => tx_reg, req_wdata => tx_val,
            req_ready => tx_ready, req_rdata => tx_rdata, req_nack => tx_rnack
        );

    hdmi_scl  <= tx_scl;
    hdmi_sda  <= '0' when tx_sda_oe = '1' else 'Z';
    tx_sda_in <= '0' when hdmi_sda = '0' else '1';
    tx_int_n  <= '0' when hdmi_int_n = '0' else '1';

    -- ---- Avalon-MM slave ----------------------------------------------------
    regs : process(clk)
        variable status : std_logic_vector(31 downto 0);
    begin
        if rising_edge(clk) then
            reinit    <= '0';
            tx_reinit <= '0';
            cal_req   <= '0';
            g_we      <= '0';
            if f_conflict = '1' then
                conflict <= '1';
            end if;
            -- the I2C masters take a pending request in a cycle with ready = '1'
            if req_ready = '1' then
                i2c_pend <= '0';
            end if;
            if tx_ready = '1' then
                tx_pend <= '0';
            end if;
            hb_ack_d <= hb_ack;
            if hb_ack /= hb_ack_d then
                hb_pend <= '0';
            end if;

            if reset = '1' then
                feed      <= '0';
                manual    <= '0';
                raw       <= '0';
                center    <= '0';
                scale     <= '0';
                flat      <= '0';
                multi     <= '0';
                search    <= '0';
                s_margin  <= to_unsigned(384, 16);
                s_didx    <= 0;
                min_margin <= to_unsigned(640, 16);
                g_idx     <= (others => '0');
                black     <= (others => '0');
                white     <= (others => '1');
                min_range <= to_unsigned(64 * 2 ** (2 * BLOCK_LOG2), SUM_W);
                threshold <= (others => '0');
                min_digit <= to_unsigned(6, 5);
                min_contr <= to_unsigned(64, 8);
                conflict  <= '0';
                i2c_pend  <= '0';
                tx_pend   <= '0';
                rd_img    <= '0';
                grab      <= '0';
            else
                if avs_write = '1' and avs_address(8) = '0' then
                    case to_integer(unsigned(avs_address(7 downto 0))) is
                        when 1 =>
                            feed     <= avs_writedata(0);
                            manual   <= avs_writedata(1);
                            raw      <= avs_writedata(2);
                            center   <= avs_writedata(3);
                            scale    <= avs_writedata(4);
                            flat     <= avs_writedata(5);
                            multi    <= avs_writedata(6);
                            search   <= avs_writedata(7);
                            conflict <= '0';
                            if avs_writedata(10) = '1' then
                                cal_req <= '1';
                            end if;
                            if avs_writedata(8) = '1' then
                                reinit   <= '1';
                                i2c_pend <= '0';
                            end if;
                            if avs_writedata(9) = '1' then
                                tx_reinit <= '1';
                            end if;
                        when 4 =>
                            i2c_pend <= '1';
                            i2c_rd   <= avs_writedata(31);
                            i2c_reg  <= avs_writedata(23 downto 16);
                            i2c_val  <= avs_writedata(15 downto 0);
                        when 10 => black     <= unsigned(avs_writedata(SUM_W - 1 downto 0));
                        when 11 => white     <= unsigned(avs_writedata(SUM_W - 1 downto 0));
                        when 12 => min_range <= unsigned(avs_writedata(SUM_W - 1 downto 0));
                        when 16 =>
                            tx_pend <= '1';
                            tx_rd   <= avs_writedata(31);
                            tx_reg  <= avs_writedata(15 downto 8);
                            tx_val  <= avs_writedata(7 downto 0);
                        when 19 => threshold <= unsigned(avs_writedata(7 downto 0));
                        when 20 => min_digit <= unsigned(avs_writedata(4 downto 0));
                                   min_contr <= unsigned(avs_writedata(15 downto 8));
                        when 21 => g_idx <= unsigned(avs_writedata(9 downto 0));
                        when 22 => g_we  <= '1';
                                   g_wa  <= g_idx;
                                   g_wd  <= unsigned(avs_writedata(15 downto 0));
                                   g_idx <= g_idx + 1;
                        when 23 => min_margin <= unsigned(avs_writedata(15 downto 0));
                        when 26 => grab <= avs_writedata(0);
                        when 32 => s_margin <= unsigned(avs_writedata(15 downto 0));
                        when 33 => s_didx <= to_integer(unsigned(avs_writedata(5 downto 0)));
                        when 27 => if hb_pend = '0' then   -- ignored while a read is under way
                                       hb_addr <= unsigned(avs_writedata(16 downto 0));
                                       hb_req  <= not hb_req;
                                       hb_pend <= '1';
                                   end if;
                        when others => null;
                    end case;
                end if;

                status := (others => '0');
                status(0)  := cfg_done;
                status(1)  := b2l(chip_id = x"1801");
                status(2)  := nack_any;
                status(3)  := i2c_pend or not req_ready;
                status(4)  := pix_alive;
                status(5)  := fval_live;
                status(6)  := b2l(lines = GEOM_LINES and pixels = GEOM_PIXELS);
                status(7)  := f_busy;
                status(8)  := conflict;
                status(9)  := f_mismatch;
                status(10) := tx_cfg;
                status(11) := tx_id_ok;
                status(12) := tx_nack;
                status(13) := tx_st42(6);
                status(14) := tx_st42(5);
                status(15) := vframes(5);
                status(16) := cal_busy;

                rd_img <= avs_read and avs_address(8);
                rd_reg <= (others => '0');
                case to_integer(unsigned(avs_address(7 downto 0))) is
                    when 0  => rd_reg <= CAM_ID;
                    when 1  => rd_reg(0) <= feed;
                               rd_reg(1) <= manual;
                               rd_reg(2) <= raw;
                               rd_reg(3) <= center;
                               rd_reg(4) <= scale;
                               rd_reg(5) <= flat;
                               rd_reg(6) <= multi;
                               rd_reg(7) <= search;
                    when 2  => rd_reg <= status;
                    when 3  => rd_reg(15 downto 0) <= chip_id;
                    when 4  => rd_reg(15 downto 0) <= req_rdata;
                               rd_reg(16) <= req_nack;
                               rd_reg(31) <= i2c_pend or not req_ready;
                    when 5  => rd_reg <= std_logic_vector(lines & pixels);
                    when 6  => rd_reg <= std_logic_vector(good_cnt & frame_cnt);
                    when 7  => rd_reg <= std_logic_vector(frame_time);
                    when 8  => rd_reg(SUM_W - 1 downto 0) <= std_logic_vector(last_min);
                    when 9  => rd_reg(SUM_W - 1 downto 0) <= std_logic_vector(last_max);
                    when 10 => rd_reg(SUM_W - 1 downto 0) <= std_logic_vector(black);
                    when 11 => rd_reg(SUM_W - 1 downto 0) <= std_logic_vector(white);
                    when 12 => rd_reg(SUM_W - 1 downto 0) <= std_logic_vector(min_range);
                    when 13 => rd_reg <= std_logic_vector(f_seq);
                    when 14 => rd_reg(15 downto 0) <= std_logic_vector(f_argmax);
                               rd_reg(16) <= f_buf;
                               rd_reg(17) <= f_nodigit;
                               rd_reg(18) <= f_unsure;
                    when 15 => rd_reg <= std_logic_vector(f_count);
                    when 16 => rd_reg(7 downto 0) <= tx_rdata;
                               rd_reg(16) <= tx_rnack;
                               rd_reg(31) <= tx_pend or not tx_ready;
                    when 17 => rd_reg <= std_logic_vector(vframes);
                    when 18 => rd_reg <= tx_st3e & tx_st41 & tx_st42 & std_logic_vector(tx_setups);
                    when 19 => rd_reg(7 downto 0) <= std_logic_vector(threshold);
                    when 20 => rd_reg(4 downto 0) <= std_logic_vector(min_digit);
                               rd_reg(15 downto 8) <= std_logic_vector(min_contr);
                    when 21 => rd_reg(9 downto 0) <= std_logic_vector(g_idx);
                    when 23 => rd_reg(15 downto 0) <= std_logic_vector(min_margin);
                    when 24 => rd_reg <= f_digits;
                    when 25 => rd_reg <= std_logic_vector(f_cycles);
                    when 26 => rd_reg(0) <= grab;
                               rd_reg(1) <= grab_held and grab;
                    when 27 => rd_reg(16 downto 0) <= std_logic_vector(hb_addr);
                    when 28 => rd_reg(29 downto 0) <= hb_data;
                               rd_reg(31) <= not hb_pend;
                    when 29 => rd_reg <= std_logic_vector(s_seq);
                    when 30 => rd_reg(6 downto 0) <= std_logic_vector(s_ndets);
                               rd_reg(8) <= s_busy;
                               rd_reg(9) <= s_mismatch;
                               rd_reg(31 downto 16) <= std_logic_vector(s_nrun);
                    when 31 => rd_reg <= std_logic_vector(s_cycles);
                    when 32 => rd_reg(15 downto 0) <= std_logic_vector(s_margin);
                    when 33 => rd_reg(5 downto 0) <= std_logic_vector(to_unsigned(s_didx, 6));
                    when 34 => rd_reg <= s_deta;
                    when 35 => rd_reg <= s_detb;
                    when 36 => rd_reg <= std_logic_vector(to_unsigned(CLK_HZ, 32));
                    when 22 => rd_reg(15 downto 0) <= std_logic_vector(g_rdata);
                               if avs_read = '1' and avs_address(8) = '0' then
                                   g_idx <= g_idx + 1;
                               end if;
                    when others => null;
                end case;
            end if;
        end if;
    end process;

    avs_readdata <= img_data when rd_img = '1' else rd_reg;
end architecture rtl;
