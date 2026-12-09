-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- Camera pixel pipeline, feeder (clk domain): 28x28 block sums ->
-- network inputs -> nn_core, through an Avalon-MM master that Platform
-- Designer arbitrates with the HPS bridge. The Clash core is unchanged: the
-- master uses the same registers and double buffering as 'nncore'.
--
-- Per published frame, while feed = '1':
--   1. read nn_core N_INPUTS and FORMAT; unless they are GRID^2 inputs with
--      FRAC fractional bits, skip the frame and set 'mismatch'
--   1a. flat field (flat = '1'): every block sum s becomes
--        s' = min(floor(s * g / 2^13), 2^SUM_W - 1)
--      with its gain g (Q3.13, 8192 = 1.0) from the gain RAM, and lo/hi
--      below are the min/max of the corrected sums (a pre-pass over the
--      frame, 3 cycles per block). Calibration (cal_req, a white page in
--      front of the camera): on the next frame, whether or not feed is on,
--        g = min(floor(max * 2^13 / s), 65535)    (65535 if s = 0)
--      for every block (16-step division), so the corrected white page is
--      flat at the frame's largest sum; cal_busy until the 784 gains are
--      written. The HPS reads and writes the gains through g_* (cam_nn
--      FLAT_INDEX / FLAT_GAIN) to save and restore a calibration
--   2. per block sum s, invert and stretch to 8 bits (ink -> 255, paper -> 0)
--        v = floor(255 * min(max(hi - s, 0), r) / r),  r = max(hi - lo, min_range, 1)
--      with lo/hi = min/max of this frame, or black/white if manual = '1'
--      (8-step restoring division), clear it if v < threshold (background
--      that the stretch made look like ink; threshold 0 keeps every value),
--      and keep v in a local RAM, summing
--      S = sum v, SX = sum x * v, SY = sum y * v (x, y = 0 .. GRID - 1)
--      and the bounding box x0 .. x1, y0 .. y1 of the nonzero v
--   2a. scaling (scale = '1' and some v > 0; sw/include/cam_scale.h is the
--      bit-exact model): as MNIST, the longer side L = max(w, h) of the box
--      (w = x1 - x0 + 1, h = y1 - y0 + 1) becomes 20 pixels, aspect kept, the
--      box centred on 14. In 1/20 source pixel units output pixel k covers
--        [s_k, s_k + L),  s_k = 20 x0 + 10 w + (k - 14) L     (likewise y)
--      and with o_j = overlap of that interval with source pixel j (0 .. 20,
--      at most 3 per axis since L < 40)
--        v'(kx, ky) = floor((sum oy_i ox_j v(i, j) + floor(L^2 / 2)) / L^2)
--      (9 taps, 8-step division, ~24 cycles per pixel). v' goes to a second
--      RAM and replaces v below; S, SX, SY are summed again over v'
--   2b. centring (center = '1' and S > 0, else dx = dy = 0):
--        dx = GRID/2 - round(SX / S),  dy = GRID/2 - round(SY / S)
--      (round = floor((SX + floor(S/2)) / S), half up; 5-step division), so the
--      centre of mass moves to (14, 14) +- 0.5, where MNIST digits have it (an
--      MNIST test image is never moved);
--      the image becomes u(x, y) = v(x - dx, y - dy), 0 outside the grid
--   2d. no digit: the box is empty (no v > 0 after the threshold), its longer
--      side max(w, h) is below min_side (specks of noise; min_side 0 = never),
--      or the frame's contrast is low: frame max - min block sum below
--      min_contrast * 2^(SUM_W - 8) (min_contrast * 16 per sample, of 4095, times
--      the 2^(SUM_W - 12) samples of a block; 2^12 for 16x16 blocks; an empty
--      page whose faint shading the stretch would turn into ink; 0 = never).
--      The frame is still classified; the flag goes with the result (word 201
--      bit 30, no_digit), the HDMI panel shows a dash instead of the digit
--   2c. apply the training normalisation to u
--        q = floor((u / 252.45 + 0.01) * 2^FRAC + 0.5)   (as 'nncore mnist')
--      and write two inputs per INPUT_PACKED word into the FILL buffer
--   3. wait until nn_core is idle, read DONE_COUNT, START, wait until the run
--      is done, read its ten outputs (OUTPUT(buf, 0..9)), its ARGMAX, its
--      CYCLES (nn_cycles, for the HDMI info box) and DONE_COUNT again ('conflict' if it did not advance by exactly one:
--      someone else used the core)
--   2e. several digits (multi = '1', needs scale): while pass 1 runs, each
--      column x keeps whether it has ink and its first and last ink row.
--      Runs of columns with ink, separated by empty columns, are segments
--      (left to right, at most 4); a segment whose box (its columns, the ink
--      rows of those columns) has a longer side below min_side is dropped.
--      Each segment goes through 2a..3 on its own (right to left, so the
--      leftmost one ends in RESULT, the image copy and the scores): the scaler
--      reads only the segment's columns (a neighbour would reach into the 1.4x
--      wider output), then centring and an inference; digit and unsure of
--      each go into word 203. No segment: no digit (the frame is classified
--      once as without multi).
--   3a. unsure: while the ten scores are read, the largest m1 and the second
--      largest m2 (ties: m2 = m1) are kept; unsure if m1 - m2 < min_margin
--      (Q8.8 like the scores; 0 = never)
--   4. commit: seq, argmax, nn_buf, nn_count and the image copy change in the
--      same cycle. Image copy words (two banks of 256, the HDMI preview keeps
--      a copy through res_we/res_wa/res_wd):
--        0..195   the u values (what the network got), pixel 4w+b in bits 8b+7..8b
--        196..200 scores: output 2k in bits 15..0, 2k+1 in bits 31..16 of word 196+k
--        201      bit 31 valid, bit 30 no digit (see 2d), bits 29..25 dy, 24..20 dx
--                 (signed), bit 17 unsure (see 3a), bit 16 nn_core buffer, bits 15..0 argmax
--        202      bit 31 scaled, bits 28..24 y0, 20..16 x0, 12..8 h, 4..0 w
--                 (bounding box of v; 0 if not scaled)
--        203      several digits (2e): bit 31 multi, bits 30..28 count (0..4),
--                 bits 27..24 unsure per digit, bits 15..0 the digits, the
--                 leftmost in bits 3..0; 0 without multi
-- The image copy is double-buffered; img_addr/img_data read the committed one.
-- A frame takes ~12,000 cycles (~31,000 with scaling) plus the inference.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity cam_nn_feeder is
    generic(
        SUM_W : positive := 20;              -- block sum width (12 + 2 * BLOCK_LOG2)
        GRID  : positive := 28;
        FRAC  : natural  := 8                -- nn_core fractional bits, 0 .. 9
    );
    port(
        clk               : in  std_logic;
        rst               : in  std_logic;
        -- configuration
        feed              : in  std_logic;
        manual            : in  std_logic;
        center            : in  std_logic;
        scale             : in  std_logic;
        multi             : in  std_logic;              -- several digits side by side (2e)
        black             : in  unsigned(SUM_W - 1 downto 0);
        white             : in  unsigned(SUM_W - 1 downto 0);
        min_range         : in  unsigned(SUM_W - 1 downto 0);
        threshold         : in  unsigned(7 downto 0);
        min_side          : in  unsigned(4 downto 0);   -- no digit below this box side (0 = off)
        min_contrast      : in  unsigned(7 downto 0);   -- no digit below this frame contrast / 16 per sample (0 = off)
        flat              : in  std_logic;              -- apply the flat-field gains (1a)
        min_margin        : in  unsigned(15 downto 0);  -- unsure below this best - second score (3a, 0 = off)
        cal_req           : in  std_logic;              -- one-cycle pulse: calibrate on the next frame
        cal_busy          : out std_logic;
        g_we              : in  std_logic;              -- HPS access to the gains (ignored while calibrating)
        g_wa              : in  unsigned(9 downto 0);
        g_wd              : in  unsigned(15 downto 0);
        g_raddr           : in  unsigned(9 downto 0);
        g_rdata           : out unsigned(15 downto 0);
        gw_we             : out std_logic;              -- every gain write (calibration or HPS), for the HDMI copy
        gw_a              : out unsigned(9 downto 0);
        gw_d              : out unsigned(15 downto 0);
        lev_ready         : out std_logic;              -- one cycle: lev_min/max of the corrected frame (1a)
        lev_min           : out unsigned(SUM_W - 1 downto 0);
        lev_max           : out unsigned(SUM_W - 1 downto 0);
        -- frames (d5m_gray28)
        frm_ready         : in  std_logic;
        frm_bank          : in  std_logic;
        frm_min           : in  unsigned(SUM_W - 1 downto 0);
        frm_max           : in  unsigned(SUM_W - 1 downto 0);
        sum_bank          : out std_logic;
        sum_addr          : out unsigned(9 downto 0);
        sum_data          : in  unsigned(SUM_W - 1 downto 0);
        -- Avalon-MM master to nn_core (byte addresses)
        avm_address       : out std_logic_vector(13 downto 0);
        avm_read          : out std_logic;
        avm_write         : out std_logic;
        avm_writedata     : out std_logic_vector(31 downto 0);
        avm_readdata      : in  std_logic_vector(31 downto 0);
        avm_waitrequest   : in  std_logic;
        avm_readdatavalid : in  std_logic;
        -- results
        busy              : out std_logic;
        mismatch          : out std_logic;
        conflict          : out std_logic;   -- one-cycle pulse at commit
        seq               : out unsigned(31 downto 0);
        argmax            : out unsigned(15 downto 0);
        no_digit          : out std_logic;              -- the committed frame had no digit (2d)
        unsure            : out std_logic;              -- the committed frame's margin was small (3a)
        digits            : out std_logic_vector(31 downto 0);  -- committed word 203 (2e)
        nn_buf            : out std_logic;
        nn_count          : out unsigned(31 downto 0);
        nn_cycles         : out unsigned(31 downto 0);  -- CYCLES of the committed frame's last run
        img_addr          : in  unsigned(7 downto 0);
        img_data          : out std_logic_vector(31 downto 0);
        -- image copy write port (bank & word) and the committed bank, for the HDMI preview
        res_we            : out std_logic;
        res_wa            : out unsigned(8 downto 0);
        res_wd            : out std_logic_vector(31 downto 0);
        res_front         : out std_logic
    );
end entity cam_nn_feeder;

architecture rtl of cam_nn_feeder is
    constant NPIX : positive := GRID * GRID;
    constant N_W  : positive := SUM_W + 8;          -- 255 * d
    constant M_W  : positive := 24;                 -- moments: 31 * 255 * 1024 < 2^23
    constant MID  : natural  := GRID / 2;          -- MNIST centre of mass (14, 14)

    -- nn_core registers (byte addresses, nn/clash/NN/Engine.hs)
    constant A_CTRL    : natural := 16#0004#;
    constant A_STATUS  : natural := 16#0008#;
    constant A_NINPUTS : natural := 16#0010#;
    constant A_FORMAT  : natural := 16#0018#;
    constant A_ARGMAX0 : natural := 16#0020#;
    constant A_COUNT   : natural := 16#0028#;
    constant A_CYCLES  : natural := 16#001C#;
    constant A_OUTPUT  : natural := 16#2000#;   -- + 0x800 * buffer + 4 * output
    constant A_PACKED  : natural := 16#3000#;
    constant N_SCORES  : natural := 10;
    constant W_SCORES  : natural := NPIX / 4;     -- first score word (196)
    constant W_RESULT  : natural := W_SCORES + 5;
    constant W_BOX     : natural := W_SCORES + 6;
    constant W_DIGITS  : natural := W_SCORES + 7;
    constant MAX_SEG   : natural := 4;

    -- Training normalisation in exact integer arithmetic:
    -- v / 252.45 + 0.01 = (10000 v + 25245) / 2524500, + 0.5 = + 1262250 / 2524500.
    type norm_t is array (0 to 255) of unsigned(15 downto 0);
    function norm_table return norm_t is
        variable t : norm_t;
    begin
        for v in 0 to 255 loop
            t(v) := to_unsigned((2 ** FRAC * (10000 * v + 25245) + 1262250) / 2524500, 16);
        end loop;
        return t;
    end function;
    constant NORM : norm_t := norm_table;

    type img_ram_t is array (0 to 511) of std_logic_vector(31 downto 0);
    type v_ram_t is array (0 to NPIX - 1) of unsigned(7 downto 0);

    type state_t is (F_IDLE, F_BUS, F_BUS_WAIT, F_SETUP, F_RD, F_RD2, F_RD3, F_DIV, F_VST,
                     F_SEG, F_SEGK,
                     F_MM0, F_MM1, F_MM2, F_CAL0, F_CAL1, F_CAL2, F_CAL3,
                     F_SBOX, F_SPIX, F_SPIX2, F_SPIX3, F_STAP, F_SDR0, F_SDR1, F_SDS,
                     F_SDIV, F_SST,
                     F_CINIT, F_CDIV, F_SHIFT, F_P2A, F_P2B, F_P2C, F_PIX, F_COMMIT);
    type ovl_t is array (0 to 2) of natural range 0 to 20;

    -- flat-field corrected block sum: min(floor(s * g / 2^13), 2^SUM_W - 1)
    function corr(sv : unsigned; g : unsigned) return unsigned is
        variable p : unsigned(sv'length + 15 downto 0);
    begin
        p := sv * g;
        p := shift_right(p, 13);
        if p > 2 ** sv'length - 1 then
            return to_unsigned(2 ** sv'length - 1, sv'length);
        end if;
        return resize(p, sv'length);
    end function;

    function b2u(b : boolean) return std_logic is
    begin
        if b then return '1'; end if;
        return '0';
    end function;

    -- floor(s / 20), -1 for s < 0 (as cam_scale.h); s * 3277 / 2^16 is exact below 2048
    function div20(s : integer) return integer is
    begin
        if s < 0 then
            return -1;
        end if;
        return to_integer(shift_right(to_unsigned(s, 11) * to_unsigned(3277, 12), 16));
    end function;
    -- overlap of [s, s + len) with source pixel j ([20 j, 20 j + 20)), 0 outside the grid
    function overlap(s, len, j : integer) return natural is
        variable a, b : integer;
    begin
        if j < 0 or j >= GRID then
            return 0;
        end if;
        a := s;
        if 20 * j > a then a := 20 * j; end if;
        b := s + len;
        if 20 * j + 20 < b then b := 20 * j + 20; end if;
        if b > a then
            return b - a;
        end if;
        return 0;
    end function;
    type op_t is (OP_NIN, OP_FMT, OP_PIX, OP_IDLE, OP_CNT0, OP_START, OP_POLL, OP_OUT, OP_ARG, OP_CYC, OP_CNT1);

    signal state     : state_t := F_IDLE;
    signal op        : op_t := OP_NIN;
    signal m_read    : std_logic := '0';
    signal m_write   : std_logic := '0';
    signal m_addr    : std_logic_vector(13 downto 0) := (others => '0');
    signal m_wdata   : std_logic_vector(31 downto 0) := (others => '0');

    signal bank_l    : std_logic := '0';
    signal fmin_l    : unsigned(SUM_W - 1 downto 0) := (others => '0');
    signal fmax_l    : unsigned(SUM_W - 1 downto 0) := (others => '0');
    signal hi_s      : unsigned(SUM_W - 1 downto 0) := (others => '0');
    signal r_s       : unsigned(SUM_W - 1 downto 0) := (others => '1');
    signal pix       : natural range 0 to NPIX - 1 := 0;

    -- flat field (1a): gains Q3.13, two copies (feeder read, HPS read) written alike
    constant G_ONE   : natural := 8192;
    type gain_ram_t is array (0 to NPIX - 1) of unsigned(15 downto 0);
    signal gram      : gain_ram_t := (others => to_unsigned(G_ONE, 16));
    signal gram_h    : gain_ram_t := (others => to_unsigned(G_ONE, 16));
    signal g_q       : unsigned(15 downto 0) := to_unsigned(G_ONE, 16);
    signal cw_we     : std_logic := '0';                 -- calibration write, registered
    signal cw_a      : natural range 0 to NPIX - 1 := 0;
    signal cw_d      : unsigned(15 downto 0) := (others => '0');
    signal cal_pend  : std_logic := '0';
    signal cal_max   : unsigned(SUM_W - 1 downto 0) := (others => '0');
    signal crem      : unsigned(SUM_W + 13 downto 0) := (others => '0');
    signal cdiv      : unsigned(SUM_W + 28 downto 0) := (others => '0');
    signal cq        : unsigned(15 downto 0) := (others => '0');
    signal cstep     : natural range 0 to 15 := 0;
    signal s_c       : unsigned(SUM_W - 1 downto 0) := (others => '0');  -- corrected sum
    signal mm_lo     : unsigned(SUM_W - 1 downto 0) := (others => '0');
    signal mm_hi     : unsigned(SUM_W - 1 downto 0) := (others => '0');
    signal lev_rdy   : std_logic := '0';
    signal ox        : natural range 0 to GRID - 1 := 0;
    signal oy        : natural range 0 to GRID - 1 := 0;
    signal m_s       : unsigned(M_W - 1 downto 0) := (others => '0');
    signal m_x       : unsigned(M_W - 1 downto 0) := (others => '0');
    signal m_y       : unsigned(M_W - 1 downto 0) := (others => '0');
    signal cden      : unsigned(M_W - 1 downto 0) := (others => '0');
    signal cqx       : unsigned(4 downto 0) := (others => '0');
    signal cqy       : unsigned(4 downto 0) := (others => '0');
    signal dx        : signed(4 downto 0) := (others => '0');
    signal dy        : signed(4 downto 0) := (others => '0');
    signal vram      : v_ram_t;
    signal v_we      : std_logic := '0';
    signal v_wa      : natural range 0 to NPIX - 1 := 0;
    signal v_wd      : unsigned(7 downto 0) := (others => '0');
    signal v_ra      : natural range 0 to NPIX - 1 := 0;
    signal v_q       : unsigned(7 downto 0) := (others => '0');
    signal inb       : std_logic := '0';
    signal nrem      : unsigned(N_W - 1 downto 0) := (others => '0');
    signal dreg      : unsigned(N_W - 1 downto 0) := (others => '0');
    signal qv        : unsigned(7 downto 0) := (others => '0');
    signal step      : natural range 0 to 7 := 0;
    signal q_lo      : unsigned(15 downto 0) := (others => '0');
    signal imgw      : std_logic_vector(31 downto 0) := (others => '0');

    -- scaling (2a)
    signal bnz       : std_logic := '0';                 -- some v > 0
    signal bx0, bx1  : natural range 0 to GRID - 1 := 0;
    signal by0, by1  : natural range 0 to GRID - 1 := 0;
    signal bl        : natural range 0 to GRID := 0;     -- L = max(w, h)
    signal l2        : unsigned(9 downto 0) := (others => '0');
    signal basex     : natural range 0 to 1023 := 0;     -- 20 x0 + 10 w
    signal basey     : natural range 0 to 1023 := 0;
    signal csx, csy  : integer range -512 to 1535 := 0;  -- s_k of this pixel
    signal jb, ib    : integer range -1 to 63 := 0;      -- first source column / row
    signal ovx, ovy  : ovl_t := (others => 0);
    signal tap       : natural range 0 to 8 := 0;
    signal w1, w2    : unsigned(8 downto 0) := (others => '0');
    signal acc       : unsigned(17 downto 0) := (others => '0');
    signal use_s     : std_logic := '0';                 -- pass 2 reads the scaled image

    -- 2e: columns with ink and their first / last ink row; segments; results per digit
    type col_t is array (0 to GRID - 1) of natural range 0 to GRID - 1;
    type seg_t is array (0 to MAX_SEG - 1) of natural range 0 to GRID - 1;
    type dig_t is array (0 to MAX_SEG - 1) of unsigned(3 downto 0);
    signal colnz     : std_logic_vector(0 to GRID - 1) := (others => '0');
    signal coly0     : col_t := (others => 0);
    signal coly1     : col_t := (others => 0);
    signal sg_x0, sg_x1, sg_y0, sg_y1 : seg_t := (others => 0);
    signal nseg      : natural range 0 to MAX_SEG := 0;
    signal segk      : natural range 0 to MAX_SEG - 1 := 0;
    signal mact      : std_logic := '0';                 -- this frame is split into segments
    signal sx_c      : natural range 0 to GRID := 0;     -- column scan
    signal run       : std_logic := '0';
    signal rx0, ry0, ry1 : natural range 0 to GRID - 1 := 0;
    signal mx0, mx1  : natural range 0 to GRID - 1 := 0; -- columns the scaler may read
    signal dig_l     : dig_t := (others => (others => '0'));
    signal duns_l    : std_logic_vector(MAX_SEG - 1 downto 0) := (others => '0');
    signal digits_r  : std_logic_vector(31 downto 0) := (others => '0');
    signal sram      : v_ram_t;
    signal s_we      : std_logic := '0';
    signal s_wa      : natural range 0 to NPIX - 1 := 0;
    signal s_wd      : unsigned(7 downto 0) := (others => '0');
    signal s_q       : unsigned(7 downto 0) := (others => '0');

    signal c0        : unsigned(31 downto 0) := (others => '0');
    signal run_buf   : std_logic := '0';
    signal oidx      : natural range 0 to N_SCORES - 1 := 0;
    signal sc_lo     : std_logic_vector(15 downto 0) := (others => '0');
    signal arg_l     : unsigned(15 downto 0) := (others => '0');
    signal cnt_l     : unsigned(31 downto 0) := (others => '0');

    signal seq_r      : unsigned(31 downto 0) := (others => '0');
    signal arg_r      : unsigned(15 downto 0) := (others => '0');
    signal nodig      : std_logic := '0';                -- this frame: no digit (2d)
    signal nodig_r    : std_logic := '0';                -- committed
    signal sc_m1      : signed(15 downto 0) := (others => '0');  -- 3a: largest score so far
    signal sc_m2      : signed(15 downto 0) := (others => '0');  -- second largest
    signal uns_r      : std_logic := '0';                -- committed
    signal buf_r      : std_logic := '0';
    signal cnt_r      : unsigned(31 downto 0) := (others => '0');
    signal cyc_l      : unsigned(31 downto 0) := (others => '0');
    signal cyc_r      : unsigned(31 downto 0) := (others => '0');
    signal mismatch_r : std_logic := '0';
    signal conflict_r : std_logic := '0';

    signal img       : img_ram_t;
    signal img_we    : std_logic := '0';
    signal img_wa    : unsigned(8 downto 0) := (others => '0');
    signal img_wd    : std_logic_vector(31 downto 0) := (others => '0');
    signal img_q     : std_logic_vector(31 downto 0) := (others => '0');
    signal front     : std_logic := '0';
begin
    assert NPIX mod 4 = 0 and NPIX <= 1000 and GRID <= 32
        report "cam_nn_feeder: unsupported GRID" severity failure;

    process(clk)
        function bufn(b : std_logic) return natural is
        begin
            if b = '1' then return 1; else return 0; end if;
        end function;
        procedure rd_cmd(addr : natural) is
        begin
            m_read  <= '1';
            m_write <= '0';
            m_addr  <= std_logic_vector(to_unsigned(addr, 14));
            state   <= F_BUS;
        end procedure;
        procedure wr_cmd(addr : natural; data : std_logic_vector(31 downto 0)) is
        begin
            m_read  <= '0';
            m_write <= '1';
            m_addr  <= std_logic_vector(to_unsigned(addr, 14));
            m_wdata <= data;
            state   <= F_BUS;
        end procedure;

        procedure next_pix is
        begin
            pix <= pix + 1;
            if ox = GRID - 1 then
                ox <= 0;
                oy <= oy + 1;
            else
                ox <= ox + 1;
            end if;
        end procedure;

        variable hi, lo, r, s, d : unsigned(SUM_W - 1 downto 0);
        variable sx, sy : integer range -32 to 63;
        variable qn   : unsigned(15 downto 0);
        variable vt   : unsigned(7 downto 0);
        variable word : std_logic_vector(31 downto 0);
        variable bw, bh, ll : natural range 0 to GRID;
        variable wt   : natural range 0 to 400;
    begin
        if rising_edge(clk) then
            img_we     <= '0';
            v_we       <= '0';
            s_we       <= '0';
            conflict_r <= '0';
            cw_we      <= '0';
            lev_rdy    <= '0';
            if cal_req = '1' then
                cal_pend <= '1';
            end if;

            if rst = '1' then
                state      <= F_IDLE;
                op         <= OP_NIN;
                m_read     <= '0';
                m_write    <= '0';
                seq_r      <= (others => '0');
                arg_r      <= (others => '0');
                nodig_r    <= '0';
                uns_r      <= '0';
                cal_pend   <= '0';
                buf_r      <= '0';
                cnt_r      <= (others => '0');
                cyc_r      <= (others => '0');
                mismatch_r <= '0';
                front      <= '0';
            else
                case state is
                    when F_IDLE =>
                        if frm_ready = '1' and cal_pend = '1' then   -- 1a: calibrate on this frame
                            bank_l  <= frm_bank;
                            cal_max <= frm_max;
                            pix     <= 0;
                            state   <= F_CAL0;
                        elsif frm_ready = '1' and feed = '1' then
                            bank_l <= frm_bank;
                            fmin_l <= frm_min;
                            fmax_l <= frm_max;
                            op     <= OP_NIN;
                            rd_cmd(A_NINPUTS);
                        end if;

                    -- Command phase: hold the request until the interconnect takes it.
                    when F_BUS =>
                        if avm_waitrequest = '0' then
                            m_read  <= '0';
                            m_write <= '0';
                            if m_read = '1' then
                                state <= F_BUS_WAIT;
                            elsif op = OP_START then
                                op <= OP_POLL;
                                rd_cmd(A_STATUS);
                            elsif pix = NPIX - 1 then         -- last INPUT_PACKED write
                                op <= OP_IDLE;
                                rd_cmd(A_STATUS);
                            else
                                next_pix;
                                state <= F_P2A;
                            end if;
                        end if;

                    when F_BUS_WAIT =>
                        if avm_readdatavalid = '1' then
                            case op is
                                when OP_NIN =>
                                    if unsigned(avm_readdata) /= NPIX then
                                        mismatch_r <= '1';
                                        state      <= F_IDLE;
                                    else
                                        op <= OP_FMT;
                                        rd_cmd(A_FORMAT);
                                    end if;
                                when OP_FMT =>
                                    if unsigned(avm_readdata(7 downto 0)) /= FRAC then
                                        mismatch_r <= '1';
                                        state      <= F_IDLE;
                                    else
                                        mismatch_r <= '0';
                                        pix        <= 0;
                                        mm_lo      <= (others => '1');
                                        mm_hi      <= (others => '0');
                                        if flat = '1' then
                                            state <= F_MM0;      -- 1a: min/max of the corrected sums
                                        else
                                            state <= F_SETUP;
                                        end if;
                                    end if;
                                when OP_IDLE =>                 -- previous run must be done
                                    if avm_readdata(0) = '1' then
                                        rd_cmd(A_STATUS);
                                    else
                                        op <= OP_CNT0;
                                        rd_cmd(A_COUNT);
                                    end if;
                                when OP_CNT0 =>
                                    c0 <= unsigned(avm_readdata);
                                    op <= OP_START;
                                    wr_cmd(A_CTRL, x"00000001");
                                when OP_POLL =>                 -- wait for our run
                                    if avm_readdata(0) = '1' then
                                        rd_cmd(A_STATUS);
                                    else
                                        run_buf <= avm_readdata(2);
                                        oidx    <= 0;
                                        op      <= OP_OUT;
                                        rd_cmd(A_OUTPUT + 16#800# * bufn(avm_readdata(2)));
                                    end if;
                                when OP_OUT =>                  -- scores, two per image word
                                    -- 3a: the two largest scores (the first one starts both)
                                    if oidx = 0 then
                                        sc_m1 <= signed(avm_readdata(15 downto 0));
                                        sc_m2 <= to_signed(-32768, 16);
                                    elsif signed(avm_readdata(15 downto 0)) > sc_m1 then
                                        sc_m2 <= sc_m1;
                                        sc_m1 <= signed(avm_readdata(15 downto 0));
                                    elsif signed(avm_readdata(15 downto 0)) > sc_m2 then
                                        sc_m2 <= signed(avm_readdata(15 downto 0));
                                    end if;
                                    if oidx mod 2 = 0 then
                                        sc_lo <= avm_readdata(15 downto 0);
                                    else
                                        img_we <= '1';
                                        img_wa <= (not front) & to_unsigned(W_SCORES + oidx / 2, 8);
                                        img_wd <= avm_readdata(15 downto 0) & sc_lo;
                                    end if;
                                    if oidx = N_SCORES - 1 then
                                        op <= OP_ARG;
                                        rd_cmd(A_ARGMAX0 + 4 * bufn(run_buf));
                                    else
                                        oidx <= oidx + 1;
                                        rd_cmd(A_OUTPUT + 16#800# * bufn(run_buf) + 4 * (oidx + 1));
                                    end if;
                                when OP_ARG =>
                                    arg_l <= unsigned(avm_readdata(15 downto 0));
                                    op    <= OP_CYC;
                                    rd_cmd(A_CYCLES);
                                when OP_CYC =>
                                    cyc_l <= unsigned(avm_readdata);
                                    op    <= OP_CNT1;
                                    rd_cmd(A_COUNT);
                                when OP_CNT1 =>
                                    -- the result word lands in the RAM in the commit cycle
                                    cnt_l  <= unsigned(avm_readdata);
                                    img_we <= '1';
                                    img_wa <= (not front) & to_unsigned(W_RESULT, 8);
                                    img_wd <= x"8000" & std_logic_vector(arg_l);
                                    img_wd(29 downto 25) <= std_logic_vector(dy);
                                    img_wd(24 downto 20) <= std_logic_vector(dx);
                                    img_wd(30) <= nodig;
                                    img_wd(17) <= b2u(resize(sc_m1, 17) - resize(sc_m2, 17) < resize(signed('0' & min_margin), 18));
                                    img_wd(16) <= run_buf;
                                    -- 2e: keep this segment's digit; the next one (to the left) or commit
                                    dig_l(segk)  <= arg_l(3 downto 0);
                                    duns_l(segk) <= b2u(resize(sc_m1, 17) - resize(sc_m2, 17) < resize(signed('0' & min_margin), 18));
                                    if mact = '1' and segk > 0 then
                                        segk  <= segk - 1;
                                        bx0   <= sg_x0(segk - 1);
                                        bx1   <= sg_x1(segk - 1);
                                        by0   <= sg_y0(segk - 1);
                                        by1   <= sg_y1(segk - 1);
                                        mx0   <= sg_x0(segk - 1);
                                        mx1   <= sg_x1(segk - 1);
                                        bnz   <= '1';
                                        state <= F_SBOX;
                                    else
                                        state <= F_COMMIT;
                                    end if;
                                when others =>
                                    state <= F_IDLE;
                            end case;
                        end if;

                    when F_SETUP =>
                        if manual = '1' then
                            hi := white;
                            lo := black;
                        else
                            hi := fmax_l;
                            lo := fmin_l;
                        end if;
                        if hi > lo then
                            r := hi - lo;
                        else
                            r := (others => '0');
                        end if;
                        if r < min_range then
                            r := min_range;
                        end if;
                        if r = 0 then
                            r := to_unsigned(1, SUM_W);
                        end if;
                        hi_s  <= hi;
                        r_s   <= r;
                        pix   <= 0;
                        ox    <= 0;
                        oy    <= 0;
                        m_s   <= (others => '0');
                        m_x   <= (others => '0');
                        m_y   <= (others => '0');
                        bnz   <= '0';
                        colnz <= (others => '0');
                        mact  <= '0';
                        state <= F_RD;

                    when F_RD =>                                -- block sum RAM latency
                        state <= F_RD2;

                    when F_RD2 =>                               -- 1a: corrected sum
                        if flat = '1' then
                            s_c <= corr(sum_data, g_q);
                        else
                            s_c <= sum_data;
                        end if;
                        state <= F_RD3;

                    when F_RD3 =>
                        s := s_c;
                        if s >= hi_s then
                            d := (others => '0');
                        elsif hi_s - s >= r_s then
                            d := r_s;
                        else
                            d := hi_s - s;
                        end if;
                        nrem  <= shift_left(resize(d, N_W), 8) - resize(d, N_W);
                        dreg  <= shift_left(resize(r_s, N_W), 7);
                        qv    <= (others => '0');
                        step  <= 0;
                        state <= F_DIV;

                    -- 1a: pre-pass, min/max of the corrected sums (3 cycles per block)
                    when F_MM0 =>                               -- RAM latency
                        state <= F_MM1;
                    when F_MM1 =>
                        s_c   <= corr(sum_data, g_q);
                        state <= F_MM2;
                    when F_MM2 =>
                        lo := mm_lo;
                        hi := mm_hi;
                        if s_c < lo then lo := s_c; end if;
                        if s_c > hi then hi := s_c; end if;
                        mm_lo <= lo;
                        mm_hi <= hi;
                        if pix = NPIX - 1 then
                            fmin_l  <= lo;
                            fmax_l  <= hi;
                            lev_rdy <= '1';
                            pix     <= 0;
                            state   <= F_SETUP;
                        else
                            pix   <= pix + 1;
                            state <= F_MM0;
                        end if;

                    -- 1a: calibration, g = min(floor(max * 2^13 / s), 65535) per block
                    when F_CAL0 =>                              -- RAM latency
                        state <= F_CAL1;
                    when F_CAL1 =>
                        crem  <= shift_left(resize(cal_max, SUM_W + 14), 13);
                        cdiv  <= shift_left(resize(sum_data, SUM_W + 29), 15);
                        cq    <= (others => '0');
                        cstep <= 0;
                        if sum_data = 0 or
                           shift_left(resize(cal_max, SUM_W + 29), 13) >= shift_left(resize(sum_data, SUM_W + 29), 16) then
                            cq    <= (others => '1');           -- gain 8 or more: clamp
                            state <= F_CAL3;
                        else
                            state <= F_CAL2;
                        end if;
                    when F_CAL2 =>                              -- one quotient bit per cycle
                        if resize(crem, SUM_W + 29) >= cdiv then
                            crem <= resize(resize(crem, SUM_W + 29) - cdiv, SUM_W + 14);
                            cq   <= cq(14 downto 0) & '1';
                        else
                            cq   <= cq(14 downto 0) & '0';
                        end if;
                        cdiv <= shift_right(cdiv, 1);
                        if cstep = 15 then
                            state <= F_CAL3;
                        else
                            cstep <= cstep + 1;
                        end if;
                    when F_CAL3 =>
                        cw_we <= '1';
                        cw_a  <= pix;
                        cw_d  <= cq;
                        if pix = NPIX - 1 then
                            cal_pend <= '0';
                            pix      <= 0;
                            state    <= F_IDLE;
                        else
                            pix   <= pix + 1;
                            state <= F_CAL0;
                        end if;

                    when F_DIV =>                               -- one quotient bit per cycle
                        if nrem >= dreg then
                            nrem <= nrem - dreg;
                            qv   <= qv(6 downto 0) & '1';
                        else
                            qv   <= qv(6 downto 0) & '0';
                        end if;
                        dreg <= shift_right(dreg, 1);
                        if step = 7 then
                            state <= F_VST;
                        else
                            step <= step + 1;
                        end if;

                    -- pass 1: background threshold, keep v, sum the moments
                    when F_VST =>
                        if qv < threshold then
                            vt := (others => '0');
                        else
                            vt := qv;
                        end if;
                        v_we <= '1';
                        v_wa <= pix;
                        v_wd <= vt;
                        m_s  <= m_s + vt;
                        m_x  <= m_x + resize(to_unsigned(ox, 5) * vt, M_W);
                        m_y  <= m_y + resize(to_unsigned(oy, 5) * vt, M_W);
                        if vt /= 0 then                     -- bounding box (row-major scan)
                            if bnz = '0' then
                                bx0 <= ox;
                                bx1 <= ox;
                                by0 <= oy;
                            else
                                if ox < bx0 then bx0 <= ox; end if;
                                if ox > bx1 then bx1 <= ox; end if;
                            end if;
                            by1 <= oy;
                            bnz <= '1';
                            if colnz(ox) = '0' then                 -- 2e: first ink row of the column
                                coly0(ox) <= oy;
                            end if;
                            coly1(ox) <= oy;
                            colnz(ox) <= '1';
                        end if;
                        if pix = NPIX - 1 then
                            if multi = '1' and scale = '1' then
                                sx_c  <= 0;
                                run   <= '0';
                                nseg  <= 0;
                                state <= F_SEG;
                            else
                                state <= F_SBOX;
                            end if;
                        else
                            next_pix;
                            state <= F_RD;
                        end if;

                    -- 2e: runs of columns with ink -> segments (one column per cycle)
                    when F_SEG =>
                        if sx_c < GRID and colnz(sx_c) = '1' then
                            if run = '0' then
                                rx0 <= sx_c;
                                ry0 <= coly0(sx_c);
                                ry1 <= coly1(sx_c);
                                run <= '1';
                            else
                                if coly0(sx_c) < ry0 then ry0 <= coly0(sx_c); end if;
                                if coly1(sx_c) > ry1 then ry1 <= coly1(sx_c); end if;
                            end if;
                        elsif run = '1' then                    -- the run ended at sx_c - 1
                            run <= '0';
                            bw := sx_c - rx0;
                            bh := ry1 - ry0 + 1;
                            if bw > bh then ll := bw; else ll := bh; end if;
                            if ll >= to_integer(min_side) and nseg < MAX_SEG then
                                sg_x0(nseg) <= rx0;
                                sg_x1(nseg) <= sx_c - 1;
                                sg_y0(nseg) <= ry0;
                                sg_y1(nseg) <= ry1;
                                nseg        <= nseg + 1;
                            end if;
                        end if;
                        if sx_c = GRID then
                            state <= F_SEGK;
                        else
                            sx_c <= sx_c + 1;
                        end if;

                    when F_SEGK =>                              -- first segment: the rightmost
                        dig_l  <= (others => (others => '0'));
                        duns_l <= (others => '0');
                        if nseg = 0 then
                            mact  <= '0';                       -- no segment: as without multi
                            bnz   <= '0';
                            state <= F_SBOX;
                        else
                            mact  <= '1';
                            segk  <= nseg - 1;
                            bx0   <= sg_x0(nseg - 1);
                            bx1   <= sg_x1(nseg - 1);
                            by0   <= sg_y0(nseg - 1);
                            by1   <= sg_y1(nseg - 1);
                            mx0   <= sg_x0(nseg - 1);
                            mx1   <= sg_x1(nseg - 1);
                            state <= F_SBOX;
                        end if;

                    -- 2a: scale the box to 20 pixels (longer side) into the second RAM
                    when F_SBOX =>
                        img_we <= '1';                          -- image word 202: the box
                        img_wa <= (not front) & to_unsigned(W_BOX, 8);
                        img_wd <= (others => '0');
                        -- 2d: no digit if no ink, or the box's longer side is below min_side
                        nodig <= '1';
                        if bnz = '1' and fmax_l >= fmin_l
                           and fmax_l - fmin_l >= shift_left(resize(min_contrast, SUM_W), SUM_W - 8) then
                            bw := bx1 - bx0 + 1;
                            bh := by1 - by0 + 1;
                            if bw > bh then ll := bw; else ll := bh; end if;
                            if ll >= to_integer(min_side) then
                                nodig <= '0';
                            end if;
                        end if;
                        if scale = '1' and bnz = '1' then
                            bw := bx1 - bx0 + 1;
                            bh := by1 - by0 + 1;
                            if bw > bh then ll := bw; else ll := bh; end if;
                            bl    <= ll;
                            l2    <= to_unsigned(ll * ll, 10);
                            basex <= 20 * bx0 + 10 * bw;
                            basey <= 20 * by0 + 10 * bh;
                            img_wd(31) <= '1';
                            img_wd(28 downto 24) <= std_logic_vector(to_unsigned(by0, 5));
                            img_wd(20 downto 16) <= std_logic_vector(to_unsigned(bx0, 5));
                            img_wd(12 downto 8)  <= std_logic_vector(to_unsigned(bh, 5));
                            img_wd(4 downto 0)   <= std_logic_vector(to_unsigned(bw, 5));
                            m_s   <= (others => '0');
                            m_x   <= (others => '0');
                            m_y   <= (others => '0');
                            pix   <= 0;
                            ox    <= 0;
                            oy    <= 0;
                            use_s <= '1';
                            state <= F_SPIX;
                        else
                            use_s <= '0';
                            state <= F_CINIT;
                        end if;

                    when F_SPIX =>                              -- s_k of this output pixel
                        csx   <= basex + (ox - MID) * bl;
                        csy   <= basey + (oy - MID) * bl;
                        acc   <= (others => '0');
                        w1    <= (others => '0');
                        w2    <= (others => '0');
                        state <= F_SPIX2;

                    when F_SPIX2 =>
                        jb    <= div20(csx);
                        ib    <= div20(csy);
                        state <= F_SPIX3;

                    when F_SPIX3 =>
                        for t in 0 to 2 loop
                            ovx(t) <= overlap(csx, bl, jb + t);
                            ovy(t) <= overlap(csy, bl, ib + t);
                        end loop;
                        tap   <= 0;
                        state <= F_STAP;

                    -- one tap per cycle into the v RAM; its value comes back 2 cycles later
                    when F_STAP =>
                        wt := ovy(tap / 3) * ovx(tap mod 3);
                        if mact = '1' and (jb + tap mod 3 < mx0 or jb + tap mod 3 > mx1) then
                            wt := 0;                            -- 2e: only the segment's columns
                        end if;
                        if wt /= 0 then
                            v_ra <= (ib + tap / 3) * GRID + jb + tap mod 3;
                            w1   <= to_unsigned(wt, 9);
                        else
                            w1   <= (others => '0');
                        end if;
                        w2  <= w1;
                        acc <= acc + w2 * v_q;
                        if tap = 8 then
                            state <= F_SDR0;
                        else
                            tap <= tap + 1;
                        end if;

                    when F_SDR0 =>
                        w1    <= (others => '0');
                        w2    <= w1;
                        acc   <= acc + w2 * v_q;
                        state <= F_SDR1;

                    when F_SDR1 =>
                        w2    <= w1;
                        acc   <= acc + w2 * v_q;
                        state <= F_SDS;

                    when F_SDS =>                               -- (acc + L^2/2) / L^2 < 256
                        nrem  <= resize(acc, N_W) + resize(shift_right(l2, 1), N_W);
                        dreg  <= shift_left(resize(l2, N_W), 7);
                        qv    <= (others => '0');
                        step  <= 0;
                        state <= F_SDIV;

                    when F_SDIV =>
                        if nrem >= dreg then
                            nrem <= nrem - dreg;
                            qv   <= qv(6 downto 0) & '1';
                        else
                            qv   <= qv(6 downto 0) & '0';
                        end if;
                        dreg <= shift_right(dreg, 1);
                        if step = 7 then
                            state <= F_SST;
                        else
                            step <= step + 1;
                        end if;

                    when F_SST =>                               -- keep v', moments of v'
                        s_we <= '1';
                        s_wa <= pix;
                        s_wd <= qv;
                        m_s  <= m_s + qv;
                        m_x  <= m_x + resize(to_unsigned(ox, 5) * qv, M_W);
                        m_y  <= m_y + resize(to_unsigned(oy, 5) * qv, M_W);
                        if pix = NPIX - 1 then
                            state <= F_CINIT;
                        else
                            next_pix;
                            state <= F_SPIX;
                        end if;

                    when F_CINIT =>                             -- round(SX / S), round(SY / S)
                        cden  <= shift_left(m_s, 4);
                        m_x   <= m_x + shift_right(m_s, 1);
                        m_y   <= m_y + shift_right(m_s, 1);
                        step  <= 0;
                        state <= F_CDIV;

                    when F_CDIV =>
                        if m_x >= cden then
                            m_x <= m_x - cden;
                            cqx <= cqx(3 downto 0) & '1';
                        else
                            cqx <= cqx(3 downto 0) & '0';
                        end if;
                        if m_y >= cden then
                            m_y <= m_y - cden;
                            cqy <= cqy(3 downto 0) & '1';
                        else
                            cqy <= cqy(3 downto 0) & '0';
                        end if;
                        cden <= shift_right(cden, 1);
                        if step = 4 then
                            state <= F_SHIFT;
                        else
                            step <= step + 1;
                        end if;

                    when F_SHIFT =>
                        if center = '1' and m_s /= 0 then
                            dx <= to_signed(MID - to_integer(cqx), 5);
                            dy <= to_signed(MID - to_integer(cqy), 5);
                        else
                            dx <= (others => '0');
                            dy <= (others => '0');
                        end if;
                        pix   <= 0;
                        ox    <= 0;
                        oy    <= 0;
                        state <= F_P2A;

                    -- pass 2: u(x, y) = v(x - dx, y - dy)
                    when F_P2A =>
                        sx := ox - to_integer(dx);
                        sy := oy - to_integer(dy);
                        if sx >= 0 and sx < GRID and sy >= 0 and sy < GRID then
                            v_ra <= sy * GRID + sx;
                            inb  <= '1';
                        else
                            inb  <= '0';
                        end if;
                        state <= F_P2B;

                    when F_P2B =>                               -- v RAM latency
                        state <= F_P2C;

                    when F_P2C =>
                        if inb = '1' and use_s = '1' then
                            qv <= s_q;
                        elsif inb = '1' then
                            qv <= v_q;
                        else
                            qv <= (others => '0');
                        end if;
                        state <= F_PIX;

                    when F_PIX =>
                        qn   := NORM(to_integer(qv));
                        word := std_logic_vector(qv) & imgw(31 downto 8);
                        imgw <= word;
                        if pix mod 4 = 3 then
                            img_we <= '1';
                            img_wa <= (not front) & to_unsigned(pix / 4, 8);
                            img_wd <= word;
                        end if;
                        if pix mod 2 = 0 then
                            q_lo  <= qn;
                            next_pix;
                            state <= F_P2A;
                        else
                            op <= OP_PIX;
                            wr_cmd(A_PACKED + 4 * (pix / 2),
                                   std_logic_vector(qn) & std_logic_vector(q_lo));
                        end if;

                    when F_COMMIT =>
                        -- 2e: word 203 (bank not yet switched: front flips with this cycle)
                        img_we <= '1';
                        img_wa <= (not front) & to_unsigned(W_DIGITS, 8);
                        img_wd <= (others => '0');
                        if mact = '1' then
                            img_wd(31) <= '1';
                            img_wd(30 downto 28) <= std_logic_vector(to_unsigned(nseg, 3));
                            img_wd(27 downto 24) <= duns_l;
                            for k in 0 to MAX_SEG - 1 loop
                                if k < nseg then
                                    img_wd(4 * k + 3 downto 4 * k) <= std_logic_vector(dig_l(k));
                                end if;
                            end loop;
                        end if;
                        digits_r <= (others => '0');
                        if mact = '1' then
                            digits_r(31) <= '1';
                            digits_r(30 downto 28) <= std_logic_vector(to_unsigned(nseg, 3));
                            digits_r(27 downto 24) <= duns_l;
                            for k in 0 to MAX_SEG - 1 loop
                                if k < nseg then
                                    digits_r(4 * k + 3 downto 4 * k) <= std_logic_vector(dig_l(k));
                                end if;
                            end loop;
                        end if;
                        seq_r <= seq_r + 1;
                        arg_r <= arg_l;
                        nodig_r <= nodig;
                        uns_r   <= b2u(resize(sc_m1, 17) - resize(sc_m2, 17) < resize(signed('0' & min_margin), 18));
                        buf_r <= run_buf;
                        cnt_r <= cnt_l;
                        cyc_r <= cyc_l;
                        front <= not front;
                        if cnt_l /= c0 + 1 then
                            conflict_r <= '1';
                        end if;
                        state <= F_IDLE;
                end case;
            end if;
        end if;
    end process;

    v_ram : process(clk)
    begin
        if rising_edge(clk) then
            if v_we = '1' then
                vram(v_wa) <= v_wd;
            end if;
            v_q <= vram(v_ra);
        end if;
    end process;

    s_ram : process(clk)                                -- scaled image v' (2a)
    begin
        if rising_edge(clk) then
            if s_we = '1' then
                sram(s_wa) <= s_wd;
            end if;
            s_q <= sram(v_ra);
        end if;
    end process;

    img_ram : process(clk)
    begin
        if rising_edge(clk) then
            if img_we = '1' then
                img(to_integer(img_wa)) <= img_wd;
            end if;
            img_q <= img(to_integer(front & img_addr));
        end if;
    end process;

    -- 1a: gain RAMs (feeder copy read at pix, HPS copy at g_raddr; calibration writes
    -- win over HPS writes)
    gain_ram : process(clk)
    begin
        if rising_edge(clk) then
            gw_we <= '0';
            if cw_we = '1' then
                gw_we <= '1';
                gw_a  <= to_unsigned(cw_a, 10);
                gw_d  <= cw_d;
            elsif g_we = '1' and cal_pend = '0' and to_integer(g_wa) < NPIX then
                gw_we <= '1';
                gw_a  <= g_wa;
                gw_d  <= g_wd;
            end if;
            if cw_we = '1' then
                gram(cw_a)   <= cw_d;
                gram_h(cw_a) <= cw_d;
            elsif g_we = '1' and cal_pend = '0' and to_integer(g_wa) < NPIX then
                gram(to_integer(g_wa))   <= g_wd;
                gram_h(to_integer(g_wa)) <= g_wd;
            end if;
            g_q <= gram(pix);
            if to_integer(g_raddr) < NPIX then
                g_rdata <= gram_h(to_integer(g_raddr));
            else
                g_rdata <= (others => '0');
            end if;
        end if;
    end process;
    cal_busy          <= cal_pend;
    lev_ready         <= lev_rdy;
    lev_min           <= fmin_l;
    lev_max           <= fmax_l;

    sum_bank          <= bank_l;
    sum_addr          <= to_unsigned(pix, 10);
    avm_address       <= m_addr;
    avm_read          <= m_read;
    avm_write         <= m_write;
    avm_writedata     <= m_wdata;
    busy              <= '0' when state = F_IDLE else '1';
    mismatch          <= mismatch_r;
    conflict          <= conflict_r;
    seq               <= seq_r;
    argmax            <= arg_r;
    no_digit          <= nodig_r;
    unsure            <= uns_r;
    digits            <= digits_r;
    nn_buf            <= buf_r;
    nn_count          <= cnt_r;
    nn_cycles         <= cyc_r;
    img_data          <= img_q;
    res_we            <= img_we;
    res_wa            <= img_wa;
    res_wd            <= img_wd;
    res_front         <= front;
end architecture rtl;
