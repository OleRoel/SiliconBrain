-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- Whole-image digit search (CTRL.SEARCH): every window of the five-level
-- pyramid of d5m_levels goes through nn_core (an 11-output network, output 10
-- = background); the windows that show a digit are merged into a list of at
-- most MAX_DETS detections. pytorch/search/scripts/hw_model.py is the
-- bit-exact model (search order, arithmetic, merging).
--
-- Windows: 28 x 28 blocks of a level, origins (in blocks) off + i * stride,
-- up to PAD blocks over the frame edge (outside = paper); per level
--   B  = 24, 16, 8, 4, 2 (level 0..4), stride 2, 2, 4, 4, 5 blocks
--   n  = span / stride + 1, off = (span - (n - 1) stride) / 2 - PAD,
--   span = frame / B - 28 + 2 PAD     (search_lib.positions)
-- in this order: level 0 first, rows top to bottom, windows left to right.
--
-- Four stages run at the same time on different windows:
--   A  reads the 784 blocks of a window (eight neighbours of a row per
--      cycle, the last four of a row alone: 112 cycles) into one of NWB
--      window buffers, with lo / hi = min / max of the blocks inside the
--      frame. low = hi - lo < MIN_CONTRAST: the window is skipped (paper);
--      so is one whose centre (the middle 2 CENTER_H x 2 CENTER_H blocks) has
--      no ink: 2 (hi - lo_c) < hi - lo, lo_c = min of the centre blocks inside
--      the frame (none inside: skipped). A digit the network reports sits in
--      the window's middle; on the real sheets and the test scenes this costs
--      no detection and saves about 30 % of the network runs.
--      Otherwise r = max(hi - lo, MIN_RANGE), m = floor(255 * 2^16 / r) (ROM)
--   B  per block d = min(hi - x, r) (0 outside the frame), v = (d * m) >> 16,
--      0 if v < threshold, q = NORM(v) (the training normalisation, Q8.8, as
--      cam_nn_feeder 2c); PACK q per word into one of two output buffers
--      (784 / PACK words each), so B fills one while C writes the other to the core
--   C  the Avalon-MM master: writes these words to nn_core's INPUT_PACKED
--      (PACK = 2) or INPUT_PACKED4 (PACK = 4) (FILL buffer), waits until the core has read the inputs of the window
--      before (STATUS.READY) and STARTs it with OVERLAP, so two windows are in
--      the core at a time. START k also says that window k - 2 is finished: its
--      11 outputs are read next, one per cycle (they stay until those of k
--      arrive, at least some 200 cycles later). STATUS is read a few
--      words before the end of the writes: about when the core becomes READY.
--      (A core without OVERLAP never shows READY and gets its START when idle.)
--   D  evaluates and merges a window while C writes the next one: argmax a,
--      margin = best - second best (equal: 0). a /= 10 and margin >= min_margin: a candidate, box centre ((x0 + 14) B, (y0 + 14) B),
--      size 20 B, merged online: it conflicts with a listed detection if
--      2 |dx| < max(sizes) and 2 |dy| < max(sizes); a conflicting detection
--      with a margin >= its own, or a larger one (earlier level) with at least
--      half its margin (the candidate is likely part of that larger digit),
--      drops it, else it replaces all conflicting
--      ones; a full list loses its weakest entry to a stronger candidate
--      (one list entry per cycle, then the update).
-- A search starts at a frame end (frame_pulse) while enable = '1' and runs
-- to its end; then the list is published (seq, count, det_a/det_b) and the
-- next frame end starts the next search. Before each search C checks that
-- the core has 784 inputs, 11 outputs and FRAC fractional bits, with PACK = 4
-- also FEATURES bit 0 (INPUT_PACKED4: an nn_core of 8 bits) ('mismatch').
--
-- PACK = 4 (FRAC = 7, Q1.7): four blocks per cycle through B and C instead of two;
-- NORM(255) = 127. Such a network's scores have a unit of their own:
-- one step is 2^SCORE_SHL / 256, so margins are shifted left by SCORE_SHL
-- and everything outside (min_margin, det_b, dbg_margin) stays Q8.8.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.cam_search_pkg.all;

entity cam_search is
    generic(
        FRAC         : natural := 8;        -- nn_core's fractional bits (7 with PACK = 4)
        PACK         : positive := 2;       -- inputs per bus word: 2 of 16 bits or 4 of 8 bits
        SCORE_SHL    : natural := 0;        -- a step of the core's outputs = 2^SCORE_SHL / 256
        PAD          : natural := 7;
        MIN_CONTRAST : natural := 256;      -- of 1023
        MIN_RANGE    : natural := 16;
        CENTER_H     : natural := 8;        -- 0: no centre check
        MAX_DETS     : positive := 48          -- at most 64 (DET_INDEX, 6 bits)
    );
    port(
        clk          : in  std_logic;
        rst          : in  std_logic;
        enable       : in  std_logic;
        frame_pulse  : in  std_logic;
        threshold    : in  unsigned(7 downto 0);
        min_margin   : in  unsigned(15 downto 0);
        -- pyramid (d5m_levels): blocks x .. x + 7 of row y, two cycles after the address
        lv_lvl       : out natural range 0 to 4;
        lv_y         : out natural range 0 to 255;
        lv_x         : out integer range -16 to 511;
        lv_data      : in  lv8_t;
        -- Avalon-MM master (nn_core)
        avm_address       : out std_logic_vector(13 downto 0);
        avm_read          : out std_logic;
        avm_write         : out std_logic;
        avm_writedata     : out std_logic_vector(31 downto 0);
        avm_readdata      : in  std_logic_vector(31 downto 0);
        avm_waitrequest   : in  std_logic;
        avm_readdatavalid : in  std_logic;
        -- status and the published list
        busy         : out std_logic;
        mismatch     : out std_logic;
        seq          : out unsigned(31 downto 0);   -- searches finished
        n_dets       : out unsigned(6 downto 0);
        n_run        : out unsigned(15 downto 0);   -- windows through the network
        cycles       : out unsigned(31 downto 0);   -- clk cycles of the last search
        det_idx      : in  natural range 0 to MAX_DETS - 1;
        det_a        : out std_logic_vector(31 downto 0); -- [31] valid, [30:28] level,
                                                          -- [27:24] digit, [21:11] cy, [10:0] cx
        det_b        : out std_logic_vector(31 downto 0); -- [15:0] margin
        dets_flat    : out std_logic_vector(MAX_DETS * 30 - 1 downto 0); -- the list for the HDMI boxes:
                                                     -- entry e: [29] valid, [28:25] digit,
                                                     -- [24:22] level, [21:11] cy, [10:0] cx
        -- testbench: one pulse per window through the network, in order
        dbg_valid    : out std_logic;
        dbg_arg      : out unsigned(3 downto 0);
        dbg_margin   : out unsigned(16 downto 0)
    );
end entity cam_search;

architecture rtl of cam_search is
    -- the few multipliers here in logic: nn_core needs every DSP block of its clock region
    attribute multstyle : string;
    attribute multstyle of rtl : architecture is "logic";
    constant GRID : positive := 28;
    constant NPIX : positive := GRID * GRID;
    constant NW   : positive := NPIX / PACK;        -- packed words
    constant QW   : positive := 32 / PACK;          -- bits per input
    constant SPW  : positive := 8 / PACK;           -- output words per window buffer word
    constant A_IN : natural  := 16#3000# + 16#800# * boolean'pos(PACK = 4);   -- INPUT_PACKED / INPUT_PACKED4
    constant NCHK : natural  := 2 + boolean'pos(PACK = 4);                    -- last check of C_CHK
    constant GPR  : positive := (GRID + 7) / 8;     -- groups of eight blocks per window row (A reads one per
                                                    -- cycle; the last one of a row is half outside the window)
    constant NG   : positive := GRID * GPR;         -- groups per window
    constant NWB  : positive := 8;                  -- window buffers
    constant WBA  : positive := 128;                -- words per window buffer: row * GPR + group
    constant BG   : natural := 10;
    constant NOUT : natural := 11;

    type nat5_t is array (0 to 4) of natural;
    type int5_t is array (0 to 4) of integer;
    constant LB  : nat5_t := (24, 16, 8, 4, 2);
    constant LNX : nat5_t := (26, 40, 80, 160, 320);
    constant LNY : nat5_t := (20, 30, 60, 120, 240);
    constant LST : nat5_t := (2, 2, 4, 4, 5);

    function cnt(npx, b, st : natural) return natural is
    begin
        return (npx / b - GRID + 2 * PAD) / st + 1;
    end function;
    function off(npx, b, st : natural) return integer is
        variable span, n : integer;
    begin
        span := npx / b - GRID + 2 * PAD;
        n    := span / st + 1;
        return (span - (n - 1) * st) / 2 - PAD;
    end function;
    function cnts(npx : natural) return nat5_t is
        variable r : nat5_t;
    begin
        for l in 0 to 4 loop r(l) := cnt(npx, LB(l), LST(l)); end loop;
        return r;
    end function;
    function offs(npx : natural) return int5_t is
        variable r : int5_t;
    begin
        for l in 0 to 4 loop r(l) := off(npx, LB(l), LST(l)); end loop;
        return r;
    end function;
    constant LCX : nat5_t := cnts(640);
    constant LCY : nat5_t := cnts(480);
    constant LOX : int5_t := offs(640);
    constant LOY : int5_t := offs(480);

    -- m = floor(255 * 2^16 / r), r = 0 .. 1023
    type m_rom_t is array (0 to 1023) of unsigned(19 downto 0);
    function m_table return m_rom_t is
        variable t : m_rom_t;
    begin
        t(0) := (others => '0');
        for r in 1 to 1023 loop
            t(r) := to_unsigned((255 * 65536) / r, 20);
        end loop;
        return t;
    end function;
    constant M_ROM : m_rom_t := m_table;

    type norm_t is array (0 to 255) of unsigned(QW - 1 downto 0);
    function norm_table return norm_t is
        variable t : norm_t;
        variable q : natural;
    begin
        for v in 0 to 255 loop
            if PACK = 4 then                        -- 127 (v / 252.45 + 0.01) / 1.0201: full scale
                q := (254 * (10000 * v + 25245) + 2575245) / 5150490;
            else
                q := (2 ** FRAC * (10000 * v + 25245) + 1262250) / 2524500;
            end if;
            t(v) := to_unsigned(q, QW);
        end loop;
        return t;
    end function;
    constant NORM : norm_t := norm_table;

    -- window buffers: word row * GPR + g = blocks 8g .. 8g + 7 of the row (11 bit each at
    -- 11 j, bit 10 = inside the frame and the window)
    type wb_t is array (0 to NWB * WBA - 1) of std_logic_vector(87 downto 0);
    signal wb           : wb_t;
    signal wb_we        : std_logic := '0';
    signal wb_wa        : natural range 0 to NWB * WBA - 1 := 0;
    signal wb_wd        : std_logic_vector(87 downto 0) := (others => '0');
    signal wb_ra        : natural range 0 to NWB * WBA - 1 := 0;
    signal wb_q         : std_logic_vector(87 downto 0) := (others => '0');

    -- output buffer: two banks of NW packed words
    type ob_t is array (0 to 2 * NW - 1) of std_logic_vector(31 downto 0);
    signal ob           : ob_t;
    signal ob_we        : std_logic := '0';
    signal ob_wa        : natural range 0 to 2 * NW - 1 := 0;
    signal ob_wd        : std_logic_vector(31 downto 0) := (others => '0');
    signal ob_ra        : natural range 0 to NW - 1;   -- C: the word ob_q holds next cycle
    signal ob_q         : std_logic_vector(31 downto 0) := (others => '0');

    -- window parameters per bank
    type par_t is record
        hi  : unsigned(9 downto 0);
        r   : unsigned(9 downto 0);
        m   : unsigned(19 downto 0);
        lvl : natural range 0 to 4;
        wx  : integer range -16 to 511;
        wy  : integer range -16 to 255;
    end record;
    constant PAR0 : par_t := ((others => '0'), (others => '0'), (others => '0'), 0, 0, 0);
    type par2_t is array (0 to 1) of par_t;
    type parw_t is array (0 to NWB - 1) of par_t;
    signal par          : parw_t := (others => PAR0);
    signal bfree        : std_logic_vector(NWB - 1 downto 0) := (others => '1'); -- buffer not in use
    -- the buffers with a window for B, in search order (A may skip any window after its read has
    -- begun, so the buffers are not used in turn)
    type bq_t is array (0 to NWB - 1) of natural range 0 to NWB - 1;
    signal bq           : bq_t := (others => 0);
    signal bq_h, bq_w   : natural range 0 to NWB - 1 := 0;   -- head, next free place
    signal bq_n         : natural range 0 to NWB := 0;
    signal b_pop        : std_logic := '0';         -- B has taken the head
    signal par_ob       : par2_t := (PAR0, PAR0);   -- windows in the output buffer's banks
    signal ob_full      : std_logic_vector(1 downto 0) := "00";
    signal obw, obr     : natural range 0 to 1 := 0; -- bank B fills / C writes to the core (or next)
    signal b_release    : std_logic := '0';         -- B has read bank bbank
    signal c_taken      : std_logic := '0';         -- C has written bank 1 - obr to the core
    signal cur_par      : par_t := PAR0;            -- window being written to the core
    signal p1_par, p2_par : par_t := PAR0;          -- the windows started last and before it
    signal p1_v, p2_v   : std_logic := '0';

    -- control
    signal running      : std_logic := '0';
    signal go_a         : std_logic := '0';
    signal a_done       : std_logic := '0';
    signal mism         : std_logic := '0';

    -- stage A
    type a_state_t is (A_IDLE, A_INIT, A_RUN, A_DRAIN);
    signal a_st         : a_state_t := A_IDLE;
    signal abank        : natural range 0 to NWB - 1 := 0;
    signal lvl          : natural range 0 to 4 := 0;
    signal wi, wj       : natural range 0 to 255 := 0;
    signal wx0, wy0     : integer range -16 to 511 := 0;  -- the next window
    signal a_last       : std_logic := '0';               -- no next window
    signal rlvl         : natural range 0 to 4 := 0;      -- the window being read
    signal rwx, rwy     : integer range -16 to 511 := 0;
    signal ar           : natural range 0 to GRID - 1 := 0;
    signal ac           : natural range 0 to GPR - 1 := 0;
    signal abx, aby     : integer range -16 to 1023 := 0;
    type tag_t is record
        v   : std_logic;
        ins : std_logic_vector(7 downto 0);
        cen : std_logic_vector(7 downto 0);         -- block in the window's centre
        idx : natural range 0 to WBA - 1;
        fst, lst : std_logic;                       -- first / last read of the window
        bank : natural range 0 to NWB - 1;
        lvl : natural range 0 to 4;
        wx  : integer range -16 to 511;
        wy  : integer range -16 to 255;
    end record;
    constant TAG0 : tag_t := ('0', (others => '0'), (others => '0'), 0, '0', '0', 0, 0, 0, 0);
    type pipe_t is array (0 to 2) of tag_t;
    signal apipe        : pipe_t := (TAG0, TAG0, TAG0);
    signal lo, hi       : unsigned(9 downto 0) := (others => '0');
    signal loc          : unsigned(9 downto 0) := (others => '1');  -- min of the centre blocks
    -- min / max / min of the centre over the eight blocks of a read
    signal g_t          : tag_t := TAG0;
    -- decision on a window: all its blocks are in lo / hi / loc (e1), contrast known (e2)
    signal e1, e2       : tag_t := TAG0;
    signal a_hi         : unsigned(9 downto 0) := (others => '0');
    signal g_lo, g_hi, g_loc : unsigned(9 downto 0) := (others => '0');
    signal a_r          : unsigned(9 downto 0) := (others => '0');
    signal a_low        : std_logic := '0';
    signal lv_l_r       : natural range 0 to 4 := 0;
    signal lv_y_r       : natural range 0 to 255 := 0;
    signal lv_x_r       : integer range -16 to 511 := 0;
    signal n_win_run    : unsigned(15 downto 0) := (others => '0');

    -- stage B
    type b_state_t is (B_IDLE, B_RUN, B_DRAIN);
    signal b_st         : b_state_t := B_IDLE;
    signal bbank        : natural range 0 to NWB - 1 := 0;
    signal brow         : natural range 0 to GRID - 1 := 0;      -- window row and group of PACK blocks of bp
    signal bcol         : natural range 0 to GRID / PACK - 1 := 0;
    signal b0_s, b1_s   : natural range 0 to SPW - 1 := 0;       -- group of PACK blocks within the word
    signal bp           : natural range 0 to NW := 0;
    signal bpar         : par_t := PAR0;
    signal b0_v, b1_v, b2_v, b3_v, b4_v : std_logic := '0';
    signal b0_i, b1_i, b2_i, b3_i, b4_i : natural range 0 to NW - 1 := 0;
    type bd_t is array (0 to PACK - 1) of unsigned(9 downto 0);
    type bm_t is array (0 to PACK - 1) of unsigned(29 downto 0);
    type bv_t is array (0 to PACK - 1) of unsigned(7 downto 0);
    signal b2_d         : bd_t := (others => (others => '0'));
    signal b3_p         : bm_t := (others => (others => '0'));
    signal b4_q         : bv_t := (others => (others => '0'));

    -- stage C
    constant POLL_AT    : natural := NW - 3;        -- STATUS is read after this word
    type c_state_t is (C_IDLE, C_CHK, C_WAIT, C_WR1, C_WR, C_WRP, C_POLL, C_START, C_OUT,
                       C_FINAL, C_LAST, C_PUBLISH);
    signal c_st         : c_state_t := C_IDLE;
    signal m_addr       : std_logic_vector(13 downto 0) := (others => '0');
    signal m_read       : std_logic := '0';
    signal m_write      : std_logic := '0';
    signal m_wdata      : std_logic_vector(31 downto 0) := (others => '0');
    signal m_wait       : std_logic := '0';          -- read issued, waiting for data
    signal chk_i        : natural range 0 to 3 := 0;
    signal cw           : natural range 0 to NW := 0;
    signal adv          : std_logic;                -- C puts word cw + 1 on the bus
    signal polled       : std_logic := '0';         -- STATUS read during the writes of this window
    signal st_wait      : std_logic := '0';         -- STATUS read issued, waiting for data
    signal st_rdy       : std_logic := '0';         -- the core takes a START
    signal st_fill      : std_logic := '0';         -- STATUS.FILL: buffer of the next run
    signal st_idle      : std_logic := '0';         -- the core is idle ...
    signal st_buf       : std_logic := '0';         -- ... and its last run used this buffer
    signal final_rd     : std_logic := '0';
    -- stage D
    type d_state_t is (D_IDLE, D_EVAL, D_MERGE, D_MERGE2);
    signal d_st         : d_state_t := D_IDLE;
    signal rx_left      : natural range 0 to NOUT := 0; -- outputs still to arrive
    signal rx_par       : par_t := PAR0;                -- and their window
    signal oi           : natural range 0 to NOUT := 0;
    signal s_m1, s_m2   : signed(15 downto 0) := (others => '0');
    signal s_arg        : natural range 0 to NOUT - 1 := 0;
    signal t_cycles     : unsigned(31 downto 0) := (others => '0');

    -- detections
    type det_t is record
        v     : std_logic;
        dig   : natural range 0 to 9;
        lvl   : natural range 0 to 4;
        cx    : unsigned(10 downto 0);
        cy    : unsigned(10 downto 0);
        size  : unsigned(9 downto 0);
        score : unsigned(16 downto 0);
    end record;
    constant DET0 : det_t := ('0', 0, 0, (others => '0'), (others => '0'), (others => '0'), (others => '0'));
    type dets_t is array (0 to MAX_DETS - 1) of det_t;
    signal dets         : dets_t := (others => DET0);
    signal pub          : dets_t := (others => DET0);
    signal cand         : det_t := DET0;
    signal conf         : std_logic_vector(MAX_DETS - 1 downto 0) := (others => '0');
    signal me, mslot, mwk : natural range 0 to MAX_DETS - 1 := 0;
    signal mfree        : boolean := false;
    signal mweak        : unsigned(16 downto 0) := (others => '0');
    signal seq_r        : unsigned(31 downto 0) := (others => '0');
    signal npub         : unsigned(6 downto 0) := (others => '0');
    signal nrun_pub     : unsigned(15 downto 0) := (others => '0');
    signal cyc_pub      : unsigned(31 downto 0) := (others => '0');
    signal dbg_v        : std_logic := '0';
    signal dbg_a        : unsigned(3 downto 0) := (others => '0');
    signal dbg_m        : unsigned(16 downto 0) := (others => '0');

    function b2l(c : boolean) return std_logic is
    begin
        if c then return '1'; else return '0'; end if;
    end function;
    function umax(a, b : unsigned) return unsigned is
    begin
        if a > b then return a; else return b; end if;
    end function;
    function umin(a, b : unsigned) return unsigned is
    begin
        if a < b then return a; else return b; end if;
    end function;
    -- min / max of eight as a tree (three levels)
    function min8(v : lv8_t) return unsigned is
    begin
        return umin(umin(umin(v(0), v(1)), umin(v(2), v(3))), umin(umin(v(4), v(5)), umin(v(6), v(7))));
    end function;
    function max8(v : lv8_t) return unsigned is
    begin
        return umax(umax(umax(v(0), v(1)), umax(v(2), v(3))), umax(umax(v(4), v(5)), umax(v(6), v(7))));
    end function;
begin
    -- ---- RAMs ------------------------------------------------------------------
    wb_ram : process(clk)
    begin
        if rising_edge(clk) then
            if wb_we = '1' then
                wb(wb_wa) <= wb_wd;
            end if;
            wb_q <= wb(wb_ra);
        end if;
    end process;

    -- C's read address, one word ahead of the write on the bus: the next word when that write
    -- is taken in this cycle (back-to-back writes), else the one after the write; word 0 between
    -- two windows
    adv   <= '1' when avm_waitrequest = '0' and (c_st = C_WRP or
                      (c_st = C_WR and (cw /= POLL_AT or polled = '1'))) else '0';
    ob_ra <= 1 when c_st = C_WR1 else
             0 when c_st /= C_WR and c_st /= C_WRP else
             cw + 2 when adv = '1' and cw < NW - 2 else
             cw + 1 when cw < NW - 1 else
             NW - 1;

    ob_ram : process(clk)
    begin
        if rising_edge(clk) then
            if ob_we = '1' then
                ob(ob_wa) <= ob_wd;
            end if;
            ob_q <= ob(obr * NW + ob_ra);
        end if;
    end process;

    -- ---- Stage A: read a window, min / max ----------------------------------------
    stage_a : process(clk)
        variable rin : boolean;
        variable xin : std_logic_vector(7 downto 0);
        variable cin : std_logic_vector(7 downto 0);
        variable rc  : boolean;
        variable t   : tag_t;
        variable vlo, vhi, vlc : lv8_t;
        variable c   : unsigned(9 downto 0);
        variable push : boolean;
        variable bf   : natural range 0 to NWB - 1;
    begin
        if rising_edge(clk) then
            wb_we <= '0';
            push  := false;
            -- data of the tag in apipe(2) is on lv_data now
            t := apipe(2);
            if t.v = '1' then
                wb_we <= '1';
                wb_wa <= t.bank * WBA + t.idx;
                for j in 0 to 7 loop
                    wb_wd(11 * j + 10 downto 11 * j) <= t.ins(j) & std_logic_vector(lv_data(j));
                    vlo(j) := (others => '1');
                    vhi(j) := (others => '0');
                    vlc(j) := (others => '1');
                    if t.ins(j) = '1' then
                        vlo(j) := lv_data(j);
                        vhi(j) := lv_data(j);
                    end if;
                    if t.cen(j) = '1' then vlc(j) := lv_data(j); end if;
                end loop;
                g_lo  <= min8(vlo);
                g_hi  <= max8(vhi);
                g_loc <= min8(vlc);
            end if;
            g_t <= t;
            if g_t.v = '1' then
                if g_t.fst = '1' then
                    lo  <= g_lo;
                    hi  <= g_hi;
                    loc <= g_loc;
                else
                    lo  <= umin(lo, g_lo);
                    hi  <= umax(hi, g_hi);
                    loc <= umin(loc, g_loc);
                end if;
            end if;
            e1   <= g_t;
            e1.v <= g_t.v and g_t.lst;
            c := hi - lo;
            -- loc > hi only if no centre block lies inside the frame
            if c < MIN_CONTRAST or (CENTER_H > 0 and
                    2 * (to_integer(hi) - to_integer(loc)) < to_integer(c)) then
                a_low <= '1';
            else
                a_low <= '0';
            end if;
            a_r  <= umax(c, to_unsigned(MIN_RANGE, 10));
            a_hi <= hi;
            e2   <= e1;
            apipe(1 to 2) <= apipe(0 to 1);
            apipe(0)      <= TAG0;

            if rst = '1' then
                a_st   <= A_IDLE;
                a_done <= '0';
                bfree  <= (others => '1');
                bq_h   <= 0;
                bq_w   <= 0;
                bq_n   <= 0;
                abank  <= 0;
                g_t    <= TAG0;
                e1     <= TAG0;
                e2     <= TAG0;
                apipe  <= (TAG0, TAG0, TAG0);
            else
                if b_release = '1' then
                    bfree(bbank) <= '1';     -- stage B has read the bank
                end if;
                if e2.v = '1' then
                    if a_low = '0' then
                        par(e2.bank) <= (hi => a_hi, r => a_r, m => M_ROM(to_integer(a_r)),
                                         lvl => e2.lvl, wx => e2.wx, wy => e2.wy);
                        bq(bq_w)  <= e2.bank;
                        if bq_w = NWB - 1 then bq_w <= 0; else bq_w <= bq_w + 1; end if;
                        push      := true;
                        n_win_run <= n_win_run + 1;
                    else
                        bfree(e2.bank) <= '1';
                    end if;
                end if;
                if b_pop = '1' then
                    if bq_h = NWB - 1 then bq_h <= 0; else bq_h <= bq_h + 1; end if;
                end if;
                if push and b_pop = '0' then
                    bq_n <= bq_n + 1;
                elsif not push and b_pop = '1' then
                    bq_n <= bq_n - 1;
                end if;
                case a_st is
                    when A_IDLE =>
                        if go_a = '1' then
                            lvl    <= 0;
                            wi     <= 0;
                            wj     <= 0;
                            wx0    <= LOX(0);
                            wy0    <= LOY(0);
                            a_done <= '0';
                            a_last <= '0';
                            n_win_run <= (others => '0');
                            a_st   <= A_INIT;
                        end if;

                    when A_INIT =>                     -- wx0, wy0 of lvl: take a buffer, then step on
                        if bfree /= (bfree'range => '0') then
                            bf := 0;
                            for j in NWB - 1 downto 0 loop
                                if bfree(j) = '1' then bf := j; end if;
                            end loop;
                            abank     <= bf;
                            bfree(bf) <= '0';
                            ar      <= 0;
                            ac      <= 0;
                            rlvl    <= lvl;
                            rwx     <= wx0;
                            rwy     <= wy0;
                            abx     <= wx0;
                            aby     <= wy0;
                            a_st    <= A_RUN;
                            if wi + 1 < LCX(lvl) then
                                wi  <= wi + 1;
                                wx0 <= wx0 + LST(lvl);
                            else
                                wi  <= 0;
                                wx0 <= LOX(lvl);
                                if wj + 1 < LCY(lvl) then
                                    wj  <= wj + 1;
                                    wy0 <= wy0 + LST(lvl);
                                elsif lvl < 4 then
                                    lvl <= lvl + 1;
                                    wj  <= 0;
                                    wx0 <= LOX(lvl + 1);
                                    wy0 <= LOY(lvl + 1);
                                else
                                    a_last <= '1';
                                end if;
                            end if;
                        end if;

                    when A_RUN =>
                        rin := aby >= 0 and aby < LNY(rlvl);
                        rc := ar >= GRID / 2 - CENTER_H and ar < GRID / 2 + CENTER_H;
                        for j in 0 to 7 loop
                            xin(j) := b2l(rin and 8 * ac + j < GRID and abx + j >= 0 and abx + j < LNX(rlvl));
                            cin(j) := xin(j) and b2l(rc and 8 * ac + j >= GRID / 2 - CENTER_H
                                                       and 8 * ac + j < GRID / 2 + CENTER_H);
                        end loop;
                        if rin then
                            lv_y_r <= aby;
                        else
                            lv_y_r <= 0;
                        end if;
                        lv_l_r   <= rlvl;
                        lv_x_r   <= abx;
                        apipe(0) <= ('1', xin, cin, ar * GPR + ac, b2l(ar = 0 and ac = 0),
                                     b2l(ar = GRID - 1 and ac = GPR - 1), abank, rlvl, rwx, rwy);
                        if ac = GPR - 1 then
                            ac   <= 0;
                            abx  <= rwx;
                            aby  <= aby + 1;
                            if ar = GRID - 1 then
                                if a_last = '1' then a_st <= A_DRAIN; else a_st <= A_INIT; end if;
                            else
                                ar <= ar + 1;
                            end if;
                        else
                            ac  <= ac + 1;
                            abx <= abx + 8;
                        end if;

                    when A_DRAIN =>                    -- until the last window is decided
                        if apipe(0).v = '0' and apipe(1).v = '0' and apipe(2).v = '0' and g_t.v = '0'
                           and e1.v = '0' and e2.v = '0' then
                            a_done <= '1';
                            a_st   <= A_IDLE;
                        end if;
                end case;
            end if;
        end if;
    end process;
    lv_lvl <= lv_l_r;
    lv_y   <= lv_y_r;
    lv_x   <= lv_x_r;

    -- ---- Stage B: stretch, threshold, normalise into the output buffer ---------------
    stage_b : process(clk)
        variable x    : unsigned(9 downto 0);
        variable v    : unsigned(7 downto 0);
        variable w    : std_logic_vector(10 downto 0);
    begin
        if rising_edge(clk) then
            ob_we     <= '0';
            b_release <= '0';
            b_pop     <= '0';
            -- pipeline: b0 = RAM address, b1 = RAM data, b2 = d, b3 = d * m, b4 = v, then NORM -> ob
            b2_v <= b1_v; b2_i <= b1_i;
            b3_v <= b2_v; b3_i <= b2_i;
            b4_v <= b3_v; b4_i <= b3_i;
            b1_v <= b0_v; b1_i <= b0_i; b1_s <= b0_s;
            b0_v <= '0';
            for k in 0 to PACK - 1 loop
                if b1_v = '1' then                  -- block PACK b1_i + k: group b1_s of the word
                    w := wb_q(11 * (PACK * b1_s + k) + 10 downto 11 * (PACK * b1_s + k));
                    x := unsigned(w(9 downto 0));
                    if w(10) = '0' then
                        b2_d(k) <= (others => '0');
                    elsif bpar.hi - x < bpar.r then
                        b2_d(k) <= bpar.hi - x;
                    else
                        b2_d(k) <= bpar.r;
                    end if;
                end if;
                b3_p(k) <= b2_d(k) * bpar.m;
                v := b3_p(k)(23 downto 16);
                if v < threshold then v := (others => '0'); end if;
                b4_q(k) <= v;
                if b4_v = '1' then
                    ob_wd(QW * k + QW - 1 downto QW * k) <= std_logic_vector(NORM(to_integer(b4_q(k))));
                end if;
            end loop;
            if b4_v = '1' then
                ob_we <= '1';
                ob_wa <= obw * NW + b4_i;
            end if;

            if rst = '1' then
                b_st    <= B_IDLE;
                bbank   <= 0;
                obw     <= 0;
                ob_full <= "00";
            else
                if c_taken = '1' then
                    ob_full(1 - obr) <= '0';
                end if;
                case b_st is
                    when B_IDLE =>
                        if bq_n /= 0 and b_pop = '0' and ob_full(obw) = '0' then
                            bbank <= bq(bq_h);
                            b_pop <= '1';
                            bpar  <= par(bq(bq_h));
                            bp   <= 0;
                            brow <= 0;
                            bcol <= 0;
                            b_st <= B_RUN;
                        end if;
                    when B_RUN =>
                        wb_ra <= bbank * WBA + brow * GPR + bcol / SPW;
                        b0_s  <= bcol mod SPW;
                        if bcol = GRID / PACK - 1 then
                            bcol <= 0;
                            if brow < GRID - 1 then brow <= brow + 1; end if;
                        else
                            bcol <= bcol + 1;
                        end if;
                        b0_v  <= '1';
                        b0_i  <= bp;
                        if bp = NW - 1 then
                            b_release <= '1';         -- the bank is read (A may refill it)
                            b_st      <= B_DRAIN;
                        end if;
                        bp <= bp + 1;
                    when B_DRAIN =>
                        if b0_v = '0' and b1_v = '0' and b2_v = '0' and b3_v = '0' and b4_v = '0' and ob_we = '0' then
                            par_ob(obw)  <= bpar;
                            ob_full(obw) <= '1';
                            obw     <= 1 - obw;
                            b_st    <= B_IDLE;
                        end if;
                end case;
            end if;
        end if;
    end process;

    -- ---- Stage C: nn_core, candidates, merging ------------------------------------------
    stage_c : process(clk)
        variable s     : signed(15 downto 0);
        variable mg    : unsigned(16 downto 0);
        variable sz    : unsigned(9 downto 0);
        variable dx, dy : unsigned(10 downto 0);
        variable mx    : unsigned(9 downto 0);
        variable cfl   : boolean;
        variable nv    : natural range 0 to MAX_DETS;

        procedure rd_cmd(a : natural) is
        begin
            m_addr <= std_logic_vector(to_unsigned(a, 14));
            m_read <= '1';
        end procedure;
        procedure wr_cmd(a : natural; d : std_logic_vector(31 downto 0)) is
        begin
            m_addr  <= std_logic_vector(to_unsigned(a, 14));
            m_wdata <= d;
            m_write <= '1';
        end procedure;
        procedure rd_status is
        begin
            rd_cmd(16#08#);
            st_wait <= '1';
            st_idle <= '0';
        end procedure;
        -- the outputs of window w from output buffer b, to stage D
        procedure rd_outputs(b : std_logic; w : par_t) is
        begin
            oi      <= 0;
            rx_left <= NOUT;
            rx_par  <= w;
            rd_cmd(16#2000# + 16#800# * to_integer(unsigned'('0' & b)));
            c_st    <= C_OUT;
        end procedure;
        impure function d_idle return boolean is
        begin
            return rx_left = 0 and d_st = D_IDLE;
        end function;
        -- one read: command, then data; true when the data is on avm_readdata
        impure function rd_done return boolean is
        begin
            return m_wait = '1' and avm_readdatavalid = '1';
        end function;
    begin
        if rising_edge(clk) then
            go_a    <= '0';
            dbg_v   <= '0';
            c_taken <= '0';
            -- command phase of reads: hold until the interconnect takes it
            if m_read = '1' and avm_waitrequest = '0' then
                m_read <= '0';
                m_wait <= '1';
            end if;
            if m_wait = '1' and avm_readdatavalid = '1' then
                m_wait <= '0';
            end if;
            if running = '1' then
                t_cycles <= t_cycles + 1;
            end if;

            if rst = '1' then
                c_st    <= C_IDLE;
                obr     <= 0;
                running <= '0';
                m_read  <= '0';
                m_write <= '0';
                m_wait  <= '0';
                st_wait <= '0';
                rx_left <= 0;
                d_st    <= D_IDLE;
                mism    <= '0';
                seq_r   <= (others => '0');
                npub    <= (others => '0');
                pub     <= (others => DET0);
                dets    <= (others => DET0);
            else
                case c_st is
                    when C_IDLE =>
                        if enable = '1' and frame_pulse = '1' then
                            running  <= '1';
                            t_cycles <= (others => '0');
                            chk_i    <= 0;
                            rd_cmd(16#10#);                 -- NINPUTS
                            c_st     <= C_CHK;
                        end if;

                    when C_CHK =>                           -- NINPUTS, NOUTPUTS, FORMAT, FEATURES
                        if rd_done then
                            if (chk_i = 0 and unsigned(avm_readdata) /= NPIX)
                               or (chk_i = 1 and unsigned(avm_readdata) /= NOUT)
                               or (chk_i = 2 and unsigned(avm_readdata(7 downto 0)) /= FRAC)
                               or (chk_i = 3 and avm_readdata(0) = '0') then
                                mism    <= '1';
                                running <= '0';
                                c_st    <= C_IDLE;
                            elsif chk_i = 0 then
                                chk_i <= 1;
                                rd_cmd(16#14#);
                            elsif chk_i = 1 then
                                chk_i <= 2;
                                rd_cmd(16#18#);
                            elsif chk_i < NCHK then
                                chk_i <= 3;
                                rd_cmd(16#2C#);
                            else
                                mism    <= '0';
                                p1_v    <= '0';
                                p2_v    <= '0';
                                st_wait <= '0';
                                final_rd <= '0';
                                dets    <= (others => DET0);
                                go_a    <= '1';
                                c_st    <= C_WAIT;
                            end if;
                        end if;

                    when C_WAIT =>                          -- ob_q <= ob(0)
                        if ob_full(obr) = '1' then
                            c_st <= C_WR1;
                        elsif a_done = '1' and a_st = A_IDLE and go_a = '0' and bq_n = 0
                              and b_st = B_IDLE then
                            c_st <= C_FINAL;
                        end if;

                    when C_WR1 =>                           -- the first write; ob_q <= ob(1)
                        cw      <= 0;
                        cur_par <= par_ob(obr);
                        polled  <= '0';
                        st_rdy  <= '0';
                        wr_cmd(A_IN, ob_q);
                        c_st <= C_WR;

                    when C_WR =>                            -- NW input writes, one per cycle:
                        if avm_waitrequest = '0' then       -- ob_q holds word cw + 1 (ob_ra)
                            if cw = POLL_AT and polled = '0' then
                                m_write <= '0';
                                rd_status;
                                polled  <= '1';
                                c_st    <= C_WRP;
                            elsif cw = NW - 1 then
                                m_write <= '0';
                                c_taken <= '1';
                                obr     <= 1 - obr;
                                if st_rdy = '1' and d_idle then
                                    wr_cmd(16#04#, x"00000003");   -- START, OVERLAP
                                    c_st <= C_START;
                                else
                                    c_st <= C_POLL;
                                end if;
                            else
                                wr_cmd(A_IN + 4 * (cw + 1), ob_q);
                                cw <= cw + 1;
                            end if;
                        end if;

                    when C_WRP =>                           -- STATUS on the bus, then the next word
                        if avm_waitrequest = '0' then
                            wr_cmd(A_IN + 4 * (cw + 1), ob_q);
                            cw   <= cw + 1;
                            c_st <= C_WR;
                        end if;

                    when C_POLL =>                          -- until the core takes a START
                        if st_rdy = '1' then
                            if d_idle then
                                wr_cmd(16#04#, x"00000003");
                                c_st <= C_START;
                            end if;
                        elsif st_wait = '0' then
                            rd_status;
                        end if;

                    when C_START =>                         -- then the outputs of the window before the last:
                        if avm_waitrequest = '0' then       -- the buffer this run will write
                            m_write <= '0';
                            p2_par  <= p1_par;
                            p2_v    <= p1_v;
                            p1_par  <= cur_par;
                            p1_v    <= '1';
                            if p2_v = '1' then
                                rd_outputs(st_fill, p2_par);
                            else
                                c_st <= C_WAIT;
                            end if;
                        end if;

                    when C_OUT =>                           -- 11 reads, one per cycle
                        if avm_waitrequest = '0' then
                            if oi = NOUT - 1 then
                                if final_rd = '1' then
                                    c_st <= C_LAST;
                                elsif ob_full(obr) = '1' then
                                    c_st <= C_WR1;          -- ob_q <= ob(0)
                                else
                                    c_st <= C_WAIT;
                                end if;
                            else
                                oi     <= oi + 1;
                                m_addr <= std_logic_vector(unsigned(m_addr) + 4);
                                m_read <= '1';
                            end if;
                        end if;

                    when C_FINAL =>                         -- no window left: until the core is idle
                        final_rd <= '1';
                        if p1_v = '0' then
                            c_st <= C_PUBLISH;
                        elsif final_rd = '1' and st_idle = '1' then
                            c_st <= C_LAST;
                        elsif st_wait = '0' then
                            rd_status;
                        end if;

                    when C_LAST =>                          -- the outputs of the last two windows
                        if d_idle then
                            if p2_v = '1' then
                                p2_v <= '0';
                                rd_outputs(not st_buf, p2_par);
                            elsif p1_v = '1' then
                                p1_v <= '0';
                                rd_outputs(st_buf, p1_par);
                            else
                                c_st <= C_PUBLISH;
                            end if;
                        end if;

                    when C_PUBLISH =>
                        pub      <= dets;
                        nv := 0;
                        for e in 0 to MAX_DETS - 1 loop
                            if dets(e).v = '1' then nv := nv + 1; end if;
                        end loop;
                        npub     <= to_unsigned(nv, 7);
                        nrun_pub <= n_win_run;
                        cyc_pub  <= t_cycles;
                        seq_r    <= seq_r + 1;
                        running  <= '0';
                        c_st     <= C_IDLE;
                end case;

                -- data: the outputs announced by rx_left, else STATUS (C_CHK reads for itself)
                if avm_readdatavalid = '1' and rx_left = 0 and st_wait = '1' then
                    st_wait <= '0';
                    st_rdy  <= avm_readdata(4) or not avm_readdata(0);
                    st_fill <= avm_readdata(3);
                    st_idle <= not avm_readdata(0);
                    st_buf  <= avm_readdata(2);
                end if;

                -- ---- Stage D: the outputs of a window, candidate, merging ----
                case d_st is
                    when D_IDLE =>
                        if rx_left /= 0 and avm_readdatavalid = '1' then
                            s := signed(avm_readdata(15 downto 0));
                            if rx_left = NOUT then
                                s_m1  <= s;
                                s_m2  <= to_signed(-32768, 16);
                                s_arg <= 0;
                            elsif s > s_m1 then
                                s_m2  <= s_m1;
                                s_m1  <= s;
                                s_arg <= NOUT - rx_left;
                            elsif s > s_m2 then
                                s_m2 <= s;
                            end if;
                            rx_left <= rx_left - 1;
                            if rx_left = 1 then
                                d_st <= D_EVAL;
                            end if;
                        end if;

                    when D_EVAL =>
                        mg := unsigned(resize(s_m1, 17) - resize(s_m2, 17));
                        if shift_right(mg, 17 - SCORE_SHL) /= 0 then
                            mg := (others => '1');
                        else
                            mg := shift_left(mg, SCORE_SHL);
                        end if;
                        dbg_v <= '1';
                        dbg_a <= to_unsigned(s_arg, 4);
                        dbg_m <= mg;
                        sz := to_unsigned(20 * LB(rx_par.lvl), 10);
                        cand <= ('1', s_arg mod 10, rx_par.lvl,
                                 to_unsigned((rx_par.wx + 14) * LB(rx_par.lvl), 11),
                                 to_unsigned((rx_par.wy + 14) * LB(rx_par.lvl), 11),
                                 sz, mg);
                        if s_arg /= BG and mg >= min_margin then
                            me    <= 0;
                            mfree <= false;
                            conf  <= (others => '0');
                            d_st  <= D_MERGE;
                        else
                            d_st <= D_IDLE;
                        end if;

                    when D_MERGE =>                         -- one entry per cycle
                        if dets(me).v = '1' then
                            mx := umax(cand.size, dets(me).size);
                            if cand.cx > dets(me).cx then dx := cand.cx - dets(me).cx;
                            else dx := dets(me).cx - cand.cx; end if;
                            if cand.cy > dets(me).cy then dy := cand.cy - dets(me).cy;
                            else dy := dets(me).cy - cand.cy; end if;
                            cfl := shift_left(resize(dx, 12), 1) < mx and shift_left(resize(dy, 12), 1) < mx;
                        else
                            cfl := false;
                        end if;
                        if cfl and (dets(me).score >= cand.score
                                    or (dets(me).size > cand.size
                                        and shift_left(resize(dets(me).score, 18), 1) >= cand.score)) then
                            d_st <= D_IDLE;                 -- a stronger or larger one is listed: drop
                        else
                            conf(me) <= b2l(cfl);
                            -- the first slot that is free or a conflict's
                            if not mfree and (dets(me).v = '0' or cfl) then
                                mfree <= true;
                                mslot <= me;
                            end if;
                            -- the weakest entry (first of equal ones)
                            if me = 0 or dets(me).score < mweak then
                                mweak <= dets(me).score;
                                mwk   <= me;
                            end if;
                            if me = MAX_DETS - 1 then
                                d_st <= D_MERGE2;
                            else
                                me <= me + 1;
                            end if;
                        end if;

                    when D_MERGE2 =>                        -- replace the conflicts, insert
                        for e in 0 to MAX_DETS - 1 loop
                            if conf(e) = '1' then
                                dets(e).v <= '0';
                            end if;
                        end loop;
                        if mfree then
                            dets(mslot) <= cand;
                        elsif mweak < cand.score then       -- full: the weakest goes
                            dets(mwk) <= cand;
                        end if;
                        d_st <= D_IDLE;
                end case;
            end if;
        end if;
    end process;

    avm_address   <= m_addr;
    avm_read      <= m_read;
    avm_write     <= m_write;
    avm_writedata <= m_wdata;

    busy     <= running;
    mismatch <= mism;
    seq      <= seq_r;
    n_dets   <= npub;
    n_run    <= nrun_pub;
    cycles   <= cyc_pub;
    det_a    <= pub(det_idx).v & std_logic_vector(to_unsigned(pub(det_idx).lvl, 3))
                & std_logic_vector(to_unsigned(pub(det_idx).dig, 4)) & "00"
                & std_logic_vector(pub(det_idx).cy) & std_logic_vector(pub(det_idx).cx);
    det_b    <= std_logic_vector(resize(pub(det_idx).score, 32));
    flat : process(pub)
    begin
        dets_flat <= (others => '0');
        for e in 0 to MAX_DETS - 1 loop
            dets_flat(30 * e + 29) <= pub(e).v;
            dets_flat(30 * e + 28 downto 30 * e + 25) <= std_logic_vector(to_unsigned(pub(e).dig, 4));
            dets_flat(30 * e + 24 downto 30 * e + 22) <= std_logic_vector(to_unsigned(pub(e).lvl, 3));
            dets_flat(30 * e + 21 downto 30 * e + 11) <= std_logic_vector(pub(e).cy);
            dets_flat(30 * e + 10 downto 30 * e)      <= std_logic_vector(pub(e).cx);
        end loop;
    end process;
    dbg_valid  <= dbg_v;
    dbg_arg    <= dbg_a;
    dbg_margin <= dbg_m;
end architecture rtl;
