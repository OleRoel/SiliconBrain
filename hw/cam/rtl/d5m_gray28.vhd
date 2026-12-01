-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- Camera pixel pipeline, block sums: 640x480 Bayer frames -> 28x28 gray values
-- without a frame buffer.
--
-- The centre window of (GRID*B)^2 sensor pixels (B = 2**BLOCK_LOG2; by
-- default 448x448 at lines 16..463, columns 96..543) is cut into GRID x GRID
-- blocks of B x B pixels, and the raw 12-bit samples of each block are
-- summed. A 16x16 block holds 64 R + 128 G + 64 B samples (any even-sized
-- block holds every Bayer phase equally often), so the sum is already a gray
-- value weighted (R + 2G + B) / 4: no demosaicing. Bright = large sum.
--
-- PIXCLK domain (inputs captured on the falling edge, like d5m_frame_stats):
--   * line segments of B pixels are summed first, then added to one of GRID
--     running block sums (one block row, SUM_W bits each); the first line of
--     a block row overwrites instead of adding, so nothing needs clearing
--   * after the last line of a block row, each finished block sum goes into
--     a dual-clock RAM (two banks of GRID^2 values) and into the frame's
--     min/max
--   * a frame counts only if FVAL rose before it (no frames joined halfway)
--     and every line inside the window was long enough; then its bank,
--     min and max are published with a toggle, and the next frame is written
--     into the other bank.
-- clk domain: 'ready' pulses once per published frame, with bank, min and
-- max of that frame; the block sums are read with rd_bank/rd_addr (latency 1).
--
-- CDC: the hold registers and the RAM bank of a published frame stay
-- unchanged until the next frame is published (~50 ms later), the toggle
-- moves PUBLISH_DELAY PIXCLK cycles after the last RAM write, and the clk
-- side samples the hold registers one synchroniser stage after it sees the
-- toggle. The SDC treats the clocks as asynchronous.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity d5m_gray28 is
    generic(
        X0         : natural  := 96;   -- first column of the window (0-based)
        Y0         : natural  := 16;   -- first line of the window (0-based)
        BLOCK_LOG2 : positive := 4;    -- B = 16
        GRID       : positive := 28    -- GRID x GRID outputs, at most 32 x 32
    );
    port(
        pixclk  : in  std_logic;
        fval    : in  std_logic;
        lval    : in  std_logic;
        data    : in  std_logic_vector(11 downto 0);

        clk     : in  std_logic;
        ready   : out std_logic;                            -- one cycle per frame
        bank    : out std_logic;                            -- RAM bank of that frame
        sum_min : out unsigned(11 + 2 * BLOCK_LOG2 downto 0);
        sum_max : out unsigned(11 + 2 * BLOCK_LOG2 downto 0);
        rd_bank : in  std_logic;
        rd_addr : in  unsigned(9 downto 0);                 -- block by*GRID + bx
        rd_data : out unsigned(11 + 2 * BLOCK_LOG2 downto 0)
    );
end entity d5m_gray28;

architecture rtl of d5m_gray28 is
    constant B     : positive := 2 ** BLOCK_LOG2;
    constant WIN   : positive := GRID * B;              -- window width = height
    constant SUM_W : positive := 12 + 2 * BLOCK_LOG2;   -- block sum
    constant SEG_W : positive := 12 + BLOCK_LOG2;       -- sum of B pixels of one line
    constant PUBLISH_DELAY : positive := 4;

    subtype sum_t is unsigned(SUM_W - 1 downto 0);
    type acc_t is array (0 to GRID - 1) of sum_t;
    type ram_t is array (0 to 2047) of std_logic_vector(SUM_W - 1 downto 0);

    -- ---- PIXCLK domain ----------------------------------------------------
    signal fv_n, lv_n  : std_logic := '0';
    signal d_n         : std_logic_vector(11 downto 0) := (others => '0');
    signal fv, lv      : std_logic := '0';
    signal fv_d        : std_logic := '1';   -- '1': no rising edge if FVAL is high at start
    signal lv_d        : std_logic := '0';
    signal d_r         : unsigned(11 downto 0) := (others => '0');
    signal col         : unsigned(11 downto 0) := (others => '0');  -- pixel index in the line
    signal row         : unsigned(11 downto 0) := (others => '0');  -- line index in the frame
    signal framing     : std_logic := '0';
    signal frame_bad   : std_logic := '0';

    signal seg         : unsigned(SEG_W - 1 downto 0) := (others => '0');
    signal seg_done    : std_logic := '0';
    signal seg_val     : unsigned(SEG_W - 1 downto 0) := (others => '0');
    signal seg_bx      : natural range 0 to GRID - 1 := 0;
    signal seg_by      : natural range 0 to GRID - 1 := 0;
    signal seg_first   : std_logic := '0';   -- first line of a block row
    signal seg_last    : std_logic := '0';   -- last line of a block row
    signal acc         : acc_t := (others => (others => '0'));

    signal ram         : ram_t;
    signal we          : std_logic := '0';
    signal wa          : unsigned(10 downto 0) := (others => '0');
    signal wd          : sum_t := (others => '0');
    signal wbank       : std_logic := '0';
    signal fmin, fmax  : sum_t := (others => '0');
    signal pub_cnt     : natural range 0 to PUBLISH_DELAY := 0;
    signal hold_bank   : std_logic := '0';
    signal hold_min    : sum_t := (others => '0');
    signal hold_max    : sum_t := (others => '0');
    signal pub_tgl     : std_logic := '0';

    -- ---- clk domain ---------------------------------------------------------
    signal tgl_s       : std_logic_vector(2 downto 0) := (others => '0');
    signal ready_r     : std_logic := '0';
    signal bank_r      : std_logic := '0';
    signal min_r       : sum_t := (others => '0');
    signal max_r       : sum_t := (others => '0');
    signal rd_q        : std_logic_vector(SUM_W - 1 downto 0) := (others => '0');
begin
    assert GRID * GRID <= 1024 report "d5m_gray28: GRID too large" severity failure;

    capture : process(pixclk)
    begin
        if falling_edge(pixclk) then
            fv_n <= fval;
            lv_n <= lval;
            d_n  <= data;
        end if;
    end process;

    pipe : process(pixclk)
        variable xr, yr  : unsigned(11 downto 0);
        variable in_win  : boolean;
        variable seg_sum : unsigned(SEG_W - 1 downto 0);
        variable a       : sum_t;
    begin
        if rising_edge(pixclk) then
            fv   <= fv_n;
            lv   <= lv_n;
            d_r  <= unsigned(d_n);
            fv_d <= fv;
            lv_d <= lv;

            -- Position of the current pixel (fv, lv, d_r, col, row)
            if lv = '1' then
                col <= col + 1;
            else
                col <= (others => '0');
            end if;
            if fv = '1' and fv_d = '0' then
                framing   <= '1';
                frame_bad <= '0';
                row       <= (others => '0');
                fmin      <= (others => '1');
                fmax      <= (others => '0');
            elsif fv = '0' then
                framing <= '0';
            elsif lv = '0' and lv_d = '1' then          -- end of a line, col = its length
                row <= row + 1;
                if row >= Y0 and row < Y0 + WIN and col < X0 + WIN then
                    frame_bad <= '1';
                end if;
            end if;

            -- Stage 1: sum B consecutive pixels of a block
            xr := col - X0;
            yr := row - Y0;
            in_win := fv = '1' and lv = '1' and framing = '1'
                      and col >= X0 and col < X0 + WIN and row >= Y0 and row < Y0 + WIN;
            if xr(BLOCK_LOG2 - 1 downto 0) = 0 then
                seg_sum := resize(d_r, SEG_W);
            else
                seg_sum := seg + d_r;
            end if;
            seg_done <= '0';
            if in_win then
                seg <= seg_sum;
                if xr(BLOCK_LOG2 - 1 downto 0) = B - 1 then
                    seg_done  <= '1';
                    seg_val   <= seg_sum;
                    seg_bx    <= to_integer(xr(11 downto BLOCK_LOG2));
                    seg_by    <= to_integer(yr(11 downto BLOCK_LOG2));
                    if yr(BLOCK_LOG2 - 1 downto 0) = 0 then seg_first <= '1'; else seg_first <= '0'; end if;
                    if yr(BLOCK_LOG2 - 1 downto 0) = B - 1 then seg_last <= '1'; else seg_last <= '0'; end if;
                end if;
            end if;

            -- Stage 2: add the segment to its block; finished blocks go to the RAM
            we <= '0';
            if seg_done = '1' then
                if seg_first = '1' then
                    a := resize(seg_val, SUM_W);
                else
                    a := acc(seg_bx) + seg_val;
                end if;
                acc(seg_bx) <= a;
                if seg_last = '1' then
                    we <= '1';
                    wa <= wbank & to_unsigned(seg_by * GRID + seg_bx, 10);
                    wd <= a;
                    if a < fmin then fmin <= a; end if;
                    if a > fmax then fmax <= a; end if;
                    if seg_by = GRID - 1 and seg_bx = GRID - 1 then
                        pub_cnt <= PUBLISH_DELAY;
                    end if;
                end if;
            end if;

            -- Stage 3: publish a complete frame a few cycles after its last write
            if pub_cnt /= 0 then
                pub_cnt <= pub_cnt - 1;
                if pub_cnt = 1 and frame_bad = '0' then
                    hold_bank <= wbank;
                    hold_min  <= fmin;
                    hold_max  <= fmax;
                    pub_tgl   <= not pub_tgl;
                    wbank     <= not wbank;
                end if;
            end if;
        end if;
    end process;

    ram_wr : process(pixclk)
    begin
        if rising_edge(pixclk) then
            if we = '1' then
                ram(to_integer(wa)) <= std_logic_vector(wd);
            end if;
        end if;
    end process;

    -- ---- clk domain ---------------------------------------------------------
    sync : process(clk)
    begin
        if rising_edge(clk) then
            tgl_s   <= tgl_s(1 downto 0) & pub_tgl;
            ready_r <= '0';
            if tgl_s(2) /= tgl_s(1) then
                ready_r <= '1';
                bank_r  <= hold_bank;
                min_r   <= hold_min;
                max_r   <= hold_max;
            end if;
        end if;
    end process;

    ram_rd : process(clk)
    begin
        if rising_edge(clk) then
            rd_q <= ram(to_integer(rd_bank & rd_addr));
        end if;
    end process;

    ready   <= ready_r;
    bank    <= bank_r;
    sum_min <= min_r;
    sum_max <= max_r;
    rd_data <= unsigned(rd_q);
end architecture rtl;
