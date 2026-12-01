-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- HDMI preview, video side: 640x480 @ 60 Hz with the live camera image, the
-- network window, the 28x28 network input, the result digit and the ten
-- scores (layout and colours: hdmi_layout_pkg.vhd).
--
-- clk domain (100 MHz):
--   * levels: for every frame from d5m_gray28 (frm_ready) the same stretch as
--     cam_nn_feeder, in quad units: hi/lo = frame max/min or WHITE/BLACK,
--     r = max(hi - lo, MIN_RANGE, 1), base = (hi - r) / 2^SHIFT and
--     M = min(2^20 - 1, 255 * 2^(8 + SHIFT) / r) (26-step divider), so that
--     a frame buffer word q gives gray = clamp((q - base) * M / 256, 0, 255):
--     paper white, ink black, exactly the contrast the network gets. RAW
--     selects base = 0, M = 64 (gray = q / 4, linear).
--   * flat field (FLAT): four copies of the feeder's gains (g_*, Q3.13); each
--     frame buffer word is multiplied by a gain interpolated bilinearly between
--     the four nearest block centres (weights in 16ths of a block, clamped at
--     the window edge, so pixels outside take the edge blocks'), so the block
--     steps of the gains do not show as a grid; before the stretch, and
--     with FEED on hi/lo are the corrected frame's (lev_*, from the feeder's
--     pre-pass), so the monitor shows the image the network gets.
--   * a copy of the feeder's image/result RAM (res_we/res_wa/res_wd, two
--     banks of 256 words: 0..195 pixels, 196..200 scores, 201 result)
--   * every 2^PUBLISH_LOG2 cycles the display state (base, M, FEED, result
--     bank) goes to the video side: hold registers + toggle
-- vclk domain (25.2 MHz): the display state is taken over at the start of
-- vertical blanking, the scores and the result of the shown bank are read in
-- the first blanking line, then each pixel takes six cycles:
--   A geometry + RAM addresses  B font, bars  C RAM data  D multiply
--   E clamp  F composition -> registered outputs.
--
-- CDC: the hold registers are stable for 2^PUBLISH_LOG2 cycles around each
-- toggle; the video side copies them two synchroniser stages after it sees
-- the toggle. The result bank shown is never written while it is shown: the
-- feeder writes the other bank, and only from the next camera frame on
-- (>= 50 ms after the switch), while the video side follows within one
-- publish period plus one video frame (< 18 ms). The frame buffer has no
-- synchronisation (a live image may tear). The SDC cuts the video clock from
-- the other clocks.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.hdmi_layout_pkg.all;

entity hdmi_preview is
    generic(
        CAM_W        : positive := 640;    -- camera frame, shown 1:1 (even)
        CAM_H        : positive := 480;
        X0           : natural  := 96;     -- network window in camera coordinates
        Y0           : natural  := 16;
        WIN          : positive := 448;
        BLOCK_LOG2   : positive := 4;      -- d5m_gray28 block size
        PUBLISH_LOG2 : positive := 16
    );
    port(
        clk       : in  std_logic;
        rst       : in  std_logic;
        frm_ready : in  std_logic;
        frm_min   : in  unsigned(11 + 2 * BLOCK_LOG2 downto 0);
        frm_max   : in  unsigned(11 + 2 * BLOCK_LOG2 downto 0);
        manual    : in  std_logic;
        black     : in  unsigned(11 + 2 * BLOCK_LOG2 downto 0);
        white     : in  unsigned(11 + 2 * BLOCK_LOG2 downto 0);
        min_range : in  unsigned(11 + 2 * BLOCK_LOG2 downto 0);
        raw       : in  std_logic;
        feed      : in  std_logic;
        flat      : in  std_logic;
        g_we      : in  std_logic;                       -- gains as the feeder writes them
        g_wa      : in  unsigned(9 downto 0);
        g_wd      : in  unsigned(15 downto 0);
        lev_ready : in  std_logic;                       -- corrected frame min/max (FLAT, FEED)
        lev_min   : in  unsigned(11 + 2 * BLOCK_LOG2 downto 0);
        lev_max   : in  unsigned(11 + 2 * BLOCK_LOG2 downto 0);
        res_we    : in  std_logic;
        res_wa    : in  unsigned(8 downto 0);
        res_wd    : in  std_logic_vector(31 downto 0);
        res_front : in  std_logic;
        vframes   : out unsigned(31 downto 0);   -- clk domain: video frames sent

        vclk      : in  std_logic;
        fb_addr   : out unsigned(16 downto 0);
        fb_data   : in  unsigned(9 downto 0);
        rgb       : out std_logic_vector(23 downto 0);
        de        : out std_logic;
        hs        : out std_logic;
        vs        : out std_logic
    );
end entity hdmi_preview;

architecture rtl of hdmi_preview is
    constant SUM_W  : positive := 12 + 2 * BLOCK_LOG2;
    constant SHIFT  : positive := 2 + 2 * BLOCK_LOG2;   -- block sum = 2^SHIFT * buffer word
    constant NUM_W  : positive := 16 + SHIFT;
    constant NUM    : unsigned(NUM_W - 1 downto 0) := shift_left(to_unsigned(255, NUM_W), 8 + SHIFT);
    constant M_MAX  : natural  := 2 ** 20 - 1;
    constant RAW_M  : natural  := 64;
    constant CAM_BW : positive := CAM_W / 2;
    constant BB     : positive := 2 ** BLOCK_LOG2;          -- block size in pixels
    constant BH     : natural  := BB / 2;
    constant RES_SCORES : natural := 196;
    constant RES_WORD   : natural := 201;

    subtype base_t is signed(10 downto 0);
    subtype gain_t is unsigned(19 downto 0);

    type res_ram_t is array (0 to 511) of std_logic_vector(31 downto 0);
    signal res_ram : res_ram_t;

    -- clk domain
    type lv_state_t is (LV_IDLE, LV_RANGE, LV_DIV, LV_DONE);
    signal lv_state  : lv_state_t := LV_IDLE;
    signal lv_hi     : unsigned(SUM_W - 1 downto 0) := (others => '0');
    signal lv_lo     : unsigned(SUM_W - 1 downto 0) := (others => '0');
    signal lv_r      : unsigned(SUM_W - 1 downto 0) := (others => '1');
    signal lv_rem    : unsigned(SUM_W downto 0) := (others => '0');
    signal lv_quot   : unsigned(NUM_W - 1 downto 0) := (others => '0');
    signal lv_bit    : natural range 0 to NUM_W - 1 := 0;
    signal lv_base   : base_t := (others => '0');
    signal cur_base  : base_t := (others => '0');
    signal cur_m     : gain_t := to_unsigned(RAW_M, 20);
    signal pub_cnt   : unsigned(PUBLISH_LOG2 - 1 downto 0) := (others => '0');
    signal hold_base : base_t := (others => '0');
    signal hold_m    : gain_t := to_unsigned(RAW_M, 20);
    signal hold_feed : std_logic := '0';
    signal hold_flat : std_logic := '0';
    signal p_flat    : std_logic := '0';
    signal a_flat    : std_logic := '0';
    type gram_t is array (0 to 783) of unsigned(15 downto 0);
    signal gram_00, gram_10, gram_01, gram_11 : gram_t := (others => to_unsigned(8192, 16));
    signal ga00, ga10, ga01, ga11 : natural range 0 to 783 := 0;   -- stage A: four neighbour blocks
    signal gq00, gq10, gq01, gq11 : unsigned(15 downto 0) := to_unsigned(8192, 16);
    subtype w_t is unsigned(8 downto 0);                            -- weights, sum 256
    signal w_a00, w_a10, w_a01, w_a11 : w_t := (others => '0');
    signal w_b00, w_b10, w_b01, w_b11 : w_t := (others => '0');
    signal hold_bank : std_logic := '0';
    signal pub_tgl   : std_logic := '0';
    signal vf_s      : std_logic_vector(2 downto 0) := (others => '0');
    signal vf_cnt    : unsigned(31 downto 0) := (others => '0');

    -- vclk domain
    type pix_t is record
        de, hs, vs     : std_logic;
        cam, inwin     : std_logic;
        border, panel  : std_logic;
        netbox, nframe : std_logic;
        nbyte          : natural range 0 to 3;
        dbox           : std_logic;
        gx             : natural range 0 to 4;
        gy             : natural range 0 to 6;
        g              : natural range 0 to GLYPH_QUEST;   -- glyph of this pixel's digit box
        k              : natural range 0 to 9;
        lbox, bbox     : std_logic;
        lgx            : natural range 0 to 4;
        lgy            : natural range 0 to 6;
        bx             : natural range 0 to BAR_LEN - 1;
        dbit, lbit     : std_logic;
        bar, winner    : std_logic;
        npix           : std_logic_vector(7 downto 0);
    end record;
    constant PIX_0 : pix_t := ('0', '1', '1', '0', '0', '0', '0', '0', '0', 0, '0', 0, 0, 0, 0,
                               '0', '0', 0, 0, 0, '0', '0', '0', '0', (others => '0'));
    -- several digits (feeder word 203): up to 4 small glyphs (scale 3, pitch 20) in the panel
    constant MD_X     : natural := 553;
    constant MD_Y     : natural := DIG_Y + 17;
    constant MD_SCALE : natural := 3;
    constant MD_PITCH : natural := 20;
    type mglyph_t is array (0 to 3) of natural range 0 to GLYPH_QUEST;

    type score_t is array (0 to 9) of signed(15 downto 0);
    type blen_t is array (0 to 9) of natural range 0 to BAR_LEN;

    signal vrst_s    : std_logic_vector(2 downto 0) := (others => '1');
    signal tgl_s     : std_logic_vector(2 downto 0) := (others => '0');
    signal p_base    : base_t := (others => '0');
    signal p_m       : gain_t := to_unsigned(RAW_M, 20);
    signal p_feed    : std_logic := '0';
    signal p_bank    : std_logic := '0';
    signal a_base    : base_t := (others => '0');
    signal a_m       : gain_t := to_unsigned(RAW_M, 20);
    signal a_feed    : std_logic := '0';
    signal a_bank    : std_logic := '0';
    signal vf_tgl    : std_logic := '0';
    signal hcnt      : natural range 0 to H_TOTAL - 1 := 0;
    signal vcnt      : natural range 0 to V_TOTAL - 1 := 0;
    signal sc        : score_t := (others => (others => '0'));
    signal blen      : blen_t := (others => 0);
    signal r_valid   : std_logic := '0';
    signal r_nodig   : std_logic := '0';                 -- result word bit 30: no digit
    signal r_unsure  : std_logic := '0';                 -- result word bit 17: unsure (small score margin)
    signal r_multi   : std_logic_vector(31 downto 0) := (others => '0');  -- word 203: several digits
    signal m_n       : natural range 0 to 4 := 0;        -- digits shown small (0: one big digit)
    signal m_g       : mglyph_t := (others => GLYPH_DASH);
    signal r_arg     : unsigned(15 downto 0) := (others => '0');
    signal show      : std_logic := '0';
    signal digit     : natural range 0 to GLYPH_QUEST := GLYPH_DASH;
    signal win_k     : natural range 0 to 15 := 15;      -- winning score row (15: none)
    signal res_raddr : unsigned(8 downto 0) := (others => '0');
    signal res_q     : std_logic_vector(31 downto 0) := (others => '0');
    signal fb_addr_r : unsigned(16 downto 0) := (others => '0');
    signal s1, s2, s3, s4, s5 : pix_t := PIX_0;
    signal d3        : signed(14 downto 0) := (others => '0');
    signal prod4     : signed(35 downto 0) := (others => '0');
    signal g5        : unsigned(7 downto 0) := (others => '0');
    signal rgb_r     : std_logic_vector(23 downto 0) := (others => '0');
    signal de_r      : std_logic := '0';
    signal hs_r      : std_logic := '1';
    signal vs_r      : std_logic := '1';

    function b(c : boolean) return std_logic is
    begin
        if c then return '1'; else return '0'; end if;
    end function;
begin
    -- ======================== clk domain ========================

    levels : process(clk)
        variable r     : unsigned(SUM_W - 1 downto 0);
        variable rem_v : unsigned(SUM_W downto 0);
    begin
        if rising_edge(clk) then
            if rst = '1' then
                lv_state <= LV_IDLE;
                cur_base <= (others => '0');
                cur_m    <= to_unsigned(RAW_M, 20);
            else
                case lv_state is
                    when LV_IDLE =>
                        if flat = '1' and feed = '1' then       -- the corrected frame's levels
                            if lev_ready = '1' then
                                if manual = '1' then
                                    lv_hi <= white;
                                    lv_lo <= black;
                                else
                                    lv_hi <= lev_max;
                                    lv_lo <= lev_min;
                                end if;
                                lv_state <= LV_RANGE;
                            end if;
                        elsif frm_ready = '1' then
                            if manual = '1' then
                                lv_hi <= white;
                                lv_lo <= black;
                            else
                                lv_hi <= frm_max;
                                lv_lo <= frm_min;
                            end if;
                            lv_state <= LV_RANGE;
                        end if;

                    when LV_RANGE =>
                        if lv_hi > lv_lo then
                            r := lv_hi - lv_lo;
                        else
                            r := (others => '0');
                        end if;
                        if r < min_range then
                            r := min_range;
                        end if;
                        if r = 0 then
                            r := to_unsigned(1, SUM_W);
                        end if;
                        lv_r     <= r;
                        lv_base  <= resize(shift_right(signed('0' & lv_hi) - signed('0' & r), SHIFT), 11);
                        lv_rem   <= (others => '0');
                        lv_quot  <= (others => '0');
                        lv_bit   <= NUM_W - 1;
                        lv_state <= LV_DIV;

                    when LV_DIV =>                     -- one quotient bit per cycle
                        rem_v := lv_rem(SUM_W - 1 downto 0) & NUM(lv_bit);
                        if rem_v >= ('0' & lv_r) then
                            rem_v := rem_v - ('0' & lv_r);
                            lv_quot(lv_bit) <= '1';
                        end if;
                        lv_rem <= rem_v;
                        if lv_bit = 0 then
                            lv_state <= LV_DONE;
                        else
                            lv_bit <= lv_bit - 1;
                        end if;

                    when LV_DONE =>
                        cur_base <= lv_base;
                        if lv_quot > M_MAX then
                            cur_m <= to_unsigned(M_MAX, 20);
                        else
                            cur_m <= resize(lv_quot, 20);
                        end if;
                        lv_state <= LV_IDLE;
                end case;
            end if;
        end if;
    end process;

    publish : process(clk)
    begin
        if rising_edge(clk) then
            pub_cnt <= pub_cnt + 1;
            if pub_cnt = 0 then
                if raw = '1' then
                    hold_base <= (others => '0');
                    hold_m    <= to_unsigned(RAW_M, 20);
                else
                    hold_base <= cur_base;
                    hold_m    <= cur_m;
                end if;
                hold_feed <= feed;
                hold_flat <= flat;
                hold_bank <= res_front;
                pub_tgl   <= not pub_tgl;
            end if;

            vf_s <= vf_s(1 downto 0) & vf_tgl;
            if rst = '1' then
                vf_cnt <= (others => '0');
            elsif vf_s(2) /= vf_s(1) then
                vf_cnt <= vf_cnt + 1;
            end if;
        end if;
    end process;
    vframes <= vf_cnt;

    res_wr : process(clk)
    begin
        if rising_edge(clk) then
            if res_we = '1' then
                res_ram(to_integer(res_wa)) <= res_wd;
            end if;
            if g_we = '1' and to_integer(g_wa) < 784 then
                gram_00(to_integer(g_wa)) <= g_wd;
                gram_10(to_integer(g_wa)) <= g_wd;
                gram_01(to_integer(g_wa)) <= g_wd;
                gram_11(to_integer(g_wa)) <= g_wd;
            end if;
        end if;
    end process;

    -- ======================== vclk domain ========================

    res_rd : process(vclk)
    begin
        if rising_edge(vclk) then
            res_q <= res_ram(to_integer(res_raddr));
            gq00  <= gram_00(ga00);
            gq10  <= gram_10(ga10);
            gq01  <= gram_01(ga01);
            gq11  <= gram_11(ga11);
        end if;
    end process;

    video : process(vclk)
        variable x, y   : natural range 0 to 1023;
        variable camv   : boolean;
        variable inwin  : boolean;
        variable netbox : boolean;
        variable dbox   : boolean;
        variable bars   : boolean;
        variable cx, cy : natural range 0 to 27;
        variable gbx, gby : natural range 0 to 27;
        variable gfx, gfy : natural range 0 to 16;
        variable gi       : unsigned(25 downto 0);
        variable n      : natural range 0 to 783;
        variable by     : natural range 0 to 10 * BAR_PITCH - 1;
        variable k      : natural range 0 to 9;
        variable rr     : natural range 0 to BAR_PITCH - 1;
        variable t      : signed(35 downto 0);
        variable g      : unsigned(7 downto 0);
    begin
        if rising_edge(vclk) then
            vrst_s <= vrst_s(1 downto 0) & rst;

            -- Display state from the clk domain
            tgl_s <= tgl_s(1 downto 0) & pub_tgl;
            if tgl_s(2) /= tgl_s(1) then
                p_base <= hold_base;
                p_m    <= hold_m;
                p_feed <= hold_feed;
                p_flat <= hold_flat;
                p_bank <= hold_bank;
            end if;

            -- Timing
            if hcnt = H_TOTAL - 1 then
                hcnt <= 0;
                if vcnt = V_TOTAL - 1 then
                    vcnt <= 0;
                else
                    vcnt <= vcnt + 1;
                end if;
            else
                hcnt <= hcnt + 1;
            end if;

            -- Frame-level state, during vertical blanking
            if vcnt = V_ACTIVE and hcnt = 0 then
                a_base <= p_base;
                a_m    <= p_m;
                a_feed <= p_feed;
                a_flat <= p_flat;
                a_bank <= p_bank;
                vf_tgl <= not vf_tgl;
            end if;
            if vcnt = V_ACTIVE + 1 then                -- read words 196..201 and 203 of the bank
                if hcnt < 6 then
                    res_raddr <= a_bank & to_unsigned(RES_SCORES + hcnt, 8);
                elsif hcnt = 6 then
                    res_raddr <= a_bank & to_unsigned(RES_SCORES + 7, 8);
                end if;
                if hcnt >= 2 and hcnt < 7 then
                    sc(2 * (hcnt - 2))     <= signed(res_q(15 downto 0));
                    sc(2 * (hcnt - 2) + 1) <= signed(res_q(31 downto 16));
                elsif hcnt = 7 then
                    r_valid <= res_q(31);
                    r_nodig <= res_q(30);
                    r_unsure <= res_q(17);
                    r_arg   <= unsigned(res_q(15 downto 0));
                elsif hcnt = 8 then
                    r_multi <= res_q;
                end if;
            end if;
            if vcnt = V_ACTIVE + 2 and hcnt = 0 then
                for o in 0 to 9 loop
                    if sc(o) < 0 then
                        blen(o) <= 0;
                    elsif sc(o) >= BAR_LEN * 2 ** BAR_SHIFT then
                        blen(o) <= BAR_LEN;
                    else
                        blen(o) <= to_integer(shift_right(sc(o), BAR_SHIFT));
                    end if;
                end loop;
                show  <= a_feed and r_valid;
                digit <= GLYPH_DASH;
                win_k <= 15;
                if a_feed = '1' and r_valid = '1' and r_nodig = '0' and r_arg < 10 then
                    if r_unsure = '1' then
                        digit <= GLYPH_QUEST;            -- the best score is barely ahead
                    else
                        digit <= to_integer(r_arg);
                    end if;
                    win_k <= to_integer(r_arg);
                end if;
                -- several digits: two or more are shown small, left to right ("?" if unsure)
                m_n <= 0;
                if a_feed = '1' and r_valid = '1' and r_multi(31) = '1'
                   and to_integer(unsigned(r_multi(30 downto 28))) >= 2 then
                    m_n <= to_integer(unsigned(r_multi(30 downto 28)));
                end if;
                for k in 0 to 3 loop
                    if r_multi(24 + k) = '1' then
                        m_g(k) <= GLYPH_QUEST;
                    elsif unsigned(r_multi(4 * k + 3 downto 4 * k)) < 10 then
                        m_g(k) <= to_integer(unsigned(r_multi(4 * k + 3 downto 4 * k)));
                    else
                        m_g(k) <= GLYPH_DASH;
                    end if;
                end loop;
            end if;

            -- A: geometry of pixel (hcnt, vcnt), RAM addresses
            x := hcnt;
            y := vcnt;
            s1.de <= b(x < H_ACTIVE and y < V_ACTIVE);
            s1.hs <= b(not (x >= HS_START and x < HS_START + H_SYNC));
            s1.vs <= b(not ((y = VS_START and x >= HS_START) or
                            (y > VS_START and y < VS_START + V_SYNC) or
                            (y = VS_START + V_SYNC and x < HS_START)));
            camv := x < CAM_W and y < CAM_H;
            s1.cam <= b(camv);
            if camv then
                fb_addr_r <= to_unsigned((y / 2) * CAM_BW + x / 2, 17);
            else
                fb_addr_r <= (others => '0');
            end if;
            -- flat field: the four block centres around the pixel (centre of block b at
            -- X0 + B*b + B/2), weights in 16ths, clamped at the outer centres
            if x < X0 + BH then gbx := 0; gfx := 0;
            elsif x >= X0 + BH + 27 * BB then gbx := 26; gfx := 16;
            else
                gbx := (x - X0 - BH) / BB;
                gfx := ((x - X0 - BH) mod BB) * 16 / BB;
                if gbx = 27 then gbx := 26; gfx := 16; end if;
            end if;
            if y < Y0 + BH then gby := 0; gfy := 0;
            elsif y >= Y0 + BH + 27 * BB then gby := 26; gfy := 16;
            else
                gby := (y - Y0 - BH) / BB;
                gfy := ((y - Y0 - BH) mod BB) * 16 / BB;
                if gby = 27 then gby := 26; gfy := 16; end if;
            end if;
            ga00 <= gby * 28 + gbx;
            ga10 <= gby * 28 + gbx + 1;
            ga01 <= (gby + 1) * 28 + gbx;
            ga11 <= (gby + 1) * 28 + gbx + 1;
            w_a00 <= to_unsigned((16 - gfx) * (16 - gfy), 9);
            w_a10 <= to_unsigned(gfx * (16 - gfy), 9);
            w_a01 <= to_unsigned((16 - gfx) * gfy, 9);
            w_a11 <= to_unsigned(gfx * gfy, 9);
            inwin := x >= X0 and x < X0 + WIN and y >= Y0 and y < Y0 + WIN;
            s1.inwin  <= b(inwin);
            s1.border <= b(x + 2 >= X0 and x < X0 + WIN + 2 and y + 2 >= Y0 and y < Y0 + WIN + 2
                           and not inwin);
            s1.panel  <= b(x >= PANEL_X);

            netbox := x >= NET_X and x < NET_X + NET_SIZE and y >= NET_Y and y < NET_Y + NET_SIZE;
            s1.netbox <= b(netbox);
            s1.nframe <= b(x + 1 >= NET_X and x <= NET_X + NET_SIZE and y + 1 >= NET_Y
                           and y <= NET_Y + NET_SIZE and not netbox);
            if netbox then
                cx := ((x - NET_X) * 43) / 128;        -- = (x - NET_X) / 3 for 0..83
                cy := ((y - NET_Y) * 43) / 128;
                n  := cy * 28 + cx;
                res_raddr <= a_bank & to_unsigned(n / 4, 8);
                s1.nbyte  <= n mod 4;
            end if;

            if m_n >= 2 then                           -- several digits, small
                dbox := x >= MD_X and x < MD_X + m_n * MD_PITCH and y >= MD_Y and y < MD_Y + 7 * MD_SCALE
                        and (x - MD_X) mod MD_PITCH < 5 * MD_SCALE;
            else
                dbox := x >= DIG_X and x < DIG_X + 5 * DIG_SCALE and y >= DIG_Y and y < DIG_Y + 7 * DIG_SCALE;
            end if;
            s1.dbox <= b(dbox);
            s1.g    <= digit;
            if dbox and m_n >= 2 then
                s1.gx <= ((x - MD_X) mod MD_PITCH) / MD_SCALE;
                s1.gy <= (y - MD_Y) / MD_SCALE;
                s1.g  <= m_g((x - MD_X) / MD_PITCH);
            elsif dbox then
                s1.gx <= (x - DIG_X) / DIG_SCALE;
                s1.gy <= (y - DIG_Y) / DIG_SCALE;
            else
                s1.gx <= 0;
                s1.gy <= 0;
            end if;

            bars := y >= BAR_Y and y < BAR_Y + 10 * BAR_PITCH;
            if bars then
                by := y - BAR_Y;
                k  := (by * 586) / 16384;              -- = by / 28 for 0..279
                rr := by - k * BAR_PITCH;
            else
                k  := 0;
                rr := 0;
            end if;
            s1.k <= k;
            if bars and x >= LBL_X and x < LBL_X + 10 and rr >= LBL_DY and rr < LBL_DY + 14 then
                s1.lbox <= '1';
                s1.lgx  <= (x - LBL_X) / 2;
                s1.lgy  <= (rr - LBL_DY) / 2;
            else
                s1.lbox <= '0';
                s1.lgx  <= 0;
                s1.lgy  <= 0;
            end if;
            if bars and x >= BAR_X and x < BAR_X + BAR_LEN and rr >= BAR_DY and rr < BAR_DY + BAR_H then
                s1.bbox <= '1';
                s1.bx   <= x - BAR_X;
            else
                s1.bbox <= '0';
                s1.bx   <= 0;
            end if;

            -- B: font and bars (RAM reads in flight)
            s2      <= s1;
            s2.dbit <= glyph_bit(s1.g, s1.gy, s1.gx);
            s2.lbit <= glyph_bit(s1.k, s1.lgy, s1.lgx);
            s2.bar  <= b(s1.bx < blen(s1.k));
            s2.winner <= b(s1.k = win_k);

            -- C: RAM data
            s3 <= s2;
            w_b00 <= w_a00;                            -- (stage B: weights wait for the gain RAMs)
            w_b10 <= w_a10;
            w_b01 <= w_a01;
            w_b11 <= w_a11;
            case s2.nbyte is
                when 0      => s3.npix <= res_q(7 downto 0);
                when 1      => s3.npix <= res_q(15 downto 8);
                when 2      => s3.npix <= res_q(23 downto 16);
                when others => s3.npix <= res_q(31 downto 24);
            end case;
            if a_flat = '1' then
                gi := resize(gq00 * w_b00, 26) + resize(gq10 * w_b10, 26)
                      + resize(gq01 * w_b01, 26) + resize(gq11 * w_b11, 26);         -- gain * 256
                d3 <= signed('0' & resize(shift_right(fb_data * gi(23 downto 8), 13), 14)) - resize(a_base, 15);
            else
                d3 <= signed(resize(fb_data, 15)) - resize(a_base, 15);
            end if;

            -- D: multiply
            s4    <= s3;
            prod4 <= d3 * signed('0' & a_m);

            -- E: clamp
            s5 <= s4;
            t  := shift_right(prod4, 8);
            if t < 0 then
                g5 <= (others => '0');
            elsif t > 255 then
                g5 <= (others => '1');
            else
                g5 <= unsigned(t(7 downto 0));
            end if;

            -- F: composition
            de_r <= s5.de;
            hs_r <= s5.hs;
            vs_r <= s5.vs;
            if s5.inwin = '1' then
                g := g5;
            else
                g := '0' & g5(7 downto 1);             -- dim what the network does not see
            end if;
            if s5.de = '0' then
                rgb_r <= C_BLACK;
            elsif s5.panel = '1' then
                if s5.netbox = '1' then
                    if show = '1' then
                        rgb_r <= s5.npix & s5.npix & s5.npix;
                    else
                        rgb_r <= C_BLACK;
                    end if;
                elsif s5.nframe = '1' then
                    rgb_r <= C_FRAME;
                elsif s5.dbox = '1' and s5.dbit = '1' then
                    if show = '1' then
                        rgb_r <= C_TEXT;
                    else
                        rgb_r <= C_OFF;
                    end if;
                elsif s5.lbox = '1' and s5.lbit = '1' then
                    if s5.winner = '1' then
                        rgb_r <= C_TEXT;
                    else
                        rgb_r <= C_LABEL;
                    end if;
                elsif s5.bbox = '1' and s5.bar = '1' and show = '1' then
                    if s5.winner = '1' then
                        rgb_r <= C_ON;
                    else
                        rgb_r <= C_BAR;
                    end if;
                else
                    rgb_r <= C_PANEL;
                end if;
            elsif s5.border = '1' then
                if a_feed = '1' then
                    rgb_r <= C_ON;
                else
                    rgb_r <= C_OFF;
                end if;
            elsif s5.cam = '1' then
                rgb_r <= std_logic_vector(g) & std_logic_vector(g) & std_logic_vector(g);
            else
                rgb_r <= C_BLACK;
            end if;

            if vrst_s(2) = '1' then
                hcnt   <= 0;
                vcnt   <= 0;
                a_feed <= '0';
                show   <= '0';
                digit  <= GLYPH_DASH;
                win_k  <= 15;
            end if;
        end if;
    end process;

    fb_addr <= fb_addr_r;
    rgb     <= rgb_r;
    de      <= de_r;
    hs      <= hs_r;
    vs      <= vs_r;
end architecture rtl;
