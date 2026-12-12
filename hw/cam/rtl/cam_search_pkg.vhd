-- SPDX-FileCopyrightText: 2026 Ole Roel
-- SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
-- Types shared by d5m_levels, cam_search and cam_nn: four neighbouring blocks
-- of a pyramid row (d5m_levels' read port).
library ieee;
use ieee.numeric_std.all;

package cam_search_pkg is
    type lv4_t is array (0 to 3) of unsigned(9 downto 0);
end package cam_search_pkg;
