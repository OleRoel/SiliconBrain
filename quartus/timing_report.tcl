# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
# Worst setup/hold slack of the full GHRD build (all corners), split into
# paths into nn_core, into the camera block cam_0 (if built) and everything
# else, plus detailed paths in build/ghrd/timing_paths.rpt.
#
# Usage: make timing   (runs: cd build/ghrd && quartus_sta -t ../../quartus/timing_report.tcl)
project_open golden_top -revision golden_top
create_timing_netlist
read_sdc
update_timing_netlist
file delete timing_paths.rpt

proc worst {kind args} {
  set p [get_timing_paths -$kind -npaths 1 {*}$args]
  if {[get_collection_size $p] == 0} { return "-" }
  foreach_in_collection x $p { return [format "%.3f" [get_path_info $x -slack]] }
}

set core [get_registers -nowarn *nn_core_0*]
set cam  [get_registers -nowarn *cam_0*]
puts [format "%-36s %10s %10s" "Paths" "setup ns" "hold ns"]
foreach corner [get_available_operating_conditions] {
  set_operating_conditions $corner
  update_timing_netlist
  puts [format "%-36s %10s %10s" "nn_core ($corner)" [worst setup -to $core] [worst hold -to $core]]
  if {[get_collection_size $cam] > 0} {
    puts [format "%-36s %10s %10s" "cam_0 ($corner)" [worst setup -to $cam] [worst hold -to $cam]]
    report_timing -setup -to $cam -npaths 10 -detail summary -panel_name "cam_0 setup $corner" -file timing_paths.rpt -append
  }
  puts [format "%-36s %10s %10s" "whole design ($corner)" [worst setup] [worst hold]]
  report_timing -setup -to $core -npaths 10 -detail summary -panel_name "nn_core setup $corner" -file timing_paths.rpt -append
  report_timing -hold  -to $core -npaths 10 -detail summary -panel_name "nn_core hold $corner"  -file timing_paths.rpt -append
  report_timing -setup -npaths 10 -detail summary -panel_name "design setup $corner" -file timing_paths.rpt -append
  report_timing -hold  -npaths 10 -detail summary -panel_name "design hold $corner"  -file timing_paths.rpt -append
}
delete_timing_netlist
project_close
