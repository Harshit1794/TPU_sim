# =============================================================================
# vivado/create_project.tcl - (re)create the GestureTPU Vivado GUI project.
# =============================================================================
# The project itself (vivado/build/) is a GENERATED artefact and is not
# committed to git - the source files in rtl/ and tb/ are the single source of
# truth. Re-run this script any time to get a fresh project.
#
# Usage:
#   GUI   : Vivado -> Tools -> Run Tcl Script... -> vivado/create_project.tcl
#   Shell : vivado -mode batch -source vivado/create_project.tcl
#           vivado -mode batch -source vivado/create_project.tcl -tclargs <part>
#
# Default part = xc7a35tcpg236-1 (Basys 3). The RTL is board-independent, so
# any part works for simulation; pass a different part once the lab board is
# known (e.g. xc7a100tcsg324-1 for Nexys A7, xc7z020clg400-1 for PYNQ-Z2).
#
# After opening: Flow Navigator -> SIMULATION -> Run Simulation ->
#                Run Behavioral Simulation  (top = tb_tpu_core by default).
# To simulate another testbench: Sources -> Simulation Sources -> sim_1 ->
#   right-click a tb_* file -> "Set as Top", then Run Simulation again.
# To change the array size: Settings -> Simulation -> Elaboration ->
#   "Generics/Parameters" -> N=8   (or: set_property generic N=8 [get_filesets sim_1])
# =============================================================================

set script_dir [file dirname [file normalize [info script]]]
set root       [file normalize [file join $script_dir ..]]
set proj_dir   [file join $script_dir build]
set proj_name  gesture_tpu

set part xc7a35tcpg236-1
if {[llength $argv] > 0} { set part [lindex $argv 0] }

puts "INFO: creating $proj_name for part $part in $proj_dir"
create_project $proj_name $proj_dir -part $part -force
set_property target_language Verilog [current_project]

# -----------------------------------------------------------------------------
# Design sources - same order as sim/rtl_files.f (package first)
# -----------------------------------------------------------------------------
set rtl_files {}
set fh [open [file join $root sim rtl_files.f] r]
foreach line [split [read $fh] "\n"] {
  set l [string trim $line]
  if {$l eq "" || [string index $l 0] eq "#"} { continue }
  lappend rtl_files [file join $root $l]
}
close $fh

add_files -fileset sources_1 -norecurse $rtl_files
set_property file_type SystemVerilog [get_files $rtl_files]
set_property top tpu_core [get_filesets sources_1]

# -----------------------------------------------------------------------------
# Simulation sources - reference package + every tb/tb_*.sv
# -----------------------------------------------------------------------------
set tb_files [list [file join $root tb common tpu_ref_pkg.sv]]
foreach f [lsort [glob -nocomplain [file join $root tb tb_*.sv]]] { lappend tb_files $f }

add_files -fileset sim_1 -norecurse $tb_files
set_property file_type SystemVerilog [get_files $tb_files]
set_property top     tb_tpu_core    [get_filesets sim_1]
set_property top_lib xil_defaultlib [get_filesets sim_1]

# run until the testbench calls $finish, and record all signals
set_property -name {xsim.simulate.runtime}         -value {all}  -objects [get_filesets sim_1]
set_property -name {xsim.simulate.log_all_signals} -value {true} -objects [get_filesets sim_1]

update_compile_order -fileset sources_1
update_compile_order -fileset sim_1

puts "INFO: project ready -> [file join $proj_dir $proj_name.xpr]"
puts "INFO: design top = tpu_core, simulation top = tb_tpu_core"
