# =============================================================================
# sim/xsim_gui.tcl - executed when run_sim.ps1 is called with -Gui.
# Logs all signals, adds the testbench's top-level signals to the wave window
# and runs to completion. Expand the "dut" scope in the Scope panel to add
# internal signals (e.g. dut/u_mxu/u_array) and re-run with "restart; run all".
# =============================================================================
log_wave -recursive *
add_wave [get_objects]
run all
