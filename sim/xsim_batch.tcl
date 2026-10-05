# =============================================================================
# sim/xsim_batch.tcl - executed by xsim in batch mode (run_sim.ps1).
# Records every signal into the waveform database (.wdb) so you can inspect
# it afterwards with:  xsim --gui <snapshot>.wdb   (or run_sim.ps1 -Gui)
# =============================================================================
log_wave -recursive *
run all
quit
