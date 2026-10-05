# =============================================================================
# sim/rtl_files.f - RTL compile order (paths relative to the REPO ROOT).
# Lines starting with '#' are comments. The package MUST come first.
# run_sim.ps1 reads this list; vivado/create_project.tcl globs the folders.
# =============================================================================

# --- package ---
rtl/pkg/tpu_pkg.sv

# --- memories ---
rtl/mem/sync_ram.sv
rtl/mem/act_buffer.sv

# --- datapath ---
rtl/core/pe.sv
rtl/core/systolic_array.sv
rtl/core/skew_buffer.sv
rtl/core/deskew_buffer.sv
rtl/core/matmul_unit.sv
rtl/core/accumulator.sv
rtl/core/requant_relu.sv
rtl/core/argmax_stream.sv

# --- control ---
rtl/ctrl/layer_table.sv
rtl/ctrl/perf_counters.sv
rtl/ctrl/tpu_controller.sv

# --- core top ---
rtl/tpu_core.sv
