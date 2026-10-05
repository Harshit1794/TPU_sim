// =============================================================================
// File        : rtl/core/pe.sv
// Project     : GestureTPU
// Description : Processing Element (PE) - one INT8 multiply-accumulate cell of
//               the weight-stationary systolic array.
//
//   Data movement (one clock edge, only when en_i = 1):
//     weight : held in w_q. Loaded by shifting DOWN the column (w_i -> w_q -> w_o)
//              while w_load_i = 1.
//     act    : a_i/a_valid_i  enter from the LEFT,  registered to a_o (RIGHT).
//     psum   : psum_i         enters from the TOP,   psum_o = psum_i + a_i * w_q
//              is registered and leaves at the BOTTOM.
//
//   active_o = 1 when this PE performed a valid MAC on the last enabled edge
//              (used for LED / wavefront visualisation and perf counters).
//
//   Latency : 1 cycle (activation and partial sum are both registered).
// =============================================================================
`timescale 1ns/1ps

module pe
  import tpu_pkg::*;
(
  input  logic                     clk_i,
  input  logic                     rst_i,      // sync, active-high
  input  logic                     en_i,       // global clock-enable (step mode)

  // weight shift-load chain (top -> bottom)
  input  logic                     w_load_i,
  input  logic signed [DATA_W-1:0] w_i,
  output logic signed [DATA_W-1:0] w_o,

  // activation path (left -> right)
  input  logic signed [DATA_W-1:0] a_i,
  input  logic                     a_valid_i,
  output logic signed [DATA_W-1:0] a_o,
  output logic                     a_valid_o,

  // partial-sum path (top -> bottom)
  input  logic signed [ACC_W-1:0]  psum_i,
  output logic signed [ACC_W-1:0]  psum_o,

  // debug
  output logic                     active_o
);

  logic signed [DATA_W-1:0]   w_q;     // stationary weight
  logic signed [2*DATA_W-1:0] prod;    // INT8 x INT8 = INT16
  logic signed [ACC_W-1:0]    prod_ext;

  assign prod     = a_i * w_q;
  assign prod_ext = {{(ACC_W-2*DATA_W){prod[2*DATA_W-1]}}, prod};  // sign-extend

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      w_q       <= '0;
      a_o       <= '0;
      a_valid_o <= 1'b0;
      psum_o    <= '0;
    end else if (en_i) begin
      if (w_load_i) w_q <= w_i;
      a_o       <= a_i;
      a_valid_o <= a_valid_i;
      psum_o    <= psum_i + prod_ext;
    end
  end

  assign w_o      = w_q;
  assign active_o = a_valid_o;

endmodule : pe
