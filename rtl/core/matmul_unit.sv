// =============================================================================
// File        : rtl/core/matmul_unit.sv
// Project     : GestureTPU
// Description : Matrix-Multiply Unit ("MXU") = skew_buffer + systolic_array +
//               deskew_buffer. Computes one vector-matrix product per input
//               vector against the N x N weight tile currently held in the PEs:
//
//                   y[n] = sum_{k=0..N-1} x[k] * W[k][n]
//
//   Weight load : assert w_load_i for N enabled cycles, presenting tile rows
//                 in the order W[N-1], W[N-2], ..., W[0] on w_row_i (they shift
//                 down, so the first row presented ends up in the bottom row).
//                 Do not stream vectors while loading weights.
//   Streaming   : present x_i with x_valid_i for one cycle per vector. Vectors
//                 may be issued back-to-back (one per cycle).
//   Latency     : y_valid_o rises exactly 2N-1 enabled cycles after x_valid_i.
// =============================================================================
`timescale 1ns/1ps

module matmul_unit
  import tpu_pkg::*;
#(
  parameter int N = 4
)(
  input  logic                     clk_i,
  input  logic                     rst_i,
  input  logic                     en_i,

  // weight tile load
  input  logic                     w_load_i,
  input  logic signed [DATA_W-1:0] w_row_i [N],

  // input vector
  input  logic signed [DATA_W-1:0] x_i     [N],
  input  logic                     x_valid_i,

  // output vector
  output logic signed [ACC_W-1:0]  y_o     [N],
  output logic                     y_valid_o,

  // debug
  output logic [N*N-1:0]           pe_active_o
);

  logic signed [DATA_W-1:0] x_skewed  [N];
  logic                     xv_skewed [N];
  logic signed [ACC_W-1:0]  psum_bot  [N];
  logic                     psv_bot   [N];

  skew_buffer #(.N(N), .W(DATA_W)) u_skew (
    .clk_i   (clk_i),
    .rst_i   (rst_i),
    .en_i    (en_i),
    .d_i     (x_i),
    .valid_i (x_valid_i),
    .d_o     (x_skewed),
    .valid_o (xv_skewed)
  );

  systolic_array #(.N(N)) u_array (
    .clk_i               (clk_i),
    .rst_i               (rst_i),
    .en_i                (en_i),
    .w_load_i            (w_load_i),
    .w_top_i             (w_row_i),
    .a_left_i            (x_skewed),
    .a_valid_left_i      (xv_skewed),
    .psum_bottom_o       (psum_bot),
    .psum_valid_bottom_o (psv_bot),
    .pe_active_o         (pe_active_o)
  );

  deskew_buffer #(.N(N), .W(ACC_W)) u_deskew (
    .clk_i   (clk_i),
    .rst_i   (rst_i),
    .en_i    (en_i),
    .d_i     (psum_bot),
    .valid_i (psv_bot),
    .d_o     (y_o),
    .valid_o (y_valid_o)
  );

endmodule : matmul_unit
