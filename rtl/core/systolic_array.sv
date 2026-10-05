// =============================================================================
// File        : rtl/core/systolic_array.sv
// Project     : GestureTPU
// Description : N x N grid of PEs (weight-stationary).
//
//                 w_top_i[0]  w_top_i[1] ... (weights shift down when w_load_i)
//                     |           |
//   a_left_i[0] --> PE[0][0] --> PE[0][1] --> ...      row r  <-> input  index k
//                     |           |
//   a_left_i[1] --> PE[1][0] --> PE[1][1] --> ...      col c  <-> output index n
//                     |           |
//                    ...         ...
//                     v           v
//             psum_bottom_o[0]  psum_bottom_o[1] ...
//
//   PE[k][n] holds W[k][n]; column n produces y[n] = sum_k x[k] * W[k][n].
//   Inputs must arrive SKEWED (row k delayed by k cycles) - see skew_buffer.
//   Column n's result leaves the bottom N+n cycles after x[0] entered row 0.
//
//   pe_active_o is row-major: bit (r*N + c) = PE[r][c].
// =============================================================================
`timescale 1ns/1ps

module systolic_array
  import tpu_pkg::*;
#(
  parameter int N = 4
)(
  input  logic                     clk_i,
  input  logic                     rst_i,
  input  logic                     en_i,

  input  logic                     w_load_i,
  input  logic signed [DATA_W-1:0] w_top_i        [N],  // weights into top of each column
  input  logic signed [DATA_W-1:0] a_left_i       [N],  // activations into each row
  input  logic                     a_valid_left_i [N],

  output logic signed [ACC_W-1:0]  psum_bottom_o       [N],
  output logic                     psum_valid_bottom_o [N],
  output logic [N*N-1:0]           pe_active_o
);

  // Interconnect: horizontal (activation) and vertical (weight, psum) buses.
  wire signed [DATA_W-1:0] a_bus  [N][N+1];   // a_bus[r][c] = input to PE[r][c]
  wire                     av_bus [N][N+1];
  wire signed [DATA_W-1:0] w_bus  [N+1][N];   // w_bus[r][c] = weight input to PE[r][c]
  wire signed [ACC_W-1:0]  p_bus  [N+1][N];   // p_bus[r][c] = psum   input to PE[r][c]

  for (genvar r = 0; r < N; r++) begin : g_row_edge
    assign a_bus[r][0]  = a_left_i[r];
    assign av_bus[r][0] = a_valid_left_i[r];
  end

  for (genvar c = 0; c < N; c++) begin : g_col_edge
    assign w_bus[0][c]            = w_top_i[c];
    assign p_bus[0][c]            = '0;              // top row starts from zero
    assign psum_bottom_o[c]       = p_bus[N][c];
    assign psum_valid_bottom_o[c] = av_bus[N-1][c+1]; // registered with the psum
  end

  for (genvar r = 0; r < N; r++) begin : g_r
    for (genvar c = 0; c < N; c++) begin : g_c
      pe u_pe (
        .clk_i     (clk_i),
        .rst_i     (rst_i),
        .en_i      (en_i),
        .w_load_i  (w_load_i),
        .w_i       (w_bus[r][c]),
        .w_o       (w_bus[r+1][c]),
        .a_i       (a_bus[r][c]),
        .a_valid_i (av_bus[r][c]),
        .a_o       (a_bus[r][c+1]),
        .a_valid_o (av_bus[r][c+1]),
        .psum_i    (p_bus[r][c]),
        .psum_o    (p_bus[r+1][c]),
        .active_o  (pe_active_o[r*N + c])
      );
    end
  end

endmodule : systolic_array
