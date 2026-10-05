// =============================================================================
// File        : rtl/core/accumulator.sv
// Project     : GestureTPU
// Description : N x INT32 accumulators. A layer with K inputs is processed as
//               K/N input tiles; each tile's MXU result is added here so that
//               after the last tile acc_o[n] = sum over ALL K inputs.
//
//   clear_i  : zero all accumulators (start of an output tile)
//   acc_en_i : acc[n] <= acc[n] + y_i[n]
// =============================================================================
`timescale 1ns/1ps

module accumulator
  import tpu_pkg::*;
#(
  parameter int N = 4
)(
  input  logic                    clk_i,
  input  logic                    rst_i,
  input  logic                    en_i,
  input  logic                    clear_i,
  input  logic                    acc_en_i,
  input  logic signed [ACC_W-1:0] y_i   [N],
  output logic signed [ACC_W-1:0] acc_o [N]
);

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      for (int n = 0; n < N; n++) acc_o[n] <= '0;
    end else if (en_i) begin
      if (clear_i) begin
        for (int n = 0; n < N; n++) acc_o[n] <= '0;
      end else if (acc_en_i) begin
        for (int n = 0; n < N; n++) acc_o[n] <= acc_o[n] + y_i[n];
      end
    end
  end

endmodule : accumulator
