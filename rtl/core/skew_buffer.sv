// =============================================================================
// File        : rtl/core/skew_buffer.sv
// Project     : GestureTPU
// Description : Input skew (triangular delay line). Lane i is delayed by i
//               cycles so that x[k] reaches row k of the array exactly when the
//               partial sum for the same vector arrives from row k-1.
//
//                 lane 0 : ------------------> (0 cycles, combinational)
//                 lane 1 : --[R]-------------> (1 cycle)
//                 lane 2 : --[R]--[R]--------> (2 cycles)
//                 ...
//
//   Data and valid travel together. All registers honour en_i.
// =============================================================================
`timescale 1ns/1ps

module skew_buffer #(
  parameter int N = 4,
  parameter int W = 8
)(
  input  logic                clk_i,
  input  logic                rst_i,
  input  logic                en_i,
  input  logic signed [W-1:0] d_i     [N],
  input  logic                valid_i,           // one valid for the whole vector
  output logic signed [W-1:0] d_o     [N],
  output logic                valid_o [N]        // per-lane (skewed) valid
);

  for (genvar i = 0; i < N; i++) begin : g_lane
    if (i == 0) begin : g_pass
      assign d_o[i]     = d_i[i];
      assign valid_o[i] = valid_i;
    end else begin : g_delay
      logic signed [W-1:0] sr [i];   // i-stage shift register
      logic                vr [i];

      always_ff @(posedge clk_i) begin
        if (rst_i) begin
          for (int k = 0; k < i; k++) begin
            sr[k] <= '0;
            vr[k] <= 1'b0;
          end
        end else if (en_i) begin
          sr[0] <= d_i[i];
          vr[0] <= valid_i;
          for (int k = 1; k < i; k++) begin
            sr[k] <= sr[k-1];
            vr[k] <= vr[k-1];
          end
        end
      end

      assign d_o[i]     = sr[i-1];
      assign valid_o[i] = vr[i-1];
    end
  end

endmodule : skew_buffer
