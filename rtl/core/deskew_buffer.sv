// =============================================================================
// File        : rtl/core/deskew_buffer.sv
// Project     : GestureTPU
// Description : Output de-skew (inverse triangle). Column n of the array
//               finishes n cycles after column 0, so lane n is delayed by
//               (N-1-n) cycles to re-align all N results into one vector.
//
//                 lane 0   : --[R]--[R]--[R]--> (N-1 cycles)
//                 ...
//                 lane N-1 : -----------------> (0 cycles)
//
//   valid_o is the re-aligned valid (taken from lane 0; all lanes agree).
// =============================================================================
`timescale 1ns/1ps

module deskew_buffer #(
  parameter int N = 4,
  parameter int W = 32
)(
  input  logic                clk_i,
  input  logic                rst_i,
  input  logic                en_i,
  input  logic signed [W-1:0] d_i     [N],
  input  logic                valid_i [N],
  output logic signed [W-1:0] d_o     [N],
  output logic                valid_o
);

  logic lane_valid [N];

  for (genvar i = 0; i < N; i++) begin : g_lane
    localparam int D = N - 1 - i;   // delay of this lane

    if (D == 0) begin : g_pass
      assign d_o[i]        = d_i[i];
      assign lane_valid[i] = valid_i[i];
    end else begin : g_delay
      logic signed [W-1:0] sr [D];
      logic                vr [D];

      always_ff @(posedge clk_i) begin
        if (rst_i) begin
          for (int k = 0; k < D; k++) begin
            sr[k] <= '0;
            vr[k] <= 1'b0;
          end
        end else if (en_i) begin
          sr[0] <= d_i[i];
          vr[0] <= valid_i[i];
          for (int k = 1; k < D; k++) begin
            sr[k] <= sr[k-1];
            vr[k] <= vr[k-1];
          end
        end
      end

      assign d_o[i]        = sr[D-1];
      assign lane_valid[i] = vr[D-1];
    end
  end

  assign valid_o = lane_valid[0];

endmodule : deskew_buffer
