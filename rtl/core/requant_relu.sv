// =============================================================================
// File        : rtl/core/requant_relu.sv
// Project     : GestureTPU
// Description : Re-quantisation + optional ReLU for ONE output lane.
//               Converts an INT32 accumulator back to INT8 for the next layer:
//
//     sum   = acc + bias                                   (33-bit)
//     prod  = sum * m0                                     (66-bit, m0 unsigned)
//     q     = (prod + 2^(shift-1)) >>> shift               (round half up;
//                                                           no rounding if shift=0)
//     q     = clamp(q, -128, 127)
//     q     = relu ? max(q, 0) : q
//
//   This is exactly "q = round(acc_real * scale)" with scale = m0 / 2^shift.
//   The Python golden model must implement the identical integer arithmetic.
//
//   Pipeline : 3 stages (add | multiply | round/shift/clamp), valid travels
//              alongside. Latency = 3 enabled cycles, throughput 1/cycle.
// =============================================================================
`timescale 1ns/1ps

module requant_relu
  import tpu_pkg::*;
(
  input  logic                     clk_i,
  input  logic                     rst_i,
  input  logic                     en_i,

  input  logic                     valid_i,
  input  logic signed [ACC_W-1:0]  acc_i,
  input  logic signed [ACC_W-1:0]  bias_i,
  input  logic [M0_W-1:0]          m0_i,
  input  logic [SHIFT_W-1:0]       shift_i,
  input  logic                     relu_i,

  output logic                     valid_o,
  output logic signed [DATA_W-1:0] q_o
);

  localparam int SUM_W  = ACC_W + 1;          // 33
  localparam int PROD_W = SUM_W + M0_W + 1;   // 66 (m0 zero-extended to signed)

  localparam logic signed [PROD_W-1:0] SAT_MAX = 127;
  localparam logic signed [PROD_W-1:0] SAT_MIN = -128;

  // ---------------- stage 1 : add bias ----------------
  logic                     s1_valid;
  logic signed [SUM_W-1:0]  s1_sum;
  logic [M0_W-1:0]          s1_m0;
  logic [SHIFT_W-1:0]       s1_shift;
  logic                     s1_relu;

  // ---------------- stage 2 : multiply ----------------
  logic                     s2_valid;
  logic signed [PROD_W-1:0] s2_prod;
  logic [SHIFT_W-1:0]       s2_shift;
  logic                     s2_relu;

  // ---------------- stage 3 : round / shift / clamp (comb) ----------------
  logic signed [PROD_W-1:0] s3_rounded;
  logic signed [PROD_W-1:0] s3_shifted;
  logic signed [DATA_W-1:0] s3_q;

  always_comb begin
    if (s2_shift != '0)
      s3_rounded = s2_prod + (PROD_W'(1) <<< (s2_shift - 1));
    else
      s3_rounded = s2_prod;

    s3_shifted = s3_rounded >>> s2_shift;

    if (s3_shifted > SAT_MAX)      s3_q = 8'sd127;
    else if (s3_shifted < SAT_MIN) s3_q = -8'sd128;
    else                           s3_q = s3_shifted[DATA_W-1:0];

    if (s2_relu && s3_q < 0)       s3_q = '0;
  end

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      s1_valid <= 1'b0;
      s2_valid <= 1'b0;
      valid_o  <= 1'b0;
    end else if (en_i) begin
      // stage 1
      s1_valid <= valid_i;
      s1_sum   <= acc_i + bias_i;                 // both sign-extended to 33 bits
      s1_m0    <= m0_i;
      s1_shift <= shift_i;
      s1_relu  <= relu_i;
      // stage 2
      s2_valid <= s1_valid;
      s2_prod  <= s1_sum * $signed({1'b0, s1_m0});
      s2_shift <= s1_shift;
      s2_relu  <= s1_relu;
      // stage 3
      valid_o  <= s2_valid;
      q_o      <= s3_q;
    end
  end

endmodule : requant_relu
