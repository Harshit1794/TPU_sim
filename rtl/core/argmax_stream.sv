// =============================================================================
// File        : rtl/core/argmax_stream.sv
// Project     : GestureTPU
// Description : Running arg-max over the final layer's outputs, which arrive
//               as N-wide words (one word per output tile). Element j of a word
//               has class index base_idx_i + j. Indices >= num_classes_i are
//               padding and are ignored. On a tie the LOWEST index wins.
//
//   clear_i : forget previous maximum (start of an inference)
//   valid_i : consume one N-wide word
//   idx_o   : predicted class,   max_o : its INT8 score (logit)
// =============================================================================
`timescale 1ns/1ps

module argmax_stream
  import tpu_pkg::*;
#(
  parameter int N = 4
)(
  input  logic                     clk_i,
  input  logic                     rst_i,
  input  logic                     en_i,
  input  logic                     clear_i,
  input  logic                     valid_i,
  input  logic [IDX_W-1:0]         base_idx_i,
  input  logic [IDX_W-1:0]         num_classes_i,
  input  logic signed [DATA_W-1:0] d_i [N],
  output logic [IDX_W-1:0]         idx_o,
  output logic signed [DATA_W-1:0] max_o
);

  logic                     seen_q, seen_c;
  logic [IDX_W-1:0]         idx_c;
  logic signed [DATA_W-1:0] max_c;

  always_comb begin
    seen_c = seen_q;
    idx_c  = idx_o;
    max_c  = max_o;
    for (int j = 0; j < N; j++) begin
      if ((int'(base_idx_i) + j) < int'(num_classes_i)) begin
        if (!seen_c || (d_i[j] > max_c)) begin
          seen_c = 1'b1;
          idx_c  = base_idx_i + IDX_W'(j);
          max_c  = d_i[j];
        end
      end
    end
  end

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      seen_q <= 1'b0;
      idx_o  <= '0;
      max_o  <= -8'sd128;
    end else if (en_i) begin
      if (clear_i) begin
        seen_q <= 1'b0;
        idx_o  <= '0;
        max_o  <= -8'sd128;
      end else if (valid_i) begin
        seen_q <= seen_c;
        idx_o  <= idx_c;
        max_o  <= max_c;
      end
    end
  end

endmodule : argmax_stream
