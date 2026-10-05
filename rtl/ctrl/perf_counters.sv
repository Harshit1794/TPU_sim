// =============================================================================
// File        : rtl/ctrl/perf_counters.sv
// Project     : GestureTPU
// Description : Performance counters for the report / demo display.
//
//   cycles_o : enabled clock cycles spent busy in the last inference
//   active_o : sum over those cycles of the number of PEs doing a valid MAC
//              (utilisation = active_o / (cycles_o * N*N))
//   tiles_o  : number of N x N weight tiles processed
//
//   All counters clear on clear_i (start of an inference) and only count
//   enabled cycles, so single-step mode reports the same numbers as free-run.
// =============================================================================
`timescale 1ns/1ps

module perf_counters #(
  parameter int N = 4
)(
  input  logic             clk_i,
  input  logic             rst_i,
  input  logic             en_i,
  input  logic             clear_i,
  input  logic             busy_i,
  input  logic             tile_done_i,
  input  logic [N*N-1:0]   pe_active_i,
  output logic [31:0]      cycles_o,
  output logic [31:0]      active_o,
  output logic [31:0]      tiles_o
);

  function automatic logic [31:0] popcount(input logic [N*N-1:0] v);
    logic [31:0] c = '0;
    for (int i = 0; i < N*N; i++) c += v[i];
    return c;
  endfunction

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      cycles_o <= '0;
      active_o <= '0;
      tiles_o  <= '0;
    end else if (en_i) begin
      if (clear_i) begin
        cycles_o <= '0;
        active_o <= '0;
        tiles_o  <= '0;
      end else begin
        if (busy_i) begin
          cycles_o <= cycles_o + 1;
          active_o <= active_o + popcount(pe_active_i);
        end
        if (tile_done_i) tiles_o <= tiles_o + 1;
      end
    end
  end

endmodule : perf_counters
