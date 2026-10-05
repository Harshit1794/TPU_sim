// =============================================================================
// File        : rtl/mem/act_buffer.sv
// Project     : GestureTPU
// Description : Ping-pong activation buffer: two banks of N x INT8 words.
//               Layer L reads bank (L % 2) and writes bank ((L+1) % 2), so a
//               layer never overwrites the activations it is still reading.
//
//     bank 0 : network input (written by host)  -> also output of layers 1,3
//     bank 1 : output of layers 0,2
//
//   Word format : element j (j = 0..N-1) lives in bits [j*8 +: 8].
//   Host write  : always targets bank 0 and has priority over core writes
//                 (they never collide - host only writes while the core idles).
//   Read        : synchronous, 1-cycle latency, bank chosen by rbank_i.
// =============================================================================
`timescale 1ns/1ps

module act_buffer
  import tpu_pkg::*;
#(
  parameter int N = 4
)(
  input  logic                  clk_i,
  input  logic                  en_i,

  // host (config bus) write port -> bank 0
  input  logic                  host_we_i,
  input  logic [ACT_ADDR_W-1:0] host_waddr_i,
  input  logic [N*DATA_W-1:0]   host_wdata_i,

  // core (layer result) write port
  input  logic                  core_we_i,
  input  logic                  core_wbank_i,
  input  logic [ACT_ADDR_W-1:0] core_waddr_i,
  input  logic [N*DATA_W-1:0]   core_wdata_i,

  // read port
  input  logic                  rbank_i,
  input  logic [ACT_ADDR_W-1:0] raddr_i,
  output logic [N*DATA_W-1:0]   rdata_o
);

  localparam int DEPTH = 1 << ACT_ADDR_W;

  logic                  we0, we1;
  logic [ACT_ADDR_W-1:0] waddr0;
  logic [N*DATA_W-1:0]   wdata0;
  logic [N*DATA_W-1:0]   rdata0, rdata1;
  logic                  rbank_q;

  assign we0    = host_we_i | (core_we_i & ~core_wbank_i);
  assign waddr0 = host_we_i ? host_waddr_i : core_waddr_i;
  assign wdata0 = host_we_i ? host_wdata_i : core_wdata_i;
  assign we1    = core_we_i & core_wbank_i;

  sync_ram #(.WIDTH(N*DATA_W), .DEPTH(DEPTH)) u_bank0 (
    .clk_i   (clk_i),
    .en_i    (en_i),
    .we_i    (we0),
    .waddr_i (waddr0),
    .wdata_i (wdata0),
    .raddr_i (raddr_i),
    .rdata_o (rdata0)
  );

  sync_ram #(.WIDTH(N*DATA_W), .DEPTH(DEPTH)) u_bank1 (
    .clk_i   (clk_i),
    .en_i    (en_i),
    .we_i    (we1),
    .waddr_i (core_waddr_i),
    .wdata_i (core_wdata_i),
    .raddr_i (raddr_i),
    .rdata_o (rdata1)
  );

  // bank select must follow the 1-cycle read latency
  always_ff @(posedge clk_i) begin
    if (en_i) rbank_q <= rbank_i;
  end

  assign rdata_o = rbank_q ? rdata1 : rdata0;

endmodule : act_buffer
