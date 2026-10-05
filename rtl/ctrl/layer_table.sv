// =============================================================================
// File        : rtl/ctrl/layer_table.sv
// Project     : GestureTPU
// Description : Small register file holding one layer_desc_t per network
//               layer (see tpu_pkg). Combinational read, synchronous write.
//
//   INIT_FILE : optional $readmemh file (one 79-bit descriptor per line, hex)
//               so a trained network can be baked into the bitstream.
//   No reset  : contents survive rst_i (otherwise INIT_FILE data would be lost).
// =============================================================================
`timescale 1ns/1ps

module layer_table
  import tpu_pkg::*;
#(
  parameter INIT_FILE = ""
)(
  input  logic                    clk_i,
  input  logic                    we_i,
  input  logic [LAYER_ADDR_W-1:0] waddr_i,
  input  logic [LDESC_W-1:0]      wdata_i,
  input  logic [LAYER_ADDR_W-1:0] raddr_i,
  output layer_desc_t             rdata_o
);

  logic [LDESC_W-1:0] tbl [MAX_LAYERS];

  initial begin
    for (int i = 0; i < MAX_LAYERS; i++) tbl[i] = '0;
    if (INIT_FILE != "") $readmemh(INIT_FILE, tbl);
  end

  // plain 'always' (not always_ff): tbl is also written by the initial block
  always @(posedge clk_i) begin
    if (we_i) tbl[waddr_i] <= wdata_i;
  end

  assign rdata_o = layer_desc_t'(tbl[raddr_i]);

endmodule : layer_table
