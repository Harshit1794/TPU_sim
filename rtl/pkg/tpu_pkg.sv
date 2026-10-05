// =============================================================================
// File        : rtl/pkg/tpu_pkg.sv
// Project     : GestureTPU - INT8 weight-stationary systolic-array accelerator
// Description : Global widths, address sizes and shared types for the whole
//               design. Every RTL module and testbench imports this package,
//               so it MUST be compiled first (see sim/rtl_files.f).
// =============================================================================
`timescale 1ns/1ps

package tpu_pkg;

  // ---------------------------------------------------------------------------
  // Datapath widths
  // ---------------------------------------------------------------------------
  localparam int DATA_W   = 8;    // INT8 activations and weights
  localparam int ACC_W    = 32;   // INT32 partial sums / accumulators / bias
  localparam int M0_W     = 32;   // requant multiplier (unsigned fixed-point)
  localparam int SHIFT_W  = 6;    // requant right-shift amount (0..63)
  localparam int IDX_W    = 8;    // class index width (up to 256 classes)

  // ---------------------------------------------------------------------------
  // Memory sizes (address widths -> depth = 2**AW words)
  // ---------------------------------------------------------------------------
  localparam int W_ADDR_W     = 10; // weight memory : 1024 words of N x INT8
  localparam int B_ADDR_W     = 6;  // bias memory   :   64 words of N x INT32
  localparam int ACT_ADDR_W   = 6;  // act buffer    :   64 words of N x INT8 per bank
  localparam int LAYER_ADDR_W = 2;  // layer table   :    4 layer descriptors
  localparam int MAX_LAYERS   = 1 << LAYER_ADDR_W;
  localparam int CFG_ADDR_W   = 16; // config bus address width

  // ---------------------------------------------------------------------------
  // Config / load bus target select
  // ---------------------------------------------------------------------------
  typedef enum logic [1:0] {
    SEL_WEIGHT = 2'd0,   // write one tile row (N x INT8) into weight memory
    SEL_BIAS   = 2'd1,   // write N x INT32 biases into bias memory
    SEL_ACT    = 2'd2,   // write N x INT8 input activations into act bank 0
    SEL_LAYER  = 2'd3    // write one layer descriptor into the layer table
  } cfg_sel_e;

  // ---------------------------------------------------------------------------
  // Layer descriptor (one per network layer). Packed: first field = MSB.
  //   bit  [7:0]   k_tiles : number of N-wide input tiles  (K / N)
  //   bit [15:8]   m_tiles : number of N-wide output tiles (M_padded / N)
  //   bit [31:16]  w_base  : first weight-memory word of this layer
  //   bit [39:32]  b_base  : first bias-memory word of this layer
  //   bit [71:40]  m0      : requant multiplier
  //   bit [77:72]  shift   : requant right shift
  //   bit [78]     relu    : 1 = apply ReLU after requant
  // ---------------------------------------------------------------------------
  typedef struct packed {
    logic               relu;
    logic [SHIFT_W-1:0] shift;
    logic [M0_W-1:0]    m0;
    logic [7:0]         b_base;
    logic [15:0]        w_base;
    logic [7:0]         m_tiles;
    logic [7:0]         k_tiles;
  } layer_desc_t;

  localparam int LDESC_W = $bits(layer_desc_t);  // 79

endpackage : tpu_pkg
