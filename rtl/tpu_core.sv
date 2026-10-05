// =============================================================================
// File        : rtl/tpu_core.sv
// Project     : GestureTPU
// Description : Top level of the compute core (board-independent).
//
//   +-------------------------------- tpu_core --------------------------------+
//   |  cfg bus --> layer_table   weight_mem   bias_mem   act_buffer (2 banks)  |
//   |                 |              |            |          |   ^             |
//   |                 v              v            |          v   | write-back  |
//   |           tpu_controller --> matmul_unit (skew + NxN PEs + deskew)       |
//   |              (FSM)               |          |                   |        |
//   |                                  v          v                   |        |
//   |                             accumulator --> requant_relu x N ---+--> argmax --> class_o
//   |                                                                          |
//   |  perf_counters (cycles, active PE-cycles, tiles)      pe_active_o (debug)|
//   +--------------------------------------------------------------------------+
//
//   Usage (host / testbench / later the UART interface):
//     1. Write layer descriptors (SEL_LAYER), weights (SEL_WEIGHT), biases
//        (SEL_BIAS) - or bake them in with the *_INIT_FILE parameters.
//     2. Write the input vector into act bank 0 (SEL_ACT), word w holds
//        inputs [w*N .. w*N+N-1].
//     3. Pulse start_i (hold until busy_o rises if en_i may be low).
//     4. Wait for done_o. class_o / class_score_o hold the prediction.
//     5. Optional: read the final layer's INT8 outputs through res_addr_i /
//        res_rdata_o (1-cycle latency, only while idle).
//
//   cfg_wdata_i packing per target:
//     SEL_WEIGHT : element j at [j*8  +: 8 ]   (one tile row)
//     SEL_BIAS   : element j at [j*32 +: 32]
//     SEL_ACT    : element j at [j*8  +: 8 ]
//     SEL_LAYER  : layer_desc_t in [LDESC_W-1:0]
// =============================================================================
`timescale 1ns/1ps

module tpu_core
  import tpu_pkg::*;
#(
  parameter int N            = 4,
  parameter     W_INIT_FILE  = "",
  parameter     B_INIT_FILE  = "",
  parameter     LT_INIT_FILE = ""
)(
  input  logic                     clk_i,
  input  logic                     rst_i,
  input  logic                     en_i,

  // configuration / data-load bus
  input  logic                     cfg_we_i,
  input  cfg_sel_e                 cfg_sel_i,
  input  logic [CFG_ADDR_W-1:0]    cfg_addr_i,
  input  logic [N*ACC_W-1:0]       cfg_wdata_i,

  // run control
  input  logic                     start_i,
  input  logic [LAYER_ADDR_W:0]    num_layers_i,
  input  logic [IDX_W-1:0]         num_classes_i,
  output logic                     busy_o,
  output logic                     done_o,
  output logic [IDX_W-1:0]         class_o,
  output logic signed [DATA_W-1:0] class_score_o,

  // final-layer result read port (valid while idle)
  input  logic [ACT_ADDR_W-1:0]    res_addr_i,
  output logic [N*DATA_W-1:0]      res_rdata_o,

  // performance counters
  output logic [31:0]              perf_cycles_o,
  output logic [31:0]              perf_active_o,
  output logic [31:0]              perf_tiles_o,

  // debug: which PEs did a MAC on the last enabled edge (row-major)
  output logic [N*N-1:0]           pe_active_o
);

  // synthesis/elaboration-time sanity check
  if (N * ACC_W < LDESC_W) begin : g_chk
    $error("tpu_core: N*ACC_W must be >= LDESC_W so a layer descriptor fits on the cfg bus");
  end

  // ---------------------------------------------------------------------------
  // Internal signals
  // ---------------------------------------------------------------------------
  layer_desc_t              lt_desc;
  logic [LAYER_ADDR_W-1:0]  lt_addr;

  logic [W_ADDR_W-1:0]      w_raddr;
  logic [N*DATA_W-1:0]      w_rdata;
  logic [B_ADDR_W-1:0]      b_raddr;
  logic [N*ACC_W-1:0]       b_rdata;

  logic                     ctl_act_rbank;
  logic [ACT_ADDR_W-1:0]    ctl_act_raddr;
  logic                     act_rbank;
  logic [ACT_ADDR_W-1:0]    act_raddr;
  logic [N*DATA_W-1:0]      act_rdata;
  logic                     act_we, act_wbank;
  logic [ACT_ADDR_W-1:0]    act_waddr;
  logic [N*DATA_W-1:0]      act_wdata;

  logic                     mxu_w_load, mxu_x_valid, mxu_y_valid;
  logic signed [DATA_W-1:0] w_row  [N];
  logic signed [DATA_W-1:0] x_vec  [N];
  logic signed [ACC_W-1:0]  y_vec  [N];

  logic                     acc_clear, acc_en;
  logic signed [ACC_W-1:0]  acc_vec  [N];
  logic signed [ACC_W-1:0]  bias_vec [N];

  logic                     rq_valid_in;
  logic [M0_W-1:0]          rq_m0;
  logic [SHIFT_W-1:0]       rq_shift;
  logic                     rq_relu;
  logic [N-1:0]             rq_valid_lane;
  logic signed [DATA_W-1:0] rq_q [N];

  logic                     am_clear, am_valid;
  logic [IDX_W-1:0]         am_base;
  logic                     tile_done;

  // ---------------------------------------------------------------------------
  // Config bus decode
  // ---------------------------------------------------------------------------
  logic we_layer, we_weight, we_bias, we_act;
  assign we_layer  = cfg_we_i && (cfg_sel_i == SEL_LAYER);
  assign we_weight = cfg_we_i && (cfg_sel_i == SEL_WEIGHT);
  assign we_bias   = cfg_we_i && (cfg_sel_i == SEL_BIAS);
  assign we_act    = cfg_we_i && (cfg_sel_i == SEL_ACT);

  // ---------------------------------------------------------------------------
  // Storage
  // ---------------------------------------------------------------------------
  layer_table #(.INIT_FILE(LT_INIT_FILE)) u_layer_table (
    .clk_i   (clk_i),
    .we_i    (we_layer),
    .waddr_i (cfg_addr_i[LAYER_ADDR_W-1:0]),
    .wdata_i (cfg_wdata_i[LDESC_W-1:0]),
    .raddr_i (lt_addr),
    .rdata_o (lt_desc)
  );

  sync_ram #(.WIDTH(N*DATA_W), .DEPTH(1 << W_ADDR_W), .INIT_FILE(W_INIT_FILE)) u_weight_mem (
    .clk_i   (clk_i),
    .en_i    (en_i),
    .we_i    (we_weight),
    .waddr_i (cfg_addr_i[W_ADDR_W-1:0]),
    .wdata_i (cfg_wdata_i[N*DATA_W-1:0]),
    .raddr_i (w_raddr),
    .rdata_o (w_rdata)
  );

  sync_ram #(.WIDTH(N*ACC_W), .DEPTH(1 << B_ADDR_W), .INIT_FILE(B_INIT_FILE)) u_bias_mem (
    .clk_i   (clk_i),
    .en_i    (en_i),
    .we_i    (we_bias),
    .waddr_i (cfg_addr_i[B_ADDR_W-1:0]),
    .wdata_i (cfg_wdata_i),
    .raddr_i (b_raddr),
    .rdata_o (b_rdata)
  );

  // while busy the controller owns the read port, otherwise the host reads the
  // final layer's output bank (layer L writes bank (L+1)%2 -> bank num_layers%2)
  assign act_rbank = busy_o ? ctl_act_rbank : num_layers_i[0];
  assign act_raddr = busy_o ? ctl_act_raddr : res_addr_i;

  act_buffer #(.N(N)) u_act_buffer (
    .clk_i        (clk_i),
    .en_i         (en_i),
    .host_we_i    (we_act),
    .host_waddr_i (cfg_addr_i[ACT_ADDR_W-1:0]),
    .host_wdata_i (cfg_wdata_i[N*DATA_W-1:0]),
    .core_we_i    (act_we),
    .core_wbank_i (act_wbank),
    .core_waddr_i (act_waddr),
    .core_wdata_i (act_wdata),
    .rbank_i      (act_rbank),
    .raddr_i      (act_raddr),
    .rdata_o      (act_rdata)
  );

  assign res_rdata_o = act_rdata;

  // ---------------------------------------------------------------------------
  // Pack / unpack N-wide memory words
  // ---------------------------------------------------------------------------
  for (genvar j = 0; j < N; j++) begin : g_lane
    assign w_row[j]    = w_rdata[j*DATA_W +: DATA_W];
    assign x_vec[j]    = act_rdata[j*DATA_W +: DATA_W];
    assign bias_vec[j] = b_rdata[j*ACC_W +: ACC_W];
    assign act_wdata[j*DATA_W +: DATA_W] = rq_q[j];

    requant_relu u_requant (
      .clk_i   (clk_i),
      .rst_i   (rst_i),
      .en_i    (en_i),
      .valid_i (rq_valid_in),
      .acc_i   (acc_vec[j]),
      .bias_i  (bias_vec[j]),
      .m0_i    (rq_m0),
      .shift_i (rq_shift),
      .relu_i  (rq_relu),
      .valid_o (rq_valid_lane[j]),
      .q_o     (rq_q[j])
    );
  end

  // ---------------------------------------------------------------------------
  // Datapath
  // ---------------------------------------------------------------------------
  matmul_unit #(.N(N)) u_mxu (
    .clk_i       (clk_i),
    .rst_i       (rst_i),
    .en_i        (en_i),
    .w_load_i    (mxu_w_load),
    .w_row_i     (w_row),
    .x_i         (x_vec),
    .x_valid_i   (mxu_x_valid),
    .y_o         (y_vec),
    .y_valid_o   (mxu_y_valid),
    .pe_active_o (pe_active_o)
  );

  accumulator #(.N(N)) u_acc (
    .clk_i    (clk_i),
    .rst_i    (rst_i),
    .en_i     (en_i),
    .clear_i  (acc_clear),
    .acc_en_i (acc_en),
    .y_i      (y_vec),
    .acc_o    (acc_vec)
  );

  argmax_stream #(.N(N)) u_argmax (
    .clk_i         (clk_i),
    .rst_i         (rst_i),
    .en_i          (en_i),
    .clear_i       (am_clear),
    .valid_i       (am_valid),
    .base_idx_i    (am_base),
    .num_classes_i (num_classes_i),
    .d_i           (rq_q),
    .idx_o         (class_o),
    .max_o         (class_score_o)
  );

  // ---------------------------------------------------------------------------
  // Control
  // ---------------------------------------------------------------------------
  tpu_controller #(.N(N)) u_ctrl (
    .clk_i         (clk_i),
    .rst_i         (rst_i),
    .en_i          (en_i),
    .start_i       (start_i),
    .num_layers_i  (num_layers_i),
    .busy_o        (busy_o),
    .done_o        (done_o),
    .lt_addr_o     (lt_addr),
    .lt_desc_i     (lt_desc),
    .w_raddr_o     (w_raddr),
    .b_raddr_o     (b_raddr),
    .act_rbank_o   (ctl_act_rbank),
    .act_raddr_o   (ctl_act_raddr),
    .act_we_o      (act_we),
    .act_wbank_o   (act_wbank),
    .act_waddr_o   (act_waddr),
    .mxu_w_load_o  (mxu_w_load),
    .mxu_x_valid_o (mxu_x_valid),
    .mxu_y_valid_i (mxu_y_valid),
    .acc_clear_o   (acc_clear),
    .acc_en_o      (acc_en),
    .rq_valid_o    (rq_valid_in),
    .rq_m0_o       (rq_m0),
    .rq_shift_o    (rq_shift),
    .rq_relu_o     (rq_relu),
    .rq_valid_i    (rq_valid_lane[0]),
    .am_clear_o    (am_clear),
    .am_valid_o    (am_valid),
    .am_base_o     (am_base),
    .tile_done_o   (tile_done)
  );

  perf_counters #(.N(N)) u_perf (
    .clk_i       (clk_i),
    .rst_i       (rst_i),
    .en_i        (en_i),
    .clear_i     (am_clear),       // = start accepted
    .busy_i      (busy_o),
    .tile_done_i (tile_done),
    .pe_active_i (pe_active_o),
    .cycles_o    (perf_cycles_o),
    .active_o    (perf_active_o),
    .tiles_o     (perf_tiles_o)
  );

endmodule : tpu_core
