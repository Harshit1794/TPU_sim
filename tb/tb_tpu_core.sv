// =============================================================================
// File        : tb/tb_tpu_core.sv
// Project     : GestureTPU
// Description : End-to-end test of the full compute core (rtl/tpu_core.sv)
//               running the project's network shape:
//
//                   16 inputs -> 16 hidden (ReLU) -> 8 outputs (5 real classes)
//
//               Weights/biases/requant scales are RANDOM here (the trained
//               network arrives in the next milestone via Python + INIT_FILEs).
//               Everything is loaded through the config bus, exactly as the
//               future UART host interface will do it.
//
//   Checks per inference (bit-exact against an independent reference):
//     - all 8 output-layer INT8 values (read back through res_addr/res_rdata)
//     - predicted class (argmax over the first 5) and its score
//     - perf_tiles == expected tile count
//   Extra checks:
//     - "step mode": every second inference runs with en_i randomly toggling;
//       results AND cycle counts must be identical to free-running mode
//   Outputs:
//     - cycle count + PE utilisation summary
//     - pe_activity.csv : per-cycle PE activity map of the first inference
//       (input for the wavefront visualiser in the next milestone)
// =============================================================================
`timescale 1ns/1ps

module tb_tpu_core #(
  parameter int N = 4
);
  import tpu_pkg::*;
  import tpu_ref_pkg::*;

  // ---------------- network shape ----------------
  localparam int IN_DIM      = 16;
  localparam int HID_DIM     = 16;
  localparam int OUT_DIM     = 8;     // padded output layer
  localparam int NUM_CLASSES = 5;     // IDLE, HOLD, PUSH, PULL, WAVE
  localparam int NUM_LAYERS  = 2;
  localparam int NUM_VEC     = 60;

  localparam int KT1 = IN_DIM  / N, MT1 = HID_DIM / N;
  localparam int KT2 = HID_DIM / N, MT2 = OUT_DIM / N;
  localparam int W_BASE1 = 0;
  localparam int W_BASE2 = KT1 * MT1 * N;
  localparam int B_BASE1 = 0;
  localparam int B_BASE2 = MT1;
  localparam int EXPECTED_TILES = KT1*MT1 + KT2*MT2;

  initial begin
    if (IN_DIM % N || HID_DIM % N || OUT_DIM % N)
      $fatal(1, "layer sizes must be multiples of N");
  end

  // ---------------- clock / reset / enable ----------------
  logic clk = 1'b0;
  logic rst = 1'b1;
  logic en;
  bit   stall_mode = 0;     // 1 -> en toggles randomly (single-step emulation)
  always #5 clk = ~clk;

  always @(negedge clk) en <= stall_mode ? ($urandom_range(0, 99) < 55) : 1'b1;

  int unsigned cyc = 0;
  always @(posedge clk) cyc++;

  // ---------------- DUT ----------------
  logic                     cfg_we;
  cfg_sel_e                 cfg_sel;
  logic [CFG_ADDR_W-1:0]    cfg_addr;
  logic [N*ACC_W-1:0]       cfg_wdata;
  logic                     start;
  logic                     busy, done;
  logic [IDX_W-1:0]         class_idx;
  logic signed [DATA_W-1:0] class_score;
  logic [ACT_ADDR_W-1:0]    res_addr;
  logic [N*DATA_W-1:0]      res_rdata;
  logic [31:0]              perf_cycles, perf_active, perf_tiles;
  logic [N*N-1:0]           pe_active;

  tpu_core #(.N(N)) dut (
    .clk_i         (clk),
    .rst_i         (rst),
    .en_i          (en),
    .cfg_we_i      (cfg_we),
    .cfg_sel_i     (cfg_sel),
    .cfg_addr_i    (cfg_addr),
    .cfg_wdata_i   (cfg_wdata),
    .start_i       (start),
    .num_layers_i  (3'(NUM_LAYERS)),
    .num_classes_i (8'(NUM_CLASSES)),
    .busy_o        (busy),
    .done_o        (done),
    .class_o       (class_idx),
    .class_score_o (class_score),
    .res_addr_i    (res_addr),
    .res_rdata_o   (res_rdata),
    .perf_cycles_o (perf_cycles),
    .perf_active_o (perf_active),
    .perf_tiles_o  (perf_tiles),
    .pe_active_o   (pe_active)
  );

  // ---------------- network parameters ----------------
  int          W1 [IN_DIM][HID_DIM];
  int          W2 [HID_DIM][OUT_DIM];
  int          B1 [HID_DIM];
  int          B2 [OUT_DIM];
  int unsigned M0_1, M0_2, SH_1, SH_2;

  // ---------------- PE activity dump ----------------
  int fd_csv;
  bit csv_on = 0;
  always @(posedge clk) begin
    if (csv_on && en && busy) begin
      $fwrite(fd_csv, "%0d", perf_cycles);
      for (int i = 0; i < N*N; i++) $fwrite(fd_csv, ",%0d", pe_active[i]);
      $fwrite(fd_csv, "\n");
    end
  end

  // ---------------- config-bus helpers ----------------
  task automatic cfg_write(cfg_sel_e sel, int addr, logic [N*ACC_W-1:0] data);
    @(negedge clk);
    cfg_we    = 1'b1;
    cfg_sel   = sel;
    cfg_addr  = addr;
    cfg_wdata = data;
    @(negedge clk);
    cfg_we    = 1'b0;
  endtask

  task automatic write_layer(int idx, int kt, int mt, int wb, int bb,
                             int unsigned m0, int unsigned sh, bit relu);
    layer_desc_t d;
    d.k_tiles = kt;
    d.m_tiles = mt;
    d.w_base  = wb;
    d.b_base  = bb;
    d.m0      = m0;
    d.shift   = sh;
    d.relu    = relu;
    cfg_write(SEL_LAYER, idx, {{(N*ACC_W-LDESC_W){1'b0}}, d});
  endtask

  // Weight layout: addr = w_base + (mt*KT + kt)*N + r ; element j = W[kt*N+r][mt*N+j]
  task automatic write_weights_l1();
    for (int mt = 0; mt < MT1; mt++)
      for (int kt = 0; kt < KT1; kt++)
        for (int r = 0; r < N; r++) begin
          logic [N*ACC_W-1:0] word = '0;
          for (int j = 0; j < N; j++) word[j*DATA_W +: DATA_W] = W1[kt*N + r][mt*N + j];
          cfg_write(SEL_WEIGHT, W_BASE1 + (mt*KT1 + kt)*N + r, word);
        end
  endtask

  task automatic write_weights_l2();
    for (int mt = 0; mt < MT2; mt++)
      for (int kt = 0; kt < KT2; kt++)
        for (int r = 0; r < N; r++) begin
          logic [N*ACC_W-1:0] word = '0;
          for (int j = 0; j < N; j++) word[j*DATA_W +: DATA_W] = W2[kt*N + r][mt*N + j];
          cfg_write(SEL_WEIGHT, W_BASE2 + (mt*KT2 + kt)*N + r, word);
        end
  endtask

  task automatic write_biases();
    for (int mt = 0; mt < MT1; mt++) begin
      logic [N*ACC_W-1:0] word = '0;
      for (int j = 0; j < N; j++) word[j*ACC_W +: ACC_W] = B1[mt*N + j];
      cfg_write(SEL_BIAS, B_BASE1 + mt, word);
    end
    for (int mt = 0; mt < MT2; mt++) begin
      logic [N*ACC_W-1:0] word = '0;
      for (int j = 0; j < N; j++) word[j*ACC_W +: ACC_W] = B2[mt*N + j];
      cfg_write(SEL_BIAS, B_BASE2 + mt, word);
    end
  endtask

  // ---------------- reference model ----------------
  task automatic mlp_ref(input int x [IN_DIM], output int out [OUT_DIM],
                         output int cls, output int score);
    int h [HID_DIM];
    for (int m = 0; m < HID_DIM; m++) begin
      int acc = 0;
      for (int k = 0; k < IN_DIM; k++) acc += x[k] * W1[k][m];
      h[m] = requant_ref(acc, B1[m], M0_1, SH_1, 1);
    end
    for (int m = 0; m < OUT_DIM; m++) begin
      int acc = 0;
      for (int k = 0; k < HID_DIM; k++) acc += h[k] * W2[k][m];
      out[m] = requant_ref(acc, B2[m], M0_2, SH_2, 0);
    end
    cls = 0; score = out[0];
    for (int c = 1; c < NUM_CLASSES; c++)
      if (out[c] > score) begin cls = c; score = out[c]; end
  endtask

  // ---------------- one inference ----------------
  task automatic run_inference(int v, input int x [IN_DIM], output int unsigned cycles);
    int exp_out [OUT_DIM];
    int exp_cls, exp_score;
    int guard;

    // load input vector into act bank 0
    for (int kt = 0; kt < KT1; kt++) begin
      logic [N*ACC_W-1:0] word = '0;
      for (int j = 0; j < N; j++) word[j*DATA_W +: DATA_W] = x[kt*N + j];
      cfg_write(SEL_ACT, kt, word);
    end

    // start (held until the core accepts it - en may be low in stall mode)
    @(negedge clk);
    start = 1'b1;
    do @(negedge clk); while (!busy);
    start = 1'b0;

    guard = 0;
    while (!done && guard < 100_000) begin
      @(negedge clk);
      guard++;
    end
    if (!done) $fatal(1, "TIMEOUT waiting for done (vector %0d)", v);

    // reading results needs en = 1 (synchronous RAM read)
    stall_mode = 0;
    @(negedge clk);

    mlp_ref(x, exp_out, exp_cls, exp_score);
    for (int mt = 0; mt < MT2; mt++) begin
      res_addr = mt;
      @(negedge clk);
      @(negedge clk);
      for (int j = 0; j < N; j++)
        check($sformatf("vec %0d out[%0d]", v, mt*N + j),
              $signed(res_rdata[j*DATA_W +: DATA_W]), exp_out[mt*N + j]);
    end
    check($sformatf("vec %0d class", v), class_idx,   exp_cls);
    check($sformatf("vec %0d score", v), class_score, exp_score);
    check($sformatf("vec %0d tiles", v), perf_tiles,  EXPECTED_TILES);
    cycles = perf_cycles;
  endtask

  // ---------------- main ----------------
  initial begin
    int          x [IN_DIM];
    int unsigned cycles, ref_cycles;
    int unsigned class_hist [NUM_CLASSES];
    real         util;

    $display("=== tb_tpu_core : N = %0d, network %0d -> %0d -> %0d (%0d classes) ===",
             N, IN_DIM, HID_DIM, OUT_DIM, NUM_CLASSES);

    cfg_we = 0; cfg_sel = SEL_WEIGHT; cfg_addr = 0; cfg_wdata = '0;
    start = 0; res_addr = 0;
    foreach (class_hist[i]) class_hist[i] = 0;

    repeat (3) @(posedge clk);
    @(negedge clk) rst = 1'b0;

    // ---- random network (padded output columns are zero, like the real one)
    foreach (W1[k, m]) W1[k][m] = rand_i8();
    foreach (W2[k, m]) W2[k][m] = (m < NUM_CLASSES) ? rand_i8() : 0;
    foreach (B1[m])    B1[m]    = $signed($urandom_range(0, 40000)) - 20000;
    foreach (B2[m])    B2[m]    = (m < NUM_CLASSES) ? $signed($urandom_range(0, 20000)) - 10000 : 0;
    M0_1 = $urandom_range(32'h4000_0000, 32'h7FFF_FFFF);  SH_1 = $urandom_range(38, 41);
    M0_2 = $urandom_range(32'h4000_0000, 32'h7FFF_FFFF);  SH_2 = $urandom_range(37, 40);

    write_layer(0, KT1, MT1, W_BASE1, B_BASE1, M0_1, SH_1, 1'b1);
    write_layer(1, KT2, MT2, W_BASE2, B_BASE2, M0_2, SH_2, 1'b0);
    write_weights_l1();
    write_weights_l2();
    write_biases();

    fd_csv = $fopen("pe_activity.csv", "w");
    $fwrite(fd_csv, "cycle");
    for (int r = 0; r < N; r++)
      for (int c = 0; c < N; c++) $fwrite(fd_csv, ",pe_%0d_%0d", r, c);
    $fwrite(fd_csv, "\n");

    // ---- inferences
    for (int v = 0; v < NUM_VEC; v++) begin
      foreach (x[k]) x[k] = rand_i8();
      csv_on     = (v == 0);
      stall_mode = (v % 2 == 1);          // odd vectors: random clock-enable stalls
      run_inference(v, x, cycles);
      csv_on     = 0;

      if (v == 0) begin
        ref_cycles = cycles;
        util = 100.0 * perf_active / (real'(perf_cycles) * N * N);
        $display("  inference cycles      : %0d (= %0.2f us @ 100 MHz)", cycles, cycles / 100.0);
        $display("  MACs per inference    : %0d (incl. padding)", IN_DIM*HID_DIM + HID_DIM*OUT_DIM);
        $display("  active PE-cycles      : %0d", perf_active);
        $display("  PE utilisation        : %0.1f %%", util);
        $display("  weight tiles          : %0d", perf_tiles);
      end else begin
        check($sformatf("vec %0d cycle count (stall=%0d)", v, v % 2), cycles, ref_cycles);
      end
      class_hist[class_idx]++;
    end
    $fclose(fd_csv);

    $display("  class histogram       : IDLE=%0d HOLD=%0d PUSH=%0d PULL=%0d WAVE=%0d",
             class_hist[0], class_hist[1], class_hist[2], class_hist[3], class_hist[4]);
    $display("  pe_activity.csv written (first inference, %0d rows)", ref_cycles);
    report($sformatf("tb_tpu_core (N=%0d)", N));
    $finish;
  end

  // ---------------- watchdog ----------------
  initial begin
    #50ms;
    $display("*** TEST FAILED *** global timeout");
    $finish;
  end

endmodule : tb_tpu_core
