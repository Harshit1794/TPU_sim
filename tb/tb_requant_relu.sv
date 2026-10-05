// =============================================================================
// File        : tb/tb_requant_relu.sv
// Project     : GestureTPU
// Description : Test of the requantisation / ReLU pipeline (one lane).
//
//   1. Directed edge cases : shift = 0, saturation both ways, exact .5
//                            rounding of negative numbers, ReLU on/off,
//                            INT32 extremes, m0 = 0 and m0 = 2^32-1
//   2. 5000 random cases   : streamed back-to-back with random bubbles,
//                            compared with tpu_ref_pkg::requant_ref
//   3. Latency             : valid_o exactly 3 cycles after valid_i
// =============================================================================
`timescale 1ns/1ps

module tb_requant_relu #(
  parameter int N = 4        // unused; uniform --generic_top interface
);
  import tpu_pkg::*;
  import tpu_ref_pkg::*;

  localparam int NUM_RANDOM = 5000;
  localparam int LATENCY    = 3;

  logic clk = 1'b0;
  logic rst = 1'b1;
  logic en  = 1'b1;
  always #5 clk = ~clk;

  int unsigned cyc = 0;
  always @(posedge clk) cyc++;

  logic                     valid_in, valid_out;
  logic signed [ACC_W-1:0]  acc, bias;
  logic [M0_W-1:0]          m0;
  logic [SHIFT_W-1:0]       shift;
  logic                     relu;
  logic signed [DATA_W-1:0] q;

  requant_relu dut (
    .clk_i   (clk),
    .rst_i   (rst),
    .en_i    (en),
    .valid_i (valid_in),
    .acc_i   (acc),
    .bias_i  (bias),
    .m0_i    (m0),
    .shift_i (shift),
    .relu_i  (relu),
    .valid_o (valid_out),
    .q_o     (q)
  );

  int          exp_q   [$];
  int unsigned issue_q [$];
  int unsigned n_out = 0;

  // ---------------- monitor ----------------
  always @(negedge clk) begin
    if (!rst && valid_out) begin
      if (exp_q.size() == 0) begin
        $display("[%0t] ERROR: unexpected valid_o", $time);
        n_errors++;
      end else begin
        // pop into locals first: xsim mis-extends queue-method results passed
        // directly as wider function arguments
        int          e;
        int unsigned t_issue;
        e       = exp_q.pop_front();
        t_issue = issue_q.pop_front();
        check("q", q, e);
        check("latency", cyc - t_issue, LATENCY);
        n_out++;
      end
    end
  end

  task automatic send(int a, int b, int unsigned m, int unsigned s, bit r);
    acc = a; bias = b; m0 = m; shift = s; relu = r;
    valid_in = 1'b1;
    exp_q.push_back(requant_ref(a, b, m, s, r));
    issue_q.push_back(cyc);
    @(negedge clk);
    valid_in = 1'b0;
  endtask

  initial begin
    int unsigned m;
    $display("=== tb_requant_relu ===");
    valid_in = 0; acc = 0; bias = 0; m0 = 0; shift = 0; relu = 0;
    repeat (3) @(posedge clk);
    @(negedge clk) rst = 1'b0;

    // ---------------- 1. directed ----------------
    send(5,      0,   1,             0,  0);   // shift 0, identity -> 5
    send(1000,   0,   1,             0,  0);   // saturate high -> 127
    send(-1000,  0,   1,             0,  0);   // saturate low  -> -128
    send(-1000,  0,   1,             0,  1);   // ReLU -> 0
    send(3,      0,   1,             1,  0);   // 1.5  -> 2  (round half up)
    send(-3,     0,   1,             1,  0);   // -1.5 -> -1 (round half up)
    send(-5,     0,   1,             1,  0);   // -2.5 -> -2
    send(100,    -40, 1 << 30,      31,  0);   // (60) * 0.5 = 30
    send(32'h7FFF_FFFF, 32'h7FFF_FFFF, 32'hFFFF_FFFF, 63, 0);   // no overflow
    send(32'h8000_0000, 32'h8000_0000, 32'hFFFF_FFFF, 63, 0);
    send(32'h8000_0000, 32'h8000_0000, 32'hFFFF_FFFF, 40, 1);
    send(12345,  678, 0,            10,  0);   // m0 = 0 -> 0
    repeat (LATENCY + 2) @(negedge clk);

    // ---------------- 2. random ----------------
    for (int i = 0; i < NUM_RANDOM; i++) begin
      // half the time a realistic m0 (< 2^31), otherwise full 32-bit range
      m = ($urandom_range(0, 1)) ? $urandom_range(0, 32'h7FFF_FFFF) : $urandom();
      send($signed($urandom()) >>> $urandom_range(0, 24),   // spread magnitudes
           $signed($urandom()) >>> $urandom_range(8, 31),
           m,
           $urandom_range(0, 63),
           $urandom_range(0, 1));
      if ($urandom_range(0, 3) == 0) @(negedge clk);        // random bubble
    end
    repeat (LATENCY + 2) @(negedge clk);

    check("outputs received", n_out, 12 + NUM_RANDOM);
    report("tb_requant_relu");
    $finish;
  end

endmodule : tb_requant_relu
