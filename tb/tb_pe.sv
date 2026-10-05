// =============================================================================
// File        : tb/tb_pe.sv
// Project     : GestureTPU
// Description : Unit test for ONE processing element (rtl/core/pe.sv).
//
//   1. Weight shift-load        : w_o follows w_i only when w_load_i = 1
//   2. Directed MAC             : psum_o = psum_i + a_i * w, a/valid pass right
//   3. Extreme values           : -128 * -128, 127 * -128, large psums
//   4. 500 random MACs          : compared against an integer reference
//   5. Clock-enable hold        : en_i = 0 freezes every register
// =============================================================================
`timescale 1ns/1ps

module tb_pe #(
  parameter int N = 4        // unused here; keeps a uniform --generic_top interface
);
  import tpu_pkg::*;
  import tpu_ref_pkg::*;

  // ---------------- clock / reset ----------------
  logic clk = 1'b0;
  logic rst = 1'b1;
  logic en  = 1'b1;
  always #5 clk = ~clk;      // 100 MHz

  // ---------------- DUT signals ----------------
  logic                     w_load;
  logic signed [DATA_W-1:0] w_in, w_out;
  logic signed [DATA_W-1:0] a_in, a_out;
  logic                     a_valid_in, a_valid_out;
  logic signed [ACC_W-1:0]  psum_in, psum_out;
  logic                     active;

  pe dut (
    .clk_i     (clk),
    .rst_i     (rst),
    .en_i      (en),
    .w_load_i  (w_load),
    .w_i       (w_in),
    .w_o       (w_out),
    .a_i       (a_in),
    .a_valid_i (a_valid_in),
    .a_o       (a_out),
    .a_valid_o (a_valid_out),
    .psum_i    (psum_in),
    .psum_o    (psum_out),
    .active_o  (active)
  );

  // Drive on the falling edge, let one rising edge happen, then check.
  task automatic tick();
    @(posedge clk);
    @(negedge clk);
  endtask

  task automatic load_weight(int w);
    w_load = 1'b1;
    w_in   = w;
    tick();
    w_load = 1'b0;
    check("weight load", w_out, w);
  endtask

  task automatic do_mac(int a, int w, int psum, bit valid);
    a_in       = a;
    a_valid_in = valid;
    psum_in    = psum;
    tick();
    check("psum_o",    psum_out,    psum + a * w);
    check("a_o",       a_out,       a);
    check("a_valid_o", a_valid_out, valid);
    check("active_o",  active,      valid);
  endtask

  initial begin
    int w_cur;
    $display("=== tb_pe : single processing element ===");
    w_load = 0; w_in = 0; a_in = 0; a_valid_in = 0; psum_in = 0;

    // reset
    repeat (2) @(posedge clk);
    @(negedge clk) rst = 1'b0;
    check("reset psum", psum_out, 0);

    // 1. weight shift-load and hold
    load_weight(-5);
    w_in = 99; tick();                         // w_load = 0 -> must hold
    check("weight hold", w_out, -5);

    // 2. directed MAC
    do_mac(7, -5, 100, 1);                     // 100 + 7*(-5) = 65
    do_mac(-3, -5, 0, 1);                      // 15
    do_mac(0, -5, -42, 0);                     // pass-through, valid = 0

    // 3. extremes
    load_weight(-128);
    do_mac(-128, -128, 0, 1);                  // +16384
    do_mac(127, -128, 2_000_000_000, 1);       // large psum
    load_weight(127);
    do_mac(-128, 127, -2_000_000_000, 1);

    // 4. random
    w_cur = 127;
    for (int i = 0; i < 500; i++) begin
      if ($urandom_range(0, 9) == 0) begin
        w_cur = rand_i8();
        load_weight(w_cur);
      end
      do_mac(rand_i8(), w_cur, $signed($urandom_range(0, 2_000_000)) - 1_000_000,
             $urandom_range(0, 1));
    end

    // 5. clock-enable hold
    a_in = 11; a_valid_in = 1; psum_in = 1000;
    tick();                                     // registers now hold 1000 + 11*w
    en = 1'b0;
    a_in = -50; psum_in = 0; w_load = 1; w_in = 3;
    repeat (3) tick();
    check("en=0 holds psum",   psum_out, 1000 + 11 * w_cur);
    check("en=0 holds a",      a_out,    11);
    check("en=0 holds weight", w_out,    w_cur);
    en = 1'b1; w_load = 0;

    report("tb_pe");
    $finish;
  end

endmodule : tb_pe
