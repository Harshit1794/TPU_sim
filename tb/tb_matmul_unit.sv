// =============================================================================
// File        : tb/tb_matmul_unit.sv
// Project     : GestureTPU
// Description : Test of the matrix-multiply unit (skew + NxN array + deskew).
//               Run with N = 4 and N = 8 (sim/run_sim.ps1 -N 8).
//
//   For several random weight tiles:
//     a) one vector            -> checks result AND latency == 2N-1 cycles
//     b) back-to-back vectors  -> full pipeline throughput (1 vector / cycle)
//     c) vectors with gaps     -> random bubbles in the stream
//   Every output vector is compared with y[n] = sum_k x[k] * W[k][n].
// =============================================================================
`timescale 1ns/1ps

module tb_matmul_unit #(
  parameter int N = 4
);
  import tpu_pkg::*;
  import tpu_ref_pkg::*;

  localparam int NUM_TILES   = 6;
  localparam int VEC_PER_RUN = 32;

  // ---------------- clock / reset ----------------
  logic clk = 1'b0;
  logic rst = 1'b1;
  logic en  = 1'b1;
  always #5 clk = ~clk;

  int unsigned cyc = 0;
  always @(posedge clk) cyc++;

  // ---------------- DUT ----------------
  logic                     w_load;
  logic signed [DATA_W-1:0] w_row [N];
  logic signed [DATA_W-1:0] x     [N];
  logic                     x_valid;
  logic signed [ACC_W-1:0]  y     [N];
  logic                     y_valid;
  logic [N*N-1:0]           pe_active;

  matmul_unit #(.N(N)) dut (
    .clk_i       (clk),
    .rst_i       (rst),
    .en_i        (en),
    .w_load_i    (w_load),
    .w_row_i     (w_row),
    .x_i         (x),
    .x_valid_i   (x_valid),
    .y_o         (y),
    .y_valid_o   (y_valid),
    .pe_active_o (pe_active)
  );

  // ---------------- reference state ----------------
  int W [N][N];        // current weight tile, W[k][n]
  int exp_q [$];       // expected outputs, N entries per vector
  int unsigned issue_cyc_q [$];
  int unsigned n_out = 0;
  bit          check_latency = 0;

  // ---------------- output monitor ----------------
  always @(negedge clk) begin
    if (!rst && y_valid) begin
      int unsigned t_issue;
      if (exp_q.size() < N) begin
        $display("[%0t] ERROR: unexpected y_valid", $time);
        n_errors++;
      end else begin
        // pop into a local first: xsim mis-extends queue-method results passed
        // directly as wider function arguments
        for (int n = 0; n < N; n++) begin
          int e;
          e = exp_q.pop_front();
          check($sformatf("y[%0d]", n), y[n], e);
        end
        t_issue = issue_cyc_q.pop_front();
        if (check_latency) check("latency (cycles)", cyc - t_issue, 2*N - 1);
        n_out++;
      end
    end
  end

  // ---------------- tasks ----------------
  task automatic load_tile();
    for (int k = 0; k < N; k++)
      for (int n = 0; n < N; n++)
        W[k][n] = rand_i8();
    // rows shift down: present W[N-1] first, W[0] last
    for (int i = 0; i < N; i++) begin
      w_load = 1'b1;
      for (int n = 0; n < N; n++) w_row[n] = W[N-1-i][n];
      @(negedge clk);
    end
    w_load = 1'b0;
  endtask

  task automatic send_vector();
    int xv [N];
    for (int k = 0; k < N; k++) begin
      xv[k] = rand_i8();
      x[k]  = xv[k];
    end
    for (int n = 0; n < N; n++) begin
      int acc = 0;
      for (int k = 0; k < N; k++) acc += xv[k] * W[k][n];
      exp_q.push_back(acc);
    end
    issue_cyc_q.push_back(cyc);
    x_valid = 1'b1;
    @(negedge clk);
    x_valid = 1'b0;
  endtask

  task automatic drain();
    int guard = 0;
    while (exp_q.size() != 0 && guard < 10*N + 100) begin
      @(negedge clk);
      guard++;
    end
    if (exp_q.size() != 0) begin
      $display("[%0t] ERROR: %0d results never arrived", $time, exp_q.size() / N);
      n_errors++;
      exp_q.delete();
      issue_cyc_q.delete();
    end
  endtask

  // ---------------- stimulus ----------------
  initial begin
    $display("=== tb_matmul_unit : N = %0d, expected latency = %0d ===", N, 2*N-1);
    w_load = 0; x_valid = 0;
    for (int i = 0; i < N; i++) begin w_row[i] = 0; x[i] = 0; end

    repeat (3) @(posedge clk);
    @(negedge clk) rst = 1'b0;

    for (int t = 0; t < NUM_TILES; t++) begin
      load_tile();

      // a) single vector + latency check
      check_latency = 1;
      send_vector();
      drain();

      // b) back-to-back stream (one vector per cycle)
      for (int v = 0; v < VEC_PER_RUN; v++) send_vector();
      drain();

      // c) random gaps
      for (int v = 0; v < VEC_PER_RUN; v++) begin
        send_vector();
        repeat ($urandom_range(0, 3)) @(negedge clk);
      end
      drain();
    end

    check("total output vectors", n_out, NUM_TILES * (1 + 2*VEC_PER_RUN));
    report($sformatf("tb_matmul_unit (N=%0d)", N));
    $finish;
  end

endmodule : tb_matmul_unit
