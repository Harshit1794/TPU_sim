// =============================================================================
// File        : tb/common/tpu_ref_pkg.sv
// Project     : GestureTPU
// Description : Testbench-only reference ("golden") model + scoreboard helpers.
//               Written independently of the RTL (wide 128-bit arithmetic, no
//               pipelining) so that RTL bugs cannot hide in shared code.
//               The Python golden model (next milestone) must match these
//               functions bit-for-bit.
// =============================================================================
`timescale 1ns/1ps

package tpu_ref_pkg;

  // ---------------------------------------------------------------------------
  // Scoreboard
  // ---------------------------------------------------------------------------
  int unsigned n_checks = 0;
  int unsigned n_errors = 0;
  localparam int MAX_PRINTED_ERRORS = 20;

  // 4-state compare: X/Z from the DUT counts as a mismatch.
  function automatic void check(string what, logic signed [63:0] got,
                                logic signed [63:0] exp);
    n_checks++;
    if (got !== exp) begin
      n_errors++;
      if (n_errors <= MAX_PRINTED_ERRORS)
        $display("[%0t] MISMATCH %s : got %0d, expected %0d", $time, what, got, exp);
    end
  endfunction

  function automatic void report(string test_name);
    $display("------------------------------------------------------------");
    if (n_errors == 0 && n_checks > 0)
      $display("*** TEST PASSED *** %s : %0d checks", test_name, n_checks);
    else
      $display("*** TEST FAILED *** %s : %0d errors / %0d checks", test_name, n_errors, n_checks);
    $display("------------------------------------------------------------");
  endfunction

  // ---------------------------------------------------------------------------
  // Requantisation reference (see rtl/core/requant_relu.sv for the spec)
  //   q = clamp( round_half_up( (acc + bias) * m0 / 2^shift ), -128, 127 )
  //   q = relu ? max(q, 0) : q
  // ---------------------------------------------------------------------------
  function automatic int requant_ref(int acc, int bias, int unsigned m0,
                                     int unsigned shift, bit relu);
    logic signed [127:0] s, m, p, r;
    s = acc;
    s = s + bias;
    m = {96'd0, m0};
    p = s * m;
    if (shift > 0) r = (p + (128'sd1 <<< (shift - 1))) >>> shift;
    else           r = p;
    if (r > 127)       r = 127;
    else if (r < -128) r = -128;
    if (relu && r < 0) r = 0;
    return int'(r);
  endfunction

  // Random INT8 in [-128, 127]
  function automatic int rand_i8();
    return $signed($urandom_range(0, 255)) - 128;
  endfunction

endpackage : tpu_ref_pkg
