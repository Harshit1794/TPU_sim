// =============================================================================
// File        : rtl/ctrl/tpu_controller.sv
// Project     : GestureTPU
// Description : Control FSM that runs a whole multi-layer network on the MXU.
//               It only generates control signals/addresses - all data flows
//               directly between memories, MXU, accumulator and requant units
//               (wired up in tpu_core.sv). Classic control/datapath split.
//
//   Loop nest per inference:
//     for layer in 0 .. num_layers-1:            (S_LAYER)
//       for mt in 0 .. m_tiles-1:                (S_TILE: clear accumulators)
//         for kt in 0 .. k_tiles-1:
//           load weight tile (mt,kt)             (S_WLOAD,   N+1 cycles)
//           stream x[kt*N .. kt*N+N-1]           (S_XSTREAM, 1 cycle)
//           wait for MXU result, accumulate      (S_WAITY,   2N-1 cycles)
//         requant N accumulators (+bias, ReLU)   (S_REQ, S_RQWAIT: 1 + 3 cycles)
//         write N INT8 results to act buffer word mt of the other bank
//         (last layer: also feed them to argmax)
//     done                                        (S_DONE)
//
//   Weight memory layout (contract with the Python exporter):
//     word address = w_base + (mt*k_tiles + kt)*N + r ,  r = tile row 0..N-1
//     word element j = W[kt*N + r][mt*N + j]
//   Tiles are visited in exactly this order, so a running pointer (wptr_q)
//   advances by N per tile.
//
//   All state updates honour en_i (single-step mode).
// =============================================================================
`timescale 1ns/1ps

module tpu_controller
  import tpu_pkg::*;
#(
  parameter int N = 4
)(
  input  logic                    clk_i,
  input  logic                    rst_i,
  input  logic                    en_i,

  // run control
  input  logic                    start_i,
  input  logic [LAYER_ADDR_W:0]   num_layers_i,   // 1 .. MAX_LAYERS
  output logic                    busy_o,
  output logic                    done_o,         // high from end of run until next start

  // layer table (combinational read)
  output logic [LAYER_ADDR_W-1:0] lt_addr_o,
  input  layer_desc_t             lt_desc_i,

  // memory read addresses (data returns 1 enabled cycle later)
  output logic [W_ADDR_W-1:0]     w_raddr_o,
  output logic [B_ADDR_W-1:0]     b_raddr_o,
  output logic                    act_rbank_o,
  output logic [ACT_ADDR_W-1:0]   act_raddr_o,

  // activation write-back
  output logic                    act_we_o,
  output logic                    act_wbank_o,
  output logic [ACT_ADDR_W-1:0]   act_waddr_o,

  // matrix-multiply unit
  output logic                    mxu_w_load_o,
  output logic                    mxu_x_valid_o,
  input  logic                    mxu_y_valid_i,

  // accumulator
  output logic                    acc_clear_o,
  output logic                    acc_en_o,

  // requantiser
  output logic                    rq_valid_o,
  output logic [M0_W-1:0]         rq_m0_o,
  output logic [SHIFT_W-1:0]      rq_shift_o,
  output logic                    rq_relu_o,
  input  logic                    rq_valid_i,

  // argmax
  output logic                    am_clear_o,
  output logic                    am_valid_o,
  output logic [IDX_W-1:0]        am_base_o,

  // perf
  output logic                    tile_done_o
);

  typedef enum logic [3:0] {
    S_IDLE,
    S_LAYER,
    S_TILE,
    S_WLOAD,
    S_XSTREAM,
    S_WAITY,
    S_REQ,
    S_RQWAIT,
    S_DONE
  } state_e;

  localparam int CNT_W = $clog2(N + 1);

  state_e                  state_q;
  layer_desc_t             desc_q;
  logic [LAYER_ADDR_W-1:0] layer_q;
  logic [7:0]              mt_q, kt_q;
  logic [CNT_W-1:0]        cnt_q;     // weight-load row counter 0..N
  logic [W_ADDR_W-1:0]     wptr_q;    // first word of the current tile
  logic                    done_q;
  logic                    last_layer;
  logic                    last_kt, last_mt;

  assign last_layer = ({1'b0, layer_q} == num_layers_i - 1'b1);
  assign last_kt    = (kt_q == desc_q.k_tiles - 8'd1);
  assign last_mt    = (mt_q == desc_q.m_tiles - 8'd1);

  // ---------------------------------------------------------------------------
  // Addresses
  // ---------------------------------------------------------------------------
  assign lt_addr_o   = layer_q;
  // rows are issued bottom-first: N-1, N-2, ..., 0
  assign w_raddr_o   = wptr_q + W_ADDR_W'(N - 1) - W_ADDR_W'(cnt_q);
  assign b_raddr_o   = desc_q.b_base[B_ADDR_W-1:0] + B_ADDR_W'(mt_q);
  assign act_rbank_o = layer_q[0];
  assign act_raddr_o = ACT_ADDR_W'(kt_q);
  assign act_wbank_o = ~layer_q[0];
  assign act_waddr_o = ACT_ADDR_W'(mt_q);

  // ---------------------------------------------------------------------------
  // Control strobes
  // ---------------------------------------------------------------------------
  // read issued at cnt = 0..N-1, data loaded one cycle later at cnt = 1..N
  assign mxu_w_load_o  = (state_q == S_WLOAD) && (cnt_q != '0);
  assign mxu_x_valid_o = (state_q == S_XSTREAM);
  assign acc_clear_o   = (state_q == S_TILE);
  assign acc_en_o      = (state_q == S_WAITY) && mxu_y_valid_i;
  assign rq_valid_o    = (state_q == S_REQ);
  assign rq_m0_o       = desc_q.m0;
  assign rq_shift_o    = desc_q.shift;
  assign rq_relu_o     = desc_q.relu;
  // memory writes are not en-gated inside the RAM, so gate them here
  assign act_we_o      = en_i && (state_q == S_RQWAIT) && rq_valid_i;
  assign am_clear_o    = (state_q == S_IDLE) && start_i;
  assign am_valid_o    = (state_q == S_RQWAIT) && rq_valid_i && last_layer;
  assign am_base_o     = IDX_W'(mt_q * N);
  assign tile_done_o   = (state_q == S_WAITY) && mxu_y_valid_i;

  assign busy_o = (state_q != S_IDLE);
  assign done_o = done_q;

  // ---------------------------------------------------------------------------
  // FSM
  // ---------------------------------------------------------------------------
  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      state_q <= S_IDLE;
      desc_q  <= '0;
      layer_q <= '0;
      mt_q    <= '0;
      kt_q    <= '0;
      cnt_q   <= '0;
      wptr_q  <= '0;
      done_q  <= 1'b0;
    end else if (en_i) begin
      unique case (state_q)
        S_IDLE: begin
          if (start_i) begin
            layer_q <= '0;
            done_q  <= 1'b0;
            state_q <= S_LAYER;
          end
        end

        S_LAYER: begin
          desc_q  <= lt_desc_i;
          wptr_q  <= lt_desc_i.w_base[W_ADDR_W-1:0];
          mt_q    <= '0;
          state_q <= S_TILE;
        end

        S_TILE: begin
          kt_q    <= '0;
          cnt_q   <= '0;
          state_q <= S_WLOAD;
        end

        S_WLOAD: begin
          if (cnt_q == CNT_W'(N)) state_q <= S_XSTREAM;
          else                    cnt_q   <= cnt_q + 1'b1;
        end

        S_XSTREAM: begin
          state_q <= S_WAITY;
        end

        S_WAITY: begin
          if (mxu_y_valid_i) begin
            wptr_q <= wptr_q + W_ADDR_W'(N);
            if (last_kt) begin
              state_q <= S_REQ;
            end else begin
              kt_q    <= kt_q + 8'd1;
              cnt_q   <= '0;
              state_q <= S_WLOAD;
            end
          end
        end

        S_REQ: begin
          state_q <= S_RQWAIT;
        end

        S_RQWAIT: begin
          if (rq_valid_i) begin
            if (!last_mt) begin
              mt_q    <= mt_q + 8'd1;
              state_q <= S_TILE;
            end else if (!last_layer) begin
              layer_q <= layer_q + 1'b1;
              state_q <= S_LAYER;
            end else begin
              state_q <= S_DONE;
            end
          end
        end

        S_DONE: begin
          done_q  <= 1'b1;
          state_q <= S_IDLE;
        end

        default: state_q <= S_IDLE;
      endcase
    end
  end

endmodule : tpu_controller
