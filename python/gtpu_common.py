"""
=============================================================================
 python/gtpu_common.py - constants and paths shared by every GestureTPU
                         Python script (single source of truth).
=============================================================================
 The numbers here MUST agree with the hardware:
   - network shape     : tb/tb_tpu_core*.sv, architecture_vivado.md §5
   - memory map/layout : rtl/pkg/tpu_pkg.sv, architecture_vivado.md §6
=============================================================================
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Gesture classes (index = class id produced by the TPU's argmax)
# ---------------------------------------------------------------------------
CLASSES = ["IDLE", "HOLD", "PUSH", "PULL", "WAVE"]
NUM_CLASSES = len(CLASSES)

# ---------------------------------------------------------------------------
# Network shape: 16 -> 16 (ReLU) -> 5 (padded to 8 for the hardware)
# ---------------------------------------------------------------------------
IN_DIM = 16          # samples per gesture window
HID_DIM = 16         # hidden neurons
OUT_DIM = 8          # output layer padded to a multiple of N (5 real + 3 zero)

# ---------------------------------------------------------------------------
# Sensor -> INT8 input encoding (the ESP32 firmware will do the same)
# ---------------------------------------------------------------------------
SAMPLE_PERIOD_MS = 50      # HC-SR04 sampled at 20 Hz -> 16 samples = 0.8 s window
CM_PER_LSB = 0.5           # 1 input LSB = 0.5 cm  -> 0..127 covers 0..63.5 cm
NO_ECHO = 127              # "nothing in range" / timeout reading
INPUT_SCALE = 1.0 / 128.0  # real value fed to the float network = x_int8 / 128

# ---------------------------------------------------------------------------
# Hardware memory map (tpu_pkg.sv)
# ---------------------------------------------------------------------------
SUPPORTED_N = (4, 8)       # array sizes the exporter generates files for
DATA_W = 8
ACC_W = 32
M0_W = 32
SHIFT_W = 6
W_DEPTH = 1 << 10          # weight memory words
B_DEPTH = 1 << 6           # bias memory words
MAX_LAYERS = 4

# ---------------------------------------------------------------------------
# Repository paths
# ---------------------------------------------------------------------------
REPO = Path(__file__).resolve().parent.parent
DATA_DIR = REPO / "data"
SYNTH_DIR = DATA_DIR / "synthetic"     # train.npz / test.npz
MODEL_DIR = DATA_DIR / "model"         # float_model.npz / int8_model.npz / *.json
MEM_DIR = REPO / "mem"                 # .mem files loaded by the RTL / testbench
FIG_DIR = REPO / "docs" / "figures"    # plots and GIFs for the report / slides
SIM_WORK = REPO / "sim" / "work"       # simulation output (pe_trace.csv lives here)


def ensure_dirs():
    for d in (SYNTH_DIR, MODEL_DIR, MEM_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)
