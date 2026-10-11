"""
=============================================================================
 python/build_all.py - run the whole software flow in order
=============================================================================
   1. gesture_synth.py  synthetic dataset           -> data/synthetic/
   2. train_mlp.py      float training (numpy)      -> data/model/float_model.npz
   3. quantize.py       INT8 + m0/shift             -> data/model/int8_model.npz
   4. golden_model.py   bit-exact model, accuracy   -> data/model/golden_results.json
   5. export_hex.py     $readmemh files + read-back -> mem/*.hex

 After this, run the RTL check:
   powershell -ExecutionPolicy Bypass -File sim\\run_sim.ps1 -Test tb_tpu_core_trained
 and the animation:
   python python/visualize_wavefront.py

 Usage:  python python/build_all.py      (stops at the first failing step)
=============================================================================
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["gesture_synth.py", "train_mlp.py", "quantize.py", "golden_model.py", "export_hex.py"]

for i, step in enumerate(STEPS, 1):
    print(f"\n========== [{i}/{len(STEPS)}] {step} ==========", flush=True)
    rc = subprocess.call([sys.executable, str(HERE / step)])
    if rc != 0:
        print(f"\n*** {step} FAILED (exit {rc}) ***")
        sys.exit(rc)
print("\n========== software flow complete: mem/*.hex are up to date ==========")
