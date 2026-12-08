"""Optional R2R/RxR adapters; the frozen gpt_vln package is untouched."""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmarks"))

if os.environ.get("TOPOCOMPASS_PROJECT_ROOT"):
    sys.path.append(os.environ["TOPOCOMPASS_PROJECT_ROOT"])
