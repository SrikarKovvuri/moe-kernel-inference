"""Select the immutable historical package, independently of editable installs."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HISTORICAL = ROOT / "approach_1_individual_kernel_fusion" / "src"
sys.path.insert(0, str(HISTORICAL))

import phasemoe  # noqa: E402

if Path(phasemoe.__file__).resolve().parent != HISTORICAL / "phasemoe":
    raise RuntimeError("A different phasemoe package was already imported")
