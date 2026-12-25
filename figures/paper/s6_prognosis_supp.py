"""Compatibility entry point for Figure S7. See docs/survival.md."""

import os
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    supp = Path(os.environ.get("SUPP", root / "supplementary")).expanduser().resolve()
    args = sys.argv[1:] or [
        "--file5",
        str(supp / "Additional_file_5_Survival_results.xlsx"),
    ]
    subprocess.run(
        [sys.executable, str(root / "scripts/plot_figure4.py"), "--figure", "S7", *args],
        check=True,
    )
