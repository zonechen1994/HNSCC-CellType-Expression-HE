"""Compatibility entry point for Figure S4. See docs/survival.md."""

import os
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    supp = Path(os.environ.get("SUPP", root / "supplementary")).expanduser().resolve()
    args = sys.argv[1:] or [
        "--file4",
        str(supp / "Additional_file_4_Source_Data.xlsx"),
    ]
    subprocess.run(
        [sys.executable, str(root / "scripts/plot_figure4.py"), "--figure", "S4", *args],
        check=True,
    )
