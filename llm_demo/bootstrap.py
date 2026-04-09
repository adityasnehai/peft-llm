from __future__ import annotations

import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
LOCAL_PACKAGE_DIRS = [ROOT / ".python_packages_cuda", ROOT / ".python_packages"]

for package_dir in reversed(LOCAL_PACKAGE_DIRS):
    if package_dir.exists():
        sys.path.insert(0, str(package_dir))

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))

