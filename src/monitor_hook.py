"""Import-time registration of the current process with monitor.py's registry."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from monitor import register

register(
    name=Path(sys.argv[0]).stem,
    pid=os.getpid(),
    cmd=" ".join(sys.argv),
)
