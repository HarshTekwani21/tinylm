"""Generate text from outputs/tiny_lm.pt (run the demo/train first to create it)."""
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
prompt = sys.argv[1] if len(sys.argv) > 1 else "Elena walked"
subprocess.run([sys.executable, str(root / "main.py"), "generate", "--prompt", prompt], cwd=root, check=True)
