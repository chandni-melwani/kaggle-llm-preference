"""
scripts/launch_detached.py
==========================
Launches scripts/run_phase3_embeddings.py as a detached background process on Windows.
"""

import os
import subprocess
import sys
from pathlib import Path

def main():
    root_dir = Path(__file__).resolve().parent.parent
    os.chdir(root_dir)
    log_file = root_dir / "logs" / "embed.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    
    python_exe = root_dir / ".venv" / "Scripts" / "python.exe"
    script_path = root_dir / "scripts" / "run_phase3_embeddings.py"
    
    cmd = f'"{python_exe}" -u "{script_path}" >> "{log_file}" 2>&1'
    
    CREATE_NO_WINDOW = 0x08000000
    p = subprocess.Popen(
        cmd,
        shell=True,
        cwd=str(root_dir),
        creationflags=CREATE_NO_WINDOW,
    )
    print(f"Spawned PID: {p.pid}")

if __name__ == "__main__":
    main()
