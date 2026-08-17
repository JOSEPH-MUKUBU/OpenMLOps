"""Point d'entrée du conteneur pipeline-runner.

Attend les services, initialise DVC/ZenML/MinIO, puis exécute la commande.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path("/app")


def run(cmd: list[str], check: bool = True) -> int:
    print(f"[entrypoint] {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd, cwd=str(ROOT))
    if check and result.returncode != 0:
        raise SystemExit(result.returncode)
    return result.returncode


def main() -> None:
    os.chdir(ROOT)
    os.environ.setdefault("PYTHONPATH", "/app")
    os.environ.setdefault("ZENML_ANALYTICS_OPT_IN", "false")

    if not (ROOT / ".git").exists():
        run(["git", "init"], check=False)
        run(["git", "config", "user.email", "openmlops@local"], check=False)
        run(["git", "config", "user.name", "OpenMLOps"], check=False)

    run([sys.executable, "/app/scripts/wait_for_services.py"])
    run([sys.executable, "/app/scripts/init_stack.py"], check=False)

    args = sys.argv[1:] or ["sleep", "infinity"]
    print(f"[entrypoint] exec: {' '.join(args)}", flush=True)
    os.execvp(args[0], args)


if __name__ == "__main__":
    main()
