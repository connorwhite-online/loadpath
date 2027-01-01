"""On this branch only (issue 232): the designs are f576bd3b's, the grader is main's. Reads the finished bodies with main's loadpath.evals.bodies."""
import os
import subprocess
import sys
import tempfile

if __name__ == "__main__":
    t = tempfile.mkdtemp()
    subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/connorwhite-online/loadpath", t], check=True)
    args = [os.path.abspath(a) if not a.startswith("-") else a for a in sys.argv[1:]]
    sys.exit(subprocess.run([sys.executable, "-m", "loadpath.evals.bodies", *args], cwd=t, env={**os.environ, "PYTHONPATH": t}).returncode)
