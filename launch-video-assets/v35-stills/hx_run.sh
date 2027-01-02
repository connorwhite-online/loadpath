# One command: design + solve both fluids on the mesh named in hx-config.json, then rebuild the cutaway data.
# Run from launch-video/: bash py/hx_run.sh [config.json]. Resumable: a fluid whose hx-flow-<fluid>.npz exists is skipped.
set -e
cd "$(dirname "$0")/.."
export HX_CONFIG=${1:-hx-config.json}
PY=${PY:-/Users/connorwhite/Documents/GitHub/loadpath-evals/.venv/bin/python}
LP=$($PY -c "import json,os;print(os.path.abspath(json.load(open('$HX_CONFIG'))['loadpath']))")
export PYTHONPATH=$LP:$PWD/py
$PY py/hx2_solve.py
$PY py/hx2_cut.py
echo "cutaway data rebuilt; render with: bash blender/stills.sh 640,700,790"
