"""Write one interior product's files: `python -m loadpath.evals.interiors NAME OUT_DIR [--as-built]`.
With `--built PART.stl...` in the folder of an earlier run: the delivered parts' holes against the maker's, nothing written.
Exits 1 when a hole of the brief is not the maker's (`outside_kept`): nothing downstream can see that."""
import importlib
import sys

from . import HOLE_OFF, PRODUCTS, outside_kept, write

if len(sys.argv) < 3:
    sys.exit("python -m loadpath.evals.interiors NAME OUT_DIR [--as-built]   (" + ", ".join(PRODUCTS) + ")")
built = sys.argv[sys.argv.index("--built") + 1:] if "--built" in sys.argv else []
if not built:
    print(write(sys.argv[1], sys.argv[2], "--as-built" in sys.argv))
beside = getattr(importlib.import_module(f"{__package__}.{sys.argv[1]}"), "BESIDE", ())
off = {k: v for k, v in outside_kept(sys.argv[2], built).items() if max(v.values()) > HOLE_OFF and k not in beside}
if off:
    sys.exit(f"holes that are not the maker's, mm^2 left shut or opened too far: {off}")
