"""Write one interior product's files: `python -m loadpath.evals.interiors NAME OUT_DIR [--as-built]`."""
import sys

from . import PRODUCTS, write

if len(sys.argv) < 3:
    sys.exit("python -m loadpath.evals.interiors NAME OUT_DIR [--as-built]   (" + ", ".join(PRODUCTS) + ")")
print(write(sys.argv[1], sys.argv[2], "--as-built" in sys.argv))
