"""Write one held-out interior product's files, as loadpath.evals.interiors does for its own."""
import importlib
import sys

from ... import interiors
from . import PRODUCTS, __name__ as here

if len(sys.argv) < 3 or sys.argv[1] not in PRODUCTS:
    sys.exit("python -m loadpath.evals.heldout.interiors NAME OUT_DIR [--as-built]   (" + ", ".join(PRODUCTS) + ")")
print(interiors.write(sys.argv[1], sys.argv[2], "--as-built" in sys.argv,
                      importlib.import_module(f"{here}.{sys.argv[1]}").build))
