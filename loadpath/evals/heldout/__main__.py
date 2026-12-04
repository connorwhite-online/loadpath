"""python -m loadpath.evals.heldout: the held-out cold benchmark (never tune on it)."""
import sys

from . import main

sys.exit(main())
