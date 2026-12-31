"""`python -m loadpath.evals.oneshot NAME OUT [--exterior] [--full]`."""
import sys

from . import main

main(sys.argv[1:])
