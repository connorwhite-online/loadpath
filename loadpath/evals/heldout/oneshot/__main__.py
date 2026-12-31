"""One held-out product from its render, as loadpath.evals.oneshot does for its own."""
import sys

from ...oneshot import main
from ..interiors import PRODUCTS

main(sys.argv[1:], PRODUCTS, "loadpath.evals.heldout.interiors", "loadpath.evals.heldout.oneshot")
