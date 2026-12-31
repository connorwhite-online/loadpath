"""Held-out products for judging interiors: written and judged like loadpath/evals/interiors, never tuned on (see the
rule in loadpath/evals/heldout). Their sources are pinned here, not in the shared list, so nobody meets them by accident.

    python -m loadpath.evals.heldout.interiors NAME OUT_DIR [--as-built]
"""
PRODUCTS = ("dock", "passport")
