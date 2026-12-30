"""A Shell that has answered a big read-only grid keeps a weakref to it (shapes.Shell.sdf);
the design step pickles shapes for worker processes and checkpoints, and that failed with
"cannot pickle 'weakref.ReferenceType' object" (enclosure-desk-hub, enclosure-remote)."""
import pickle

import numpy as np

from loadpath.shapes import Box, Shell


def test_shell_pickles_after_answering_a_readonly_grid():
    sh = Shell(Box((0, 0, 0), (10, 10, 10)), Box((1, 1, 1), (9, 9, 9)))
    g = np.random.default_rng(0).uniform(-1, 11, (310_000, 3))
    g.flags.writeable = False
    d = sh.sdf(g)
    assert "_sdf_memo" in sh.__dict__           # the cache is set, the case that failed
    back = pickle.loads(pickle.dumps(sh))
    assert np.allclose(back.sdf(g[:1000]), d[:1000])
    assert "_sdf_memo" in sh.__dict__           # the original keeps its cache


if __name__ == "__main__":
    test_shell_pickles_after_answering_a_readonly_grid()
    print("all 1 passed")
