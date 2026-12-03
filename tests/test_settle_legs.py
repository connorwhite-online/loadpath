"""enclosure._settle_legs with its early-stopping path check chooses the same
legs as the full evaluation it replaced (speed push)."""
import importlib.util
import os
import subprocess

import numpy as np

from loadpath import enclosure


def _old_settle(pts, obstacles, lg, exit_bounds, pitch):
    from loadpath.enclosure import _Pen
    from loadpath.handoff import _path_check
    if len(lg) < 2:
        return lg

    def worst(legs):
        return _path_check(pts, _Pen(obstacles), legs, exit_bounds[0], exit_bounds[1], np.inf, step=0.2)[1]
    best = list(lg)
    w = worst(best)
    deltas = np.linspace(-pitch, pitch, 9)
    for _ in range(2):
        for i in range(len(best) - 1):
            d, L = best[i]
            for dl in deltas:
                if dl == 0 or L + dl <= 0:
                    continue
                trial = best[:i] + [(d, L + dl)] + best[i + 1:]
                wt = worst(trial)
                if wt < w - 1e-6:
                    best, w = trial, wt
            d, L = best[i]
            ok = [L + dl for dl in np.linspace(-pitch, pitch, 17)
                  if L + dl > 0 and worst(best[:i] + [(d, L + dl)] + best[i + 1:]) <= w + 1e-6]
            if ok:
                mid = best[:i] + [(d, 0.5 * (min(ok) + max(ok)))] + best[i + 1:]
                if worst(mid) <= w + 1e-6:
                    best = mid
    return best


def test_settled_legs_match_the_full_evaluation():
    rng = np.random.default_rng(1)
    for trial in range(6):
        centres = rng.uniform(-12, 12, (5, 3))
        radii = rng.uniform(1.5, 4, 5)

        def obstacles(p, centres=centres, radii=radii):
            d = np.linalg.norm(p[:, None, :] - centres[None], axis=2) - radii
            return d.min(axis=1)
        pts = rng.normal(0, 1.2, (80, 3))
        ex = (np.array([-40.0] * 3), np.array([40.0] * 3))
        lg = [(np.array([1.0, 0, 0]), 8.0), (np.array([0, 1.0, 0]), 6.0), (np.array([0, 0, 1.0]), None)]
        a = _old_settle(pts, obstacles, lg, ex, 0.4)
        b = enclosure._settle_legs(pts, obstacles, lg, ex, 0.4)
        assert [x[1] for x in a[:-1]] == [x[1] for x in b[:-1]], (trial, a, b)


if __name__ == "__main__":
    test_settled_legs_match_the_full_evaluation()
    print("all 1 passed")
