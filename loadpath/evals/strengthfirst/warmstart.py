"""Strength-first from another run's finished shape.

python warmstart.py STUDY.json FIELD.npz OUT [run args...]

Runs `loadpath run` on STUDY (goal.method constrained) with the constrained optimizer's compliance start design
replaced by FIELD (a `.field.npz` saved beside a run's STL), mapped onto this run's grid cell by cell by nearest
cell centre. Everything else (limits, bisection, checks) is the normal pipeline.
Assumed: the field's own grid is rebuilt from the same study at the pitch stored in the field, with or without cut walls,
whichever matches the stored cell count.
"""
import sys

import numpy as np


def main():
    study_path, field_path, out, *rest = sys.argv[1:]
    z = np.load(field_path)
    xold, pitch_old = np.asarray(z["xphys"], float), float(z["pitch"])
    from scipy.spatial import cKDTree

    from loadpath import study as S
    from loadpath.__main__ import main as cli
    from loadpath.domain import build_domain

    cache = {}

    def start(study, domain, vf, radius, should_stop):
        if "x" not in cache:
            old = None
            for cut in (True, False):
                d = build_domain(study, pitch=pitch_old, cut_walls=cut)
                if d.n_elem == len(xold):
                    old = d
                    break
            if old is None:
                raise SystemExit(f"field has {len(xold)} cells; no rebuilt grid at pitch {pitch_old} matches")
            cache["old"] = (old, cKDTree(old.mesh.elem_centers()))
        old, tree = cache["old"]
        _, idx = tree.query(domain.mesh.elem_centers())
        x0 = np.clip(xold[idx], 0.0, 1.0)
        print(f"warm start from {field_path}: {len(xold)} cells at {pitch_old} mm onto {domain.n_elem} at {domain.pitch} mm,"
              f" mean density {x0.mean():.3f}", flush=True)
        return x0

    S._coarse_start = start
    sys.exit(cli(["run", study_path, "--out", out, "--no-render", "--viewer", "none", "--no-bundle", *rest]))


if __name__ == "__main__":
    main()
