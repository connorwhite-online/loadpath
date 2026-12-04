"""The same eval run as before, with all-thread stack dumps every 45 s and timing lines
around verify and the solvers (wrapped at run time; no source is changed)."""
import faulthandler
import functools
import json
import os
import sys
import threading
import time

LOG = os.environ["PROF_LOG"]          # the run's log; .stacks and .events sit beside it
T0 = time.time()
_lock = threading.Lock()


def note(**kw):
    with _lock, open(LOG + ".events", "a") as fh:
        fh.write(json.dumps({"s": round(time.time() - T0, 2), "pid": os.getpid(),
                             "thread": threading.current_thread().name, **kw}) + "\n")


def wrap(owner, name, before=None, after=None):
    f = getattr(owner, name)

    @functools.wraps(f)
    def g(*a, **k):
        info, t = {}, time.time()
        try:
            if before:
                info = before(a, k)
        except Exception as exc:  # noqa: BLE001 - the note must not change the run
            info = {"noteError": repr(exc)}
        note(ev="start", fn=name, **info)
        ok, out = False, None
        try:
            out = f(*a, **k)
            ok = True
            return out
        finally:
            extra = {}
            try:
                if after and ok:
                    extra = after(a, k, out)
            except Exception as exc:  # noqa: BLE001
                extra = {"noteError": repr(exc)}
            note(ev="end", fn=name, took=round(time.time() - t, 2), ok=ok, **info, **extra)

    setattr(owner, name, g)


def main():
    sys.path.insert(0, os.getcwd())
    from loadpath import direct, fem, macfactor, mg, nonlinear, verify

    note(ev="backend", backend=direct.backend(), sizes=direct._sizes(), rescue=direct.rescue_dofs())
    wrap(verify, "_verify_part",
         before=lambda a, k: {"max_cells": k.get("max_cells"), "min_pitch": k.get("min_pitch"),
                              "max_pitch": k.get("max_pitch"), "backend": direct.backend()},
         after=lambda a, k, r: {"analysisCells": r.get("analysisCells"), "analysisPitch": r.get("analysisPitch")})
    wrap(verify, "_buckling")
    wrap(verify, "_submodel_peak")
    wrap(verify, "_solve_grid", before=lambda a, k: {"cells": a[1].hm.n_elem, "dofs": a[1].hm.n_dof,
                                                     "cutcell": a[1].cg is not None, "useMg": _use_mg(a[1].hm.n_elem)})
    wrap(nonlinear, "linear_buckling", before=lambda a, k: {"dofs": a[0].n_dof, "cells": a[0].n_elem})
    wrap(direct.DirectSolver, "solve_many", before=lambda a, k: {"dofs": a[1].shape[0], "rhs": len(a[2])})
    wrap(mg.GridElasticity, "solve_many",
         before=lambda a, k: {"cells": a[0].mesh.n_elem, "dofs": a[0].mesh.n_dof, "rhs": len(a[1])},
         after=lambda a, k, r: {"iters": getattr(a[0], "last_iters", None)})
    wrap(fem.Solver, "solve_many", before=lambda a, k: {"dofs": a[1].shape[0], "rhs": len(a[2])},
         after=lambda a, k, r: {"iters": getattr(a[0], "last_iters", None)})
    wrap(fem.Solver, "solve", before=lambda a, k: {"dofs": a[1].shape[0]},
         after=lambda a, k, r: {"iters": getattr(a[0], "last_iters", None)})
    wrap(fem, "amg_solver", before=lambda a, k: {"dofs": a[0].shape[0]})
    wrap(macfactor.Accelerate, "__init__", before=lambda a, k: {"dofs": a[1].shape[0]})

    from loadpath.evals import run

    stacks = open(LOG + ".stacks", "w")
    faulthandler.enable()
    faulthandler.dump_traceback_later(45, repeat=True, file=stacks)
    note(ev="armed", interval=45)
    return run.main(sys.argv[1:])


def _use_mg(n):
    from loadpath.simp import _use_mg as f

    return f(n)


if __name__ == "__main__":
    sys.exit(main())
