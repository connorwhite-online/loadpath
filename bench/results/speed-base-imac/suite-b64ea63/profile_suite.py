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
        ok, out, error = False, None, None
        try:
            out = f(*a, **k)
            ok = True
            return out
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"[:300]
            raise
        finally:
            extra = {"error": error} if error else {}
            try:
                if after and ok:
                    extra = after(a, k, out)
            except Exception as exc:  # noqa: BLE001
                extra = {"noteError": repr(exc)}
            note(ev="end", fn=name, took=round(time.time() - t, 2), ok=ok, **info, **extra)

    setattr(owner, name, g)


def install():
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
    wrap(macfactor.Accelerate, "solve", before=lambda a, k: {"dofs": a[0].n, "shape": list(getattr(a[1], "shape", []))})
    wrap(direct, "factor_budget", before=lambda a, k: {"share": (a[0] if a else None) or direct.FACTOR_SHARE},
         after=lambda a, k, r: {"budgetGB": r and round(r / 1e9, 3),
                                "freeGB": r and round(r / ((a[0] if a else None) or direct.FACTOR_SHARE) / 1e9, 3)})

    wrap(direct, "_macos_available", after=lambda a, k, r: {"vmstatGB": r and round(r / 1e9, 3),
                                                            "needGB_623k": round(direct.VERIFY_BYTES_PER_DOF * 622785 / 1e9, 3)})
    global stacks
    stacks = open(f"{LOG}.stacks" if __name__ == "__main__" else f"{LOG}.stacks.{os.getpid()}", "w")
    faulthandler.enable()
    # no periodic dumps: the dump thread can spin on a native thread and then hang interpreter exit
    note(ev="armed", interval=45)


def reach_children():
    """Enclosure cases work in `python -c "...loadpath.enclosure..."` children: install there too."""
    import subprocess

    init = subprocess.Popen.__init__
    here = os.path.dirname(os.path.abspath(__file__))

    def patched(self, args, *a, **k):
        if isinstance(args, list) and len(args) > 2 and args[1] == "-c" and "loadpath.enclosure" in args[2]:
            pre = f"import sys; sys.path.insert(0, {here!r}); import profile_suite as P; P.install(); P.reach_children(); "
            args = [args[0], "-c", pre + args[2], *args[3:]]
        elif isinstance(args, list) and args[1:3] == ["-m", "loadpath"]:
            pre = f"import sys, runpy; sys.path.insert(0, {here!r}); import profile_suite as P; P.install(); P.reach_children(); "
            args = [args[0], "-c", pre + "runpy.run_module('loadpath', run_name='__main__', alter_sys=True)", *args[3:]]
        init(self, args, *a, **k)

    subprocess.Popen.__init__ = patched


def main():
    install()
    reach_children()
    from loadpath.evals import run

    return run.main(sys.argv[1:])


def _use_mg(n):
    from loadpath.simp import _use_mg as f

    return f(n)


if __name__ == "__main__":
    sys.exit(main())
elif __name__ == "__mp_main__":   # a spawned outcome/orient worker: time its solves too
    install()
