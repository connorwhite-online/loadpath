"""Thread pools that are safe beside numba's parallel kernels.

loadpath runs some independent work on Python threads (a study's load cases
in fem.Solver.solve_many and the cross-check, verify's submodel boxes and its
buckling check, field evaluation in narrowband.peval), and that work calls
numba parallel=True kernels (amgfast's smoother, femops, mgops, meshops).

numba picks a threading layer the first time a parallel kernel runs: tbb,
then omp, then workqueue. workqueue is the fallback, and it is not thread
safe: two Python threads inside parallel kernels at once abort the process
(SIGABRT, "Concurrent access has been detected"), with no traceback to
catch. pip numba on macOS arm64 lands on workqueue unless libomp is installed
(`brew install libomp`; omppool looks in /opt/homebrew/lib) or tbb is.

`pool(n)` hands out a ThreadPoolExecutor when threads are safe and useful,
and otherwise an executor that runs each task at once on the calling thread:
same interface (submit, map, shutdown, `with`), same results, in order.
Serial when:
- numba's threading layer is workqueue,
- LOADPATH_THREADS=1 (one thread means one thread, not one numba thread per
  Python thread),
- LOADPATH_POOL=0 (tasks side by side hold their memory together; membudget.one_at_a_time), or
- n <= 1.
"""
from __future__ import annotations

import os
import threading
from concurrent.futures import Executor, Future, ThreadPoolExecutor

__all__ = ["SerialExecutor", "helpers", "pool", "threading_layer", "threadsafe"]

_LAYER: str | None = None
_LOCK = threading.Lock()


def threading_layer() -> str | None:
    """numba's active threading layer ('tbb', 'omp' or 'workqueue'), or None
    without numba. Starts numba's thread pool if no parallel kernel has run
    yet (numba.threading_layer() only answers after that)."""
    global _LAYER
    if _LAYER is not None:
        return _LAYER or None
    with _LOCK:
        if _LAYER is not None:
            return _LAYER or None
        try:
            import numba
        except ImportError:
            _LAYER = ""
            return None
        try:
            _LAYER = numba.threading_layer()
        except ValueError:   # no parallel kernel has run yet
            try:
                from numba.np.ufunc.parallel import _launch_threads

                _launch_threads()
                _LAYER = numba.threading_layer()
            except Exception:  # noqa: BLE001 - can't tell: assume the unsafe fallback
                _LAYER = "workqueue"
        return _LAYER or None


def threadsafe() -> bool:
    """True when several Python threads may run numba parallel kernels at once."""
    return threading_layer() != "workqueue"


def _one_thread() -> bool:
    env = os.environ.get("LOADPATH_THREADS", "").strip()
    try:
        return bool(env) and int(env) <= 1
    except ValueError:
        return False


class SerialExecutor(Executor):
    """An Executor that runs each task when it is submitted, on the calling
    thread. Exceptions land in the future, as a pool's would."""

    def __init__(self, *_, **__):
        self._shutdown = False

    def submit(self, fn, /, *args, **kwargs):
        if self._shutdown:
            raise RuntimeError("cannot schedule new futures after shutdown")
        f = Future()
        try:
            f.set_result(fn(*args, **kwargs))
        except BaseException as e:  # noqa: BLE001 - delivered through the future
            f.set_exception(e)
        return f

    def map(self, fn, *iterables, timeout=None, chunksize=1, **_):
        # lazily, in order, raising where a pool's map would
        for args in zip(*iterables):
            yield fn(*args)

    def shutdown(self, wait=True, *, cancel_futures=False):
        self._shutdown = True


def pool(n: int, thread_name_prefix: str = "") -> Executor:
    """A ThreadPoolExecutor of n threads for tasks that call numba parallel
    kernels, or a SerialExecutor when threads would abort (workqueue), when
    LOADPATH_THREADS=1 or LOADPATH_POOL=0, or when n <= 1."""
    if n <= 1 or _one_thread() or os.environ.get("LOADPATH_POOL") == "0" or not threadsafe():
        return SerialExecutor()
    return ThreadPoolExecutor(n, thread_name_prefix=thread_name_prefix)


def helpers(fn, jobs, n: int) -> list:
    """fn(*job) for every job, on n Python processes of their own: for number work that holds the interpreter's lock.
    Results in order, an exception in its job's place. Neither forked (OpenMP aborts in a fork once it has threads) nor
    multiprocessing's spawn (that runs the caller's script again); a few jobs stay here."""
    import pickle
    import subprocess
    import sys
    from pathlib import Path

    def here(job):
        try:
            return fn(*job)
        except Exception as e:  # noqa: BLE001 - handed to the caller
            return e

    n = min(n, len(jobs))
    if n <= 1 or _one_thread():
        return [here(job) for job in jobs]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONPATH=os.pathsep.join([str(Path(__file__).parents[1]), *filter(None, [os.environ.get("PYTHONPATH")])]))
    code = f"from loadpath.pools import _help; _help({fn.__module__!r}, {fn.__qualname__!r})"
    got, left, lock = [None] * len(jobs), iter(range(len(jobs))), threading.Lock()

    def drive():
        with subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as p:
            while True:
                with lock:
                    i = next(left, None)
                if i is None:
                    p.stdin.close()
                    return
                pickle.dump(jobs[i], p.stdin, protocol=5)
                p.stdin.flush()
                got[i] = pickle.load(p.stdout)

    with ThreadPoolExecutor(n) as ex:
        for f in [ex.submit(drive) for _ in range(n)]:
            f.result()
    return got


def _help(module: str, name: str) -> None:
    """A helper's loop: jobs in, results out, until the caller closes. Prints go to stderr."""
    import importlib
    import pickle
    import sys

    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    fn = getattr(importlib.import_module(module), name)
    while True:
        try:
            job = pickle.load(sys.stdin.buffer)
        except EOFError:
            return
        try:
            got = fn(*job)
        except Exception as e:  # noqa: BLE001 - the caller's to judge
            got = e
        pickle.dump(got, out, protocol=5)
        out.flush()
