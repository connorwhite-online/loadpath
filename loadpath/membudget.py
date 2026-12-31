"""Peak memory of a case: measured while it runs, estimated before it starts, refused when it cannot fit.

A case the kernel kills leaves no row, no peak and no reason, and the loss is found hours later (the remote's full
tier after 2 h 46 min on the 14 GB cloud box). Here a case runs in a child process that its parent watches (`run`):

- **measured**: the largest resident memory of the child and everything it started (meshers, pools), polled every
  0.1 s and written to the case's row (`memory.peakGB`). Anonymous and shared memory only: file pages are the
  kernel's to drop. Kept per case and tier in evals/baselines/memory.json (`record`).
- **estimated**: `estimate` is the peak recorded for that case and tier. A case nobody has measured is not
  estimated: the only model there is, study._run_bytes, is a planning ceiling well above most real peaks, and a
  refusal on it would drop cases that fit.
- **refused**: `refusal` says no before the start when the peak does not fit in the memory free now, and names the
  setting that fits when one has been run and measured (evals.run --set, kept under the case's "fits").
- **stopped**: a case that outgrows the box anyway is stopped by its parent just before the kernel would do it, and
  its row says so, with the peak it had reached.

- **run again**: a case stopped for memory runs once more with one thing at a time, no searches side by side and no
  check in the background (`one_at_a_time`: the same work, later), and the record remembers to start it that way.

Nothing here changes what a case computes. Two runs can still part ways: the solver factors a matrix or iterates by the
memory free at that moment (direct.factor_budget), equal to its tolerance and not to the last digit. The robot turret
gave the same nine parts to every digit printed with its tet check in the background and in turn, and then another
tenth (142 g against 144, 2026-12-31); that this is the reason is likely, not shown.

No formula names the setting. Peak memory does not follow the grid: the arm link peaked at 3.6 GB on 40k cells and at
9.4 GB on 10k (2026-12-31, 14 GB box), since a small grid runs its pitch starts side by side, and a tet check sizes its
elements to the machine. A rule scaling cells by memory (as cells^(4/3)) named 32.6k cells for 3 GB, and that run
passed 3 GB.
"""
from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import time

RECORDS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evals", "baselines", "memory.json")
EVERY = 0.1               # s between readings
# The case is stopped with this much left. A worker allocating flat out touches pages at a few GB/s, so it can take
# a few hundred MB between two readings.
RESERVE_BYTES = 0.5e9


# --- reading -------------------------------------------------------------------------------------------------------

def _descendants(pid: int) -> list[int]:
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        try:
            for t in os.listdir(f"/proc/{p}/task"):
                with open(f"/proc/{p}/task/{t}/children") as fh:
                    todo += [int(x) for x in fh.read().split()]
        except OSError:                 # it, or one of its threads, ended meanwhile
            pass
    return out


def _resident(pid: int) -> float:
    anon = 0.0
    try:
        with open(f"/proc/{pid}/status") as fh:
            for line in fh:
                if line.startswith(("RssAnon:", "RssShmem:")):
                    anon += float(line.split()[1]) * 1024.0
    except OSError:
        pass
    return anon


def _ps_tree(pid: int) -> tuple[float, list[int]]:
    """No /proc (macOS): one `ps` for the whole tree."""
    rss, kids = {}, {}
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,rss="], capture_output=True, text=True).stdout
    for line in out.splitlines():
        p, pp, r = (int(x) for x in line.split())
        rss[p] = r * 1024.0
        kids.setdefault(pp, []).append(p)
    tree, todo = [], [pid]
    while todo:
        p = todo.pop()
        tree.append(p)
        todo += kids.get(p, [])
    return sum(rss.get(p, 0.0) for p in tree), tree


def tree_bytes(pid: int) -> tuple[float, list[int]]:
    """(resident bytes of `pid` and all it started, their pids)."""
    if not os.path.isdir("/proc/self/task"):
        return _ps_tree(pid)
    tree = _descendants(pid)
    return sum(_resident(p) for p in tree), tree


def free_bytes() -> float | None:
    """Memory this box can still give (its container's limit counted), or None where only a guess exists (macOS)."""
    from .study import _available_bytes

    return _available_bytes() if os.path.exists("/proc/meminfo") else None


# order, not design: independent searches one after another (study._workers), no tet check in the background of the
# search (study._TetPrefetch), and a pool's tasks in turn (pools.pool: verify's buckling check beside its stress solve)
_ALONE = {"LOADPATH_WORKERS": "1", "LOADPATH_TET_PREFETCH": "0", "LOADPATH_POOL": "0"}


@contextlib.contextmanager
def one_at_a_time(on: bool = True):
    """What starts inside runs one thing at a time (_ALONE). On the 14 GB box (2026-12-31) the mbb beam's three pitch
    starts held 13.1 GB together, the robot turret's background tet check 10.3 GB beside its search's 2.8, and the speaker's last check (1.5 mm
    grid) 13.5 with buckling beside the stress solve, 12.0 without."""
    old = {k: os.environ.get(k) for k in _ALONE}
    if on:
        os.environ.update(_ALONE)
    try:
        yield
    finally:
        for k, v in old.items() if on else ():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def measured(suite: str, case: str, once) -> tuple:
    """(value, memory) of `once()` (a run and its `watch`), run again one thing at a time when it was stopped for
    memory with several going; straight away so when the record says it needs that."""
    alone = all(os.environ.get(k) == v for k, v in _ALONE.items())
    known = bool((estimate(suite, case) or {}).get("oneAtATime"))
    with one_at_a_time(known and not alone):
        got, mem = once()
    if known and not alone:
        mem["oneAtATime"] = True
    elif "stopped" in mem and not alone:
        print(json.dumps({"stage": "oneAtATime", "case": case, "stopped": mem["stopped"]}), flush=True)
        with one_at_a_time():
            got, mem = once()
        mem["oneAtATime"] = True
    return got, mem


def allowed(limit: float | None = None) -> float | None:
    """Bytes a case started now may hold: what is free less RESERVE_BYTES, and no more than `limit`."""
    free = free_bytes()
    room = None if free is None else free - RESERVE_BYTES
    return room if limit is None else limit if room is None else min(room, limit)


# --- measuring and stopping ----------------------------------------------------------------------------------------

def _stop(tree: list[int]) -> None:
    held, before = sum(_resident(p) for p in tree), free_bytes()
    for p in tree:
        try:
            os.kill(p, signal.SIGKILL)
        except OSError:
            pass
    # several GB take the kernel a while to hand back, after the process itself reads empty: what runs next must not
    # take the box as full (a retry was started with 3.5 GB "free" on an idle 14 GB box)
    end = time.time() + 30.0
    while before is not None and time.time() < end and (free_bytes() or 0.0) < before + 0.9 * held:
        time.sleep(0.05)


def watch(pid: int, running, limit: float | None = None, case: str | None = None, out: str | None = None) -> dict:
    """Follow `pid` until `running()` is false: {"peakGB", "allowedGB" (`allowed`, at the start)}, and "stopped" with
    the reason when it had to be ended: its tree passed `limit` bytes, or the box had RESERVE_BYTES left.
    With `case` and `out`, out/<case>.memory.json holds the peak so far as a row `record` reads: a run cut off by its
    own time limit (a hosted runner's 4 h) still says what the case needs at least."""
    room, start = allowed(limit), free_bytes()
    result = {"peakGB": 0.0, **({"allowedGB": round(room / 1e9, 2)} if room else {})}
    every = EVERY if os.path.isdir("/proc/self/task") else 1.0
    peak, noted, t0 = 0.0, 0.0, time.time()
    note = os.path.join(out, f"{case}.memory.json") if case and out else None
    while running():
        held, tree = tree_bytes(pid)
        peak = max(peak, held)
        if note and peak > 1.02 * noted:
            noted = peak
            try:
                with open(note, "w") as fh:
                    json.dump([{"case": case, "seconds": time.time() - t0,
                                "memory": {**result, "peakGB": round(peak / 1e9, 2), "unfinished": True}}], fh)
            except OSError:             # no folder or a full disk: the case itself is not to fail for it
                note = None
        left = free_bytes()
        why = None
        if limit is not None and held > limit:
            why = f"it held {held / 1e9:.1f} GB, over the {limit / 1e9:.1f} GB allowed"
        elif left is not None and left < RESERVE_BYTES:
            why = f"it held {held / 1e9:.1f} GB and the box had {left / 1e9:.1f} GB left"
            others = (start or left) - left - held
            if others > RESERVE_BYTES:
                # what else started on the box since: the stop says nothing about this case (`record` leaves it out)
                result["othersGB"] = round(others / 1e9, 2)
                why += f"; others on it took {others / 1e9:.1f} GB meanwhile"
        if why:
            _stop(tree)
            result["stopped"] = why
            break
        time.sleep(every)
    result["peakGB"] = round(peak / 1e9, 2)
    if note and os.path.exists(note):
        os.remove(note)                 # the case's own row has it now
    return result


def _child(fn, args, conn):
    conn.send(fn(*args))
    conn.close()


def run(fn, *args, limit: float | None = None, case: str | None = None, out: str | None = None) -> tuple:
    """fn(*args) in a fresh process, watched: (its value, watch's dict). The value is None when the process was
    stopped or died; "died" then holds its exit code."""
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    here, there = ctx.Pipe(duplex=False)
    free_bytes()                        # imports study (a second or two), which the case would run through unwatched
    p = ctx.Process(target=_child, args=(fn, args, there))
    p.start()
    there.close()
    got = []

    def running():
        # the value is read as soon as it is there: a row larger than the pipe's buffer keeps the child alive
        if not got and here.poll():
            try:
                got.append(here.recv())
            except EOFError:
                return False
        return p.is_alive() and not got

    mem = watch(p.pid, running, limit, case, out)
    p.join()
    if not got and "stopped" not in mem and here.poll():
        try:
            got.append(here.recv())
        except EOFError:
            pass
    if not got and "stopped" not in mem:
        mem["died"] = p.exitcode
    return (got[0] if got else None), mem


def failure(mem: dict) -> str:
    """What to write in the row of a case that has no result."""
    if "stopped" in mem:
        return f"stopped for memory: {mem['stopped']}"
    code = mem.get("died")
    how = "killed, most likely by the kernel for memory" if code == -signal.SIGKILL else f"exit code {code}"
    return f"worker process died ({how}); peak {mem['peakGB']:.1f} GB"


# --- estimating and refusing ---------------------------------------------------------------------------------------

def records(path: str | None = None) -> dict:
    try:
        with open(path or RECORDS) as fh:
            return json.load(fh)
    except FileNotFoundError:
        return {}


def estimate(suite: str, case: str, book: dict | None = None) -> dict | None:
    """The peak recorded for `case` ({"peakGB", ...}), or None: never measured. `suite` is the table it was measured
    in: "full", "coarse" (evals.run), "truth-full", "truth-fast" (evals.truth.run)."""
    return ((records() if book is None else book).get(suite) or {}).get(case)


def refusal(suite: str, case: str, limit: float | None = None, book: dict | None = None) -> str | None:
    """Why `case` cannot run in the memory there is (`allowed`), or None. A case never measured is let through,
    watched. One that was stopped has no peak, only a floor: it needs more room than the run it outgrew had."""
    e = estimate(suite, case, book)
    room = allowed(limit)
    if e is None or room is None:
        return None
    need = float(e["peakGB"]) * 1e9
    said = (f"it held {need / 1e9:.1f} GB before its last run was cut off" if e.get("unfinished")
            else f"it peaked at {need / 1e9:.1f} GB when last measured")
    if e.get("stopped"):
        # (RESERVE_BYTES more: what is free on an idle box differs by some hundred MB between two runs)
        need = max(need, float(e.get("allowedGB") or 0.0) * 1e9) + RESERVE_BYTES
        said = f"it outgrew {(need - RESERVE_BYTES) / 1e9:.1f} GB when last measured"
    if need <= room:
        return None
    fits = [f for f in e.get("fits") or [] if f["peakGB"] * 1e9 <= room]
    best = max(fits, key=lambda f: f["peakGB"], default=None)      # the least cut back of those that fit
    return (f"refused before the start: {said} ({e.get('commit', 'no commit noted')}) and {room / 1e9:.1f} GB can be "
            "used here. "
            + (f"--set {best['set']} fits: {best['peakGB']} GB measured (not comparable with the baseline). " if best
               else "No setting has been measured to fit. ")
            + "--ignore-memory runs it anyway, watched")


def line(suite: str, label: str, limit: float | None = None, case: str | None = None) -> str:
    """One case of a --list: its recorded peak, and the refusal it would get now."""
    case = case or label
    e = estimate(suite, case)
    if e is None:
        return f"{label}  peak not measured"
    peak = f"over {max(e['peakGB'], e.get('allowedGB') or 0.0)} GB (stopped)" if e.get("stopped") else f"peak {e['peakGB']} GB"
    if e.get("unfinished"):
        peak = f"at least {e['peakGB']} GB (run cut off)"
    why = refusal(suite, case, limit)
    return f"{label}  {peak}" + (f"  {why}" if why else "")


# --- keeping the record --------------------------------------------------------------------------------------------

def record(suite: str, rows: list, path: str | None = None, commit: str | None = None) -> dict:
    """Write the `memory` of finished `rows` into the record (evals/baselines/memory.json), replacing the same
    cases. A row run with --set goes under its case's "fits", if it finished. A row refused, skipped or cut short by a crash
    measured nothing and leaves the old figure, as does one stopped because others filled the box.
    A row of another tier than `suite` is an error: the desk hub's coarse 12.7 GB once stood as its full tier's, which
    had been stopped at 14.9."""
    path = path or RECORDS
    book = records(path)
    table = book.setdefault(suite, {})
    for r in rows:
        m = r.get("memory")
        if (not m or r.get("refused") or r.get("skipped") or "died" in m or "othersGB" in m
                or (r.get("error") and "stopped" not in m and "unfinished" not in m)):
            continue
        if r.get("tier") not in (None, suite.removeprefix("truth-")):
            raise ValueError(f"{r['case']} ran on the {r['tier']} tier, not {suite}")
        old = table.get(r["case"]) or {}
        if r.get("set"):
            if old and "stopped" not in m and "unfinished" not in m and not r.get("error"):
                old["fits"] = [f for f in old.get("fits") or [] if f["set"] != r["set"]] + [
                    {"set": r["set"], "peakGB": m["peakGB"], "pass": bool(r.get("pass"))}]
            continue
        table[r["case"]] = {"peakGB": m["peakGB"], "seconds": round(float(r.get("seconds") or 0.0)),
                            **{k: m[k] for k in ("allowedGB", "stopped", "unfinished", "oneAtATime") if k in m},
                            **({"commit": commit} if commit else {}),
                            **({"fits": old["fits"]} if old.get("fits") else {})}
    book[suite] = dict(sorted(table.items()))
    with open(path, "w") as fh:
        json.dump(book, fh, indent=1)
        fh.write("\n")
    return book


def _commit() -> str | None:
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                       cwd=os.path.dirname(os.path.abspath(__file__)))
    return r.stdout.strip() or None


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description="Keep the peak memory of finished eval rows (evals/baselines/memory.json)")
    ap.add_argument("suite", choices=["full", "coarse", "truth-full", "truth-fast"])
    ap.add_argument("rows", nargs="+", help="from --jobs 1 runs: scorecard.json (evals.run), results.json (evals.truth.run) or a <case>.memory.json")
    ap.add_argument("--commit", help="the commit they ran on (default: this checkout's)")
    a = ap.parse_args(argv)
    for f in a.rows:
        with open(f) as fh:
            record(a.suite, json.load(fh), commit=a.commit or _commit())
    return 0


if __name__ == "__main__":
    sys.exit(main())
