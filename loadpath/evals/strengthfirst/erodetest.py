"""Strength-first with another erosion offset, defaults untouched.

python erodetest.py ERODE STUDY.json OUT [run args...]

Runs `loadpath run` with the constrained optimizer's `erode` (the eroded design's threshold is eta + erode; the repo default is 0.15)
replaced by ERODE for every call. The patch is in this script only; the library's default is unchanged.
Assumed: study.py imports optimize_constrained from .constrained at call time (it does, study.py around line 3934), so patching the module attribute reaches it.
"""
import dataclasses
import sys


def main():
    erode, study_path, out, *rest = sys.argv[1:]
    erode = float(erode)
    from loadpath import constrained as C
    from loadpath.__main__ import main as cli

    orig = C.optimize_constrained

    def patched(domain, nu, opts, limits, *a, **k):
        return orig(domain, nu, dataclasses.replace(opts, erode=erode), limits, *a, **k)

    C.optimize_constrained = patched
    raise SystemExit(cli(["run", study_path, "--out", out, *rest]))


if __name__ == "__main__":
    main()
