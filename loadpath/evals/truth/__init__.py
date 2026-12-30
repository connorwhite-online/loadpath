"""Ground-truth evals: real designer CAD with a known answer, graded one way.

manifest.json lists every source (URL, licence, sha256, units, real size) and
every case; fetch.py downloads sources into a cache (never into git);
answerkey.py turns a clean STEP into the degraded, generator-like mesh a
surfacing run is given, keeping the STEP as the key; grade.py scores one
result against its key; run.py runs a tier of cases and writes one table.
See docs/development-notes/TRUTH-EVALS.md.
"""
