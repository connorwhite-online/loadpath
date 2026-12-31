"""Fit the PA12 and PC constants of loadpath/durability.py on the rows marked "calibration" in
loadpath/evals/published, and print them (the rows marked "test" are never read here).

Fatigue: log10 N = a - k log10(max stress / strength) with normal scatter in log10 N, by maximum likelihood; a
run-out counts as "life at least N". The design line is moved down to 90% survival (Student's t for a new bar).
Creep: strain = stress / E (1 + phi (t / 1000 h)^n (stress / strength / 0.2)^m), least squares on log strain.

    python bench/fatigue_fit.py
"""
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.stats import norm, t as student

from loadpath.durability import CREEP_U_REF, N_REF
from loadpath.evals.published import schema
from loadpath.evals.published.creep.models import STRENGTH


def _calibration(category, name):
    return [s for s in schema.load(schema.ROOT / category / f"{name}.json")["specimens"] if s["role"] == "calibration"]


def fatigue(name):
    x, y, ran_out = [], [], []
    for s in _calibration("fatigue", name):
        m = s["measured"]
        out = "life" in m
        x.append(np.log10((s["stress"] if out else m["stressAtLife"]["value"]) / s["uts"]))
        y.append(np.log10(m["life"]["value"] if out else s["cycles"]))
        ran_out.append(out)
    x, y, ran_out = np.array(x), np.array(y), np.array(ran_out)

    def loss(q):
        a, k, ls = q
        z = (y - (a - k * x)) / np.exp(ls)
        return -(norm.logpdf(z[~ran_out]) - ls).sum() - norm.logsf(z[ran_out]).sum()

    a, k, ls = min((minimize(loss, (0, k0, -1), method="Nelder-Mead", options={"maxiter": 8000, "xatol": 1e-7})
                    for k0 in (3, 6, 10)), key=lambda r: r.fun).x
    n = int((~ran_out).sum())
    sd = np.exp(ls) * np.sqrt(n / (n - 2))
    down = student.ppf(0.9, n - 2) * sd * np.sqrt(1 + 1 / n)
    return {"slope": k, "ratio": 10 ** ((a - down - np.log10(N_REF)) / k), "sd of log10 life": sd, "failures": n,
            "runOuts": int(ran_out.sum())}


def creep(name):
    p = [(s["stress"], 100 * s["stress"] / s["E"], h, s["measured"][f"strain{h}h"]["value"])
         for s in _calibration("creep", name) for h in (10, 1000)]
    u = STRENGTH["pa12"] * CREEP_U_REF

    def miss(q):
        return [np.log(e * (1 + q[0] * (h / 1000) ** q[1] * (s / u) ** q[2]) / m) for s, e, h, m in p]

    r = least_squares(miss, (1.0, 0.2, 0.3))
    return {"phi_1000": r.x[0], "n": r.x[1], "stress exponent": r.x[2], "sd of log strain": float(np.std(r.fun))}


if __name__ == "__main__":
    for what, got in (("PA12 fatigue", fatigue("sls-pa12-2024")), ("PC fatigue", fatigue("fff-four-plastics-2026")),
                      ("PA12 creep", creep("sls-pa12-1000h-2022"))):
        print(what, {k: round(float(v), 3) for k, v in got.items()})
