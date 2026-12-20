"""Zebra variation on the six primary boot.008_0 Carrera panels.

OPENBLAS_NUM_THREADS=1 python -m loadpath.benchmarks.highlightfit porsche.glb out
Reference: https://raw.githubusercontent.com/playcanvas/web-components/3bbc62b84a657016813082075b1a0d5afb5d996b/examples/assets/models/porsche-911-carrera-4s.glb

Compare the current scattered-panel fitter (jerk), fairfit's geometric
variation residual and the highlight residual. The last two use identical
source samples, quintic nets, starting shapes, data weighting and solver.
fair_fit itself needs closed cages. These are independent open sheets.
Evaluate each reopened STEP with four light angles halfway between
the training angles, at three interior quadrature points per triangle.
The plane of projection is the same for all fits of a given panel.
With --guarded, also measure the length-weighted errors at trim edge
midpoints and integrate the squared error along each trim, including holes.
With --triangle-precision in mm, compare guarded fits with and without
the peak term. Bound the worst deviation across all projected source
triangles for every method after STEP readback. Also bound each entire
trim loop independently at that precision (trimLoopPeaks, in mm). Use
straight segments in both source XYZ and corresponding UV. sourceMm
and pointMm locate the source and reopened spline at the attained lower
bound. The summary trimPeak takes the largest lower and upper bounds
separately. trimMaxMm and maxTrimMm still measure edge midpoints only.
With --protect-trims, each whole-triangle fit also limits the error
on each complete trim loop to the corresponding variation fit's peak.
This includes the span reference used to compare later corrections.
Compare trimLoopPeaks after STEP readback to the same loss's variation
row. trimReferenceKept indicates that the reference net was unchanged.
With --protect-stripes, each whole-triangle fit also protects the two
worst reflection rates per trim loop against the variation fit. Check
trimLoops on the reopened STEP using --zebra-rtol and --trim-spacing.
The inspection grid samples edges independently of the fitting stations.
With --light-rounds and --triangle-precision, also refine the peak fit
using 15-degree light intervals. That pass omits the four test angles.
With --zebra-refine and --light-rounds, also try to reduce the worst
direction and spacing rates at the training centroids. That pass covers
all light angles. The three interior test points remain independent.
With --span-refine and --zebra-refine, also compare an optional distance
correction after bisecting each knot span. Report the resulting pole
counts and whether the larger net was accepted on each face.
With --trim-rounds and --span-refine, compare further corrections on
that net against separate peak limits for the outer trim and each hole.
For export, start all trim variants from one span fit per face and loss.
Timed repeats still solve each method independently from the input mesh.
Add --match-lights to compare limiting both rates at each of the twelve
fitting lights during these extra steps, alongside the all-angle limits.
Add --protect-interior with --match-lights to compare an additional
interior fit. Like matched, it protects each loop at twelve lights.
It also bounds the change of both interior maxima over all angles on
the centroids and separately on the three off-centre sites of the
degree-three triangle rule. Check mesh vertices, edge midpoints and
the middle triplet of the degree-eight rule separately. A failed check
triggers a retry with these three groups in the model. The degree-two
inspection sites remain independent. Use --interior-change-atol to
check those sites against the same span fit after STEP readback.
Use --combined-guards with --match-lights to also fit a combined
branch with continuous light protection on the interior and each
trim loop. It guards centroids on triangles touching any trim vertex
separately from the remaining centroids. It also guards the vertices
and edge midpoints of each loop as separate sets. Use --split-trim-probes
to recheck the trim vertices and midpoints after export. The independent
regularly spaced grid remains unchanged.
Add --sweep-lights with --match-lights to include a separate swept
fit guarding every whole degree. In this comparison all methods report
the same 180 angles, including the twelve fitting lights.
Use --sweep-thirds with --match-lights to compare both the one-degree
and one-third-degree fits. Report all 540 lights for every method,
keeping the four halfway test angles independent. Both sweep modes
are checked on the six reopened Carrera faces.
Use --sweep-continuous with --match-lights to also guard the change
in each loop maximum across the entire half turn. The four test angles
are then covered on the training trims. The interior test positions
and the requested STEP inspection grid are sampled separately.
With trim spacing, each loop's lightPeaks then reports the two rates
at the independent edge probes in matchedAnglesDeg order.
Add --trim-change-atol with --trim-spacing and --trim-rounds to bound
the worst signed increase from the corresponding span fit at matching
light angles, in rad/m and 1/m. Each loop's peakChange compares two
maxima at the same angle, possibly on different edges. This optional
search holds one loop's derivatives and angular controls in memory.
With --split-trim-probes, also compare the original source vertices
and the source edge midpoints as two separate sets on each loop.
Each set has one site per edge regardless of --trim-spacing. A high
vertex peak can mask a midpoint regression even if the regular grid
includes that midpoint. trimLoops[].probeChanges keeps both searches
separate from peakChange. worstTrimPeakChange covers all three sets
and all loops, with probeSet naming the attained witness (standard,
vertices or midpoints). Its upper bound may come from another set,
loop or face. These checks do not change fitting or acceptance.
Use --interior-change-atol to bound the largest signed increase in
the interior peaks at matching light angles, in rad/m and 1/m. This
works independently of the trim and absolute peak searches. At each
angle take each surface's maximum over all three probes per triangle
before subtracting. A positive lower bound in interiorPeakChange shows
a regression even if the separate all-angle maxima fell. Both winning
sites are reported. A negative upper bound certifies a decrease at
every light on these sites. The summary takes the worst per-face change.
With --dense-interior, repeat the same comparison on the two sets of
three sites from the symmetric degree-four triangle rule. Report them
separately in interiorProbeChanges. Pooling sites before subtraction
can hide an increase when another set supplies a larger peak.
worstInteriorPeakChange takes the largest signed change across all
three sets, including the original interiorPeakChange. Its probeSet
names the lower-bound witness. The upper bound can come from a different
set or face. Probe j uses row j of interiorProbeBarycentrics in source
triangle order. The extra probes affect inspection only.
With --split-interior, compare each enabled probe set separately on
triangles touching an outer or hole vertex (trimAdjacent) and all
remaining triangles (core). Each face's interiorRegionChanges omits
empty regions and uses original triangle and probe indices. The
worstInteriorRegionChange witness names its region and probeSet.
The upper bound can come from another region, set or face. Existing
whole-panel comparisons stay separate. Checked on the six reopened
Carrera faces with both losses and all three probe sets.
interiorChangeReference names the comparison fit. Variation uses jerk.
Highlight, balanced, guarded and peak use variation. Refined uses peak,
zebra uses refined, span uses zebra and all trim branches use span.
Use the same loss throughout each comparison after the shared jerk fit.
Use --trim-spacing and --zebra-rtol for independent STEP inspection.
With --zebra-rtol, also search all light angles for the largest local
direction and log-spacing rates at the same three probes per triangle.
With --trim-spacing in mm and --zebra-rtol, inspect the outer trim and
each hole separately on the reopened STEP. Split each source edge into
equal intervals no longer than the requested spacing, including each
vertex once. This uses the same probes across control net resolutions.
Loop zero is the outer boundary. Edge indices refer to the two source
vertices in traversal order and fraction runs from the first to the second.
The angular bounds do not cover the space between probes. Witness angles
are measured from the first principal axis toward the second modulo 180°.
acrossStrips and viewNormal are unit vectors in model coordinates. Triangle and probe
indices are zero-based. The summary locates the largest attained rate,
with the upper bound and four-light maximum taken across all faces.
Trim witnesses are checked against a panel with a hole and denser
edge sweeps on the six Carrera faces. Interior changes are checked on
moving peaks across a cutout panel and against the mirror law at the
winning lights on both losses of the six reopened Carrera faces.
The degree-four checks replay a spacing increase on the front roof
strip and preserve the separate door witnesses on the original sites.
The split trim check tests whether the combined guard prevents midpoint
increases missed by the regular grid and 540 lights on the door cutouts.
"""
import argparse
import json
from time import process_time
from pathlib import Path

import numpy as np

from .. import classa, fairfit, highlightfit, paneltrim, step, surfacing as S, turned
from ..highlightfit import _height_jets as _jets


_ZEBRA_RATES = (("direction", "directionRadPerM"), ("logSpacing", "logSpacingPerM"))


def _stripes(evaluate, uv, axes, span, rtol, locate):
    """Read physical height derivatives and locate each peak in model space."""
    D = evaluate.derivs(uv)
    normal = np.cross(*axes)
    jets = _jets(D, normal, span)
    angles = (np.arange(4) + .5) * np.pi/4
    rates = highlightfit.zebra_field(jets, np.hypot(*span), angles)
    result = {}
    if rtol is not None:
        peaks = highlightfit.zebra_peaks(jets, np.hypot(*span), rtol)
        for k, (name, units) in enumerate(_ZEBRA_RATES):
            r = peaks[name]
            i = r["index"]
            result[units] = dict(
                lower=1000*r["lower"], upper=1000*r["upper"],
                fourLightMax=float(1000*np.linalg.norm(rates[:, :4, k], axis=-1).max()),
                angleDeg=float(np.rad2deg(r["angle"])), **locate(i),
                acrossStrips=(np.cos(r["angle"])*axes[0] + np.sin(r["angle"])*axes[1]).tolist(),
                viewNormal=normal.tolist(), uv=uv[i].tolist(), pointMm=D[0, 0][i].tolist())
    return rates, result, jets


def _combine_peaks(groups, faces=None):
    """Use the attained witness and largest upper bound, even for signed changes."""
    result = {}
    for _, units in _ZEBRA_RATES:
        peaks = [group[units] for group in groups]
        i = max(range(len(peaks)), key=lambda j: peaks[j]["lower"])
        result[units] = dict(peaks[i], upper=max(p["upper"] for p in peaks))
        if "fourLightMax" in peaks[i]:
            result[units]["fourLightMax"] = max(p["fourLightMax"] for p in peaks)
        if faces is not None:
            result[units]["face"] = faces[i]
    return result


def _worst_probe_change(standard, extra):
    sets = dict(standard=standard, **extra)
    return _combine_peaks([{key: dict(peak, probeSet=name) for key, peak in changes.items()}
                           for name, changes in sets.items()])


def _peak_change(pair, reference, evaluate, axes, span, atol, stations):
    from ..zebradelta import zebra_change

    changes = zebra_change(*pair, np.hypot(*span), atol/1000)
    result = {}
    for name, units in _ZEBRA_RATES:
        r = changes[name]
        angle = r["angle"]
        peak = dict(lower=1000*r["lower"], upper=1000*r["upper"], angleDeg=float(np.rad2deg(angle)),
                    acrossStrips=(np.cos(angle)*axes[0] + np.sin(angle)*axes[1]).tolist(),
                    viewNormal=np.cross(*axes).tolist())
        for key, face in (("reference", reference), ("candidate", evaluate)):
            q, locate = stations(np.array([r[key+"Index"]]))
            point = face.derivs(q, order=0)[0, 0][0]
            peak[key] = dict(rate=1000*r[key], uv=q[0].tolist(), pointMm=point.tolist(), **locate(0))
        result[units] = peak
    return result


def _trim_indices(loops, panel, uv):
    yield from highlightfit._trim_indices(loops, panel.faces, uv)


def _trim_peaks(evaluate, loops, panel, uv, precision):
    """Inspect each closed outline independently of zebra probe spacing."""
    from ..panelerror import _loop_peak

    peaks = []
    for number, ids in enumerate(_trim_indices(loops, panel, uv)):
        peak = _loop_peak(evaluate, panel.vertices[ids], uv[ids], precision)
        k = peak["edge"]
        i, j = int(ids[k]), int(ids[(k+1) % len(ids)])
        point = evaluate.derivs(np.array([peak["uv"]]), order=0)[0, 0][0]
        # The bound uses local coordinates. At large world offsets the
        # published pair or its edge fraction can lose that precision.
        source = peak.pop("point")
        a, b = panel.vertices[[i, j]]
        if not (np.linalg.norm(a + peak["fraction"]*(b-a) - source) <= precision
                and abs(np.linalg.norm(point-source) - peak["lower"]) <= precision):
            raise ValueError("cannot reproduce trim peak at the requested precision")
        peak.update(loop=number, edge=[i, j], sourceMm=source, pointMm=point.tolist())
        peaks.append(peak)
    return peaks


def _worst_trim(rows, method):
    # The loop with the largest attained miss need not have the largest bound.
    peaks = [dict(p, face=row["face"]) for row in rows for p in row[method]["trimLoopPeaks"]]
    return dict(max(peaks, key=lambda p: p["lower"]), upper=max(p["upper"] for p in peaks))


def _trim_stripes(evaluate, loops, panel, uv, axes, span, spacing, rtol, *, lights=None,
                  reference=None, change_atol=None, split_trim_probes=False):
    """Sample straight UV trims by 3D source edge length, including corners."""
    # Bound each STEP derivative evaluation even for very fine spacing.
    block = max(1, S._BASIS_CACHE_MAX_ENTRY // (len(fairfit._DERIVS)*uv.itemsize))
    result = []
    for number, a in enumerate(_trim_indices(loops, panel, uv)):
        b = np.roll(a, -1)
        lengths = np.linalg.norm(panel.vertices[b] - panel.vertices[a], axis=1)
        with np.errstate(over="ignore"):
            counts = np.ceil(lengths / spacing)
            if not counts.sum() < np.iinfo(np.intp).max:
                raise ValueError("too many trim probes for this spacing")
        offsets = np.r_[0, np.cumsum(counts, dtype=np.intp)]
        total = int(offsets[-1])
        peaks = []
        if lights is not None:
            maxima = np.zeros((len(lights), len(_ZEBRA_RATES)))
        if reference is not None:
            # Maxima in different blocks can exchange the lead. Taking
            # the largest blockwise difference would overstate the rise.
            pair = np.empty((2, total, len(fairfit._DERIVS)))

        def sites(edge, t):
            i, j = a[edge], b[edge]
            q = uv[i] + t[:, None]*(uv[j] - uv[i])

            def locate(k):
                return dict(loop=number, edge=[int(i[k]), int(j[k])], fraction=float(t[k]))

            return q, locate

        def stations(station):
            # Each segment owns its first vertex. The following segment
            # contributes its last, including the wrap back to vertex zero.
            edge = np.searchsorted(offsets[1:], station, side="right")
            return sites(edge, (station - offsets[edge]) / counts[edge])

        def vertices(edge):
            return sites(edge, np.zeros(len(edge)))

        def midpoints(edge):
            return sites(edge, np.full(len(edge), .5))

        for start in range(0, total, block):
            stop = min(start + block, total)
            q, locate = stations(np.arange(start, stop))
            _, group, jets = _stripes(evaluate, q, axes, span, rtol, locate)
            if reference is not None:
                pair[0, start:stop] = _jets(reference.derivs(q), np.cross(*axes), span)
                pair[1, start:stop] = jets
            if lights is not None:
                squared, _ = highlightfit._light_maxima(jets, np.hypot(*span), lights)
                maxima = np.maximum(maxima, np.sqrt(squared))
            peaks.append(group)
        row = dict(edges=len(a), probes=total, zebraPeaks=_combine_peaks(peaks))
        if reference is not None:
            row["peakChange"] = _peak_change(pair, reference, evaluate, axes, span, change_atol, stations)
            if split_trim_probes:
                # Vertices are already present. Odd subdivision counts
                # skip the midpoint, so sample it directly on every edge.
                corners = _peak_change(pair[:, offsets[:-1]], reference, evaluate, axes, span,
                                       change_atol, vertices)
                normal = np.cross(*axes)
                mid = np.empty((2, len(a), len(fairfit._DERIVS)))
                for start in range(0, len(a), block):
                    stop = min(start + block, len(a))
                    q, _ = midpoints(np.arange(start, stop))
                    for k, face in enumerate((reference, evaluate)):
                        mid[k, start:stop] = _jets(face.derivs(q), normal, span)
                centres = _peak_change(mid, reference, evaluate, axes, span, change_atol, midpoints)
                row["probeChanges"] = dict(vertices=corners, midpoints=centres)
        if lights is not None:
            row["lightPeaks"] = {units: (1000*maxima[:, k]).tolist() for k, (_, units) in enumerate(_ZEBRA_RATES)}
        result.append(row)
    return result


def _measure(panel, surface, path, rim=None, triangle_precision=None, zebra_rtol=None, trim_spacing=None,
             *, match_lights=False, sweep_lights=False, reference=None, change_atol=None,
             interior=None, method=None, split_trim_probes=False):
    face, loops = S._trim_panel_with_loops(surface, panel.faces)
    saved = step.write_step(face, str(path), pcurves=True, decimals=None, verify=True, keep_readback=True)
    if not saved["readBackValid"]:
        raise ValueError(f"invalid STEP on readback: {path}")
    face, = classa._topology(saved["readBackShape"])[0]
    grade = turned.grade(face, "A")
    uv = surface.sample_uv[panel.faces]
    # The 3-point degree-two triangle rule, disjoint from training centroids.
    test = ((uv.sum(1, keepdims=True) + 3*uv)/6).reshape(-1, 2)
    evaluate = classa._face_eval(face)
    P = panel.vertices
    axes = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][:2]
    span = np.ptp(P @ axes.T, axis=0)
    rates, peaks, jets = _stripes(evaluate, test, axes, span, zebra_rtol, _interior_site)
    squared = (rates**2).sum(axis=-1).mean(axis=1).reshape(len(uv), 3, 2).mean(axis=1)
    direction, spacing = np.sqrt(np.average(squared, axis=0, weights=panel.area_faces))
    centres = evaluate.derivs(uv.mean(1), order=0)[0, 0]
    error = np.linalg.norm(centres - panel.triangles_center, axis=1)
    result = dict(grade=grade["class"], vertexRmsMm=surface.fit["rmsDeviation"],
                  vertexMaxMm=surface.fit["maxDeviation"],
                  centreRmsMm=float(np.sqrt(np.average(error**2, weights=panel.area_faces))),
                  centreMaxMm=float(error.max()), directionRadPerM=float(1000*direction),
                  logSpacingPerM=float(1000*spacing))
    if interior is not None:
        result.update(interior.compare(method, evaluate, jets, test, axes, span, uv))
    if rim is not None:
        edges, lengths = rim
        mids = evaluate.derivs(surface.sample_uv[edges].mean(1), order=0)[0, 0]
        distance = np.linalg.norm(mids - P[edges].mean(1), axis=1)
        i, j = edges.T
        q = surface.sample_uv
        edge, t, w = highlightfit._edge_rule(q[i], q[j], surface.poles.shape[:2])
        i, j = edges[edge].T
        xyz = evaluate.derivs(q[i] + t[:, None]*(q[j]-q[i]), order=0)[0, 0]
        delta = xyz - (P[i] + t[:, None]*(P[j]-P[i]))
        integral = np.average(np.sum(delta**2, axis=1), weights=lengths[edge]*w)
        result.update(trimRmsMm=float(np.sqrt(np.average(distance**2, weights=lengths))),
                      trimIntegratedRmsMm=float(np.sqrt(integral)),
                      trimMaxMm=float(distance.max()))
    if triangle_precision is not None:
        from ..panelerror import _triangle_peak
        result["trianglePeak"] = _triangle_peak(evaluate, P, panel.faces, surface.sample_uv, triangle_precision)
        result["trimLoopPeaks"] = _trim_peaks(evaluate, loops, panel, surface.sample_uv, triangle_precision)
    if zebra_rtol is not None:
        result["zebraPeaks"] = peaks
        if trim_spacing is not None:
            lights = highlightfit._trim_angles(sweep_lights)
            trims = _trim_stripes(evaluate, loops, panel, surface.sample_uv, axes, span, trim_spacing, zebra_rtol,
                                  lights=lights if match_lights else None, reference=reference,
                                  change_atol=change_atol, split_trim_probes=split_trim_probes)
            result["trimLoops"] = trims
            result["trimZebraPeaks"] = _combine_peaks([loop["zebraPeaks"] for loop in trims])
            if split_trim_probes and reference is not None:
                result["worstTrimPeakChange"] = _combine_peaks([
                    _worst_probe_change(loop["peakChange"], loop["probeChanges"]) for loop in trims])
    return result


_TRIM_LIGHTS = {
    "span": (False, False),
    "trim": (False, False),
    "matched": (True, False),
    "interior": (True, False),
    "combined": (True, "continuous"),
    "swept": (True, True),
    "thirds": (True, "thirds"),
    "continuous": (True, "continuous"),
}


def _interior_site(i):
    triangle, probe = divmod(int(i), 3)
    return dict(triangle=triangle, probe=probe)


def _interior_reference(method):
    # All trim variants start from the same span, even when exported
    # after one another. Both losses start at the same scattered fit.
    name, sep, loss = method.partition("-")
    if name == "jerk":
        return None
    if name == "variation":
        return "jerk"
    if name in _TRIM_LIGHTS and name != "span":
        base = "span"
    else:
        base = {"refined": "peak", "zebra": "refined", "span": "zebra"}.get(name, "variation")
    return base + sep + loss


# Each orbit of Dunavant's six-point degree-four triangle rule has
# barycentric weights (1-2a, a, a) and their two cyclic permutations.
# We compare maxima, so quadrature weights do not enter the search.
_INTERIOR_ORBITS = {"nearEdge": .445948490915965, "nearVertex": .091576213509771}


def _worst_interior_change(row):
    return _worst_probe_change(row["interiorPeakChange"], row["interiorProbeChanges"])


def _interior_regions(panel):
    boundary = panel.edges_unique[np.bincount(panel.edges_unique_inverse) == 1]
    adjacent = np.isin(panel.faces, boundary).any(axis=1)
    # Every inspection rule stores three sites per source triangle.
    return {name: np.flatnonzero(mask.repeat(3))
            for name, mask in (("core", ~adjacent), ("trimAdjacent", adjacent)) if mask.any()}


class _InteriorChanges:
    """Reuse one panel's STEP derivatives through each reference's last use."""

    def __init__(self, methods, atol, *, dense=False, regions=None):
        self.dense = dense
        self.regions = regions
        self.atol = atol
        self.last = {_interior_reference(m): m for m in methods}
        self.saved = {}
        self.test = None

    def compare(self, method, evaluate, jets, test, axes, span, corners):
        sites = {"standard": test}
        if self.dense:
            total = corners.sum(axis=1, keepdims=True)
            for name, a in _INTERIOR_ORBITS.items():
                sites[name] = (a*total + (1-3*a)*corners).reshape(-1, 2)
        if self.test is None:
            self.test = sites
        elif any(not np.array_equal(q, self.test[name]) for name, q in sites.items()):
            raise ValueError("interior changes require the same projected triangle probes")
        fields = {"standard": jets}
        if self.dense:
            normal = np.cross(*axes)
            for name in _INTERIOR_ORBITS:
                fields[name] = _jets(evaluate.derivs(sites[name]), normal, span)
        if method in self.last:
            self.saved[method] = evaluate, fields
        base = _interior_reference(method)
        if base is None:
            return {}
        reference, before = self.saved[base]
        if method == self.last[base]:
            del self.saved[base]

        def compare_set(name, subset=None):
            def stations(indices):
                if subset is not None:
                    indices = subset[indices]
                return sites[name][indices], lambda k: _interior_site(indices[k])

            pair = before[name], fields[name]
            if subset is not None:
                pair = tuple(jets[subset] for jets in pair)
            return _peak_change(pair, reference, evaluate, axes, span, self.atol, stations)

        result = dict(interiorChangeReference=base, interiorPeakChange=compare_set("standard"))
        if self.dense:
            result["interiorProbeChanges"] = {name: compare_set(name) for name in _INTERIOR_ORBITS}
            result["worstInteriorPeakChange"] = _worst_interior_change(result)
        if self.regions:
            regions = {region: {name: compare_set(name, subset) for name in sites}
                       for region, subset in self.regions.items()}
            result["interiorRegionChanges"] = regions
            result["worstInteriorRegionChange"] = _combine_peaks([
                {key: dict(peak, region=region, probeSet=name) for key, peak in changes.items()}
                for region, groups in regions.items() for name, changes in groups.items()])
        return result


def _trim_mode(name, rounds):
    return highlightfit._TrimMode(0 if name == "span" else rounds, *_TRIM_LIGHTS[name],
                                  protect_interior=name in ("interior", "combined"))


def _fit(panel, method, band, triangle_precision=None, light_rounds=0, trim_rounds=0, *,
         protect_trims=False, protect_stripes=False):
    if method == "jerk":
        return S.fit_scattered_panel(panel.vertices, band)
    energy, _, loss = method.partition("-")
    span = energy in _TRIM_LIGHTS
    mode = _trim_mode(energy, trim_rounds) if span else highlightfit._TrimMode(0, False, False)
    zebra = energy == "zebra" or span
    refine = light_rounds if energy == "refined" or zebra else 0
    if energy in ("peak", "refined") or zebra:
        energy = "guarded"
    else:
        triangle_precision = None
    return highlightfit.fit_panel(panel.vertices, panel.faces, band, energy=energy,
                                  loss=loss or "quadratic", triangle_precision=triangle_precision,
                                  light_rounds=refine, zebra_refine=zebra, span_refine=span,
                                  trim_rounds=mode.rounds, match_lights=mode.match_lights,
                                  sweep_lights=mode.sweep_lights, protect_interior=mode.protect_interior,
                                  protect_trims=protect_trims and triangle_precision is not None,
                                  protect_stripes=protect_stripes and triangle_precision is not None)


def _export_fits(panel, methods, band, triangle_precision, light_rounds, trim_rounds, *,
                 protect_trims, protect_stripes=False):
    """Share the span solve within each loss, preserving STEP export order."""
    methods = tuple(methods)
    pending = {}
    for method in methods:
        name, _, loss = method.partition("-")
        if not trim_rounds or name not in _TRIM_LIGHTS:
            yield method, _fit(panel, method, band, triangle_precision, light_rounds, trim_rounds,
                               protect_trims=protect_trims, protect_stripes=protect_stripes)
            continue
        if method not in pending:
            group = [m for m in methods if m.partition("-")[0] in _TRIM_LIGHTS and m.partition("-")[2] == loss]
            modes = [_trim_mode(m.partition("-")[0], trim_rounds) for m in group]
            fits = highlightfit._panel_fits(
                panel.vertices, panel.faces, band, energy="guarded", loss=loss or "quadratic",
                triangle_precision=triangle_precision, light_rounds=light_rounds, zebra_refine=True,
                span_refine=True, protect_trims=protect_trims, protect_stripes=protect_stripes, trim_modes=modes)
            pending.update(zip(group, fits))
        yield method, pending.pop(method)


def benchmark(source, out, band=.5, repeats=0, *, balanced=False, cubic=False, guarded=False,
              triangle_precision=None, light_rounds=0, zebra_rtol=None, zebra_refine=False, span_refine=False,
              trim_spacing=None, trim_rounds=0, match_lights=False, sweep_lights=False, trim_change_atol=None,
              protect_trims=False, protect_stripes=False, interior_change_atol=None, protect_interior=False,
              dense_interior=False, combined_guards=False, split_trim_probes=False, split_interior=False):
    import trimesh

    highlightfit._check_light_rounds(light_rounds, triangle_precision, zebra_refine, span_refine,
                                     trim_rounds, match_lights, sweep_lights, protect_trims, protect_stripes,
                                     protect_interior)
    if not isinstance(combined_guards, (bool, np.bool_)) or (combined_guards and not match_lights):
        raise ValueError("combined_guards must be a boolean and requires match_lights when enabled")
    if not isinstance(dense_interior, (bool, np.bool_)) or (dense_interior and interior_change_atol is None):
        raise ValueError("dense_interior must be a boolean and requires interior_change_atol when enabled")
    if not isinstance(split_interior, (bool, np.bool_)) or (split_interior and interior_change_atol is None):
        raise ValueError("split_interior must be a boolean and requires interior_change_atol when enabled")
    if not isinstance(split_trim_probes, (bool, np.bool_)) or (split_trim_probes and trim_change_atol is None):
        raise ValueError("split_trim_probes must be a boolean and requires trim_change_atol when enabled")
    if zebra_rtol is not None and not 0 < zebra_rtol < 1:
        raise ValueError("expected 0 < zebra_rtol < 1")
    if trim_spacing is not None:
        if zebra_rtol is None or not np.isfinite(trim_spacing) or trim_spacing <= 0:
            raise ValueError("trim spacing needs a positive finite distance in mm and zebra_rtol")
    if interior_change_atol is not None:
        if (isinstance(interior_change_atol, (bool, np.bool_)) or not np.isfinite(interior_change_atol)
                or interior_change_atol <= 0):
            raise ValueError("interior change needs a positive finite tolerance")
    if trim_change_atol is not None:
        if not trim_rounds or trim_spacing is None or not np.isfinite(trim_change_atol) or trim_change_atol <= 0:
            raise ValueError("trim change needs trim rounds, trim spacing and a positive finite tolerance")
    if triangle_precision is not None:
        if not np.isfinite(triangle_precision) or triangle_precision <= 0:
            raise ValueError("expected positive finite triangle precision in mm")
        guarded = True
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scene = trimesh.load_scene(source, process=False, skip_materials=True)
    transform, key = scene.graph["boot.008_0"]
    mesh = scene.geometry[key].copy().apply_transform(transform).apply_scale(1000)
    panels = list(paneltrim.panel_regions(mesh, min_area=100_000))
    if len(panels) != 6:
        raise ValueError(f"expected six primary Porsche paint faces, got {len(panels)}")
    methods = ("jerk", "variation", "highlight")
    if balanced:
        methods += ("balanced",)
    if guarded:
        methods += ("guarded",)
    if triangle_precision is not None:
        methods += ("peak",)
    if light_rounds:
        methods += ("refined",)
    if zebra_refine:
        methods += ("zebra",)
    if span_refine:
        methods += ("span",)
    if trim_rounds:
        methods += ("trim",)
    if match_lights:
        methods += ("matched",)
    if protect_interior:
        methods += ("interior",)
    if sweep_lights:
        methods += ("swept",)
        if sweep_lights in ("thirds", "continuous"):
            methods += ("thirds",)
        if sweep_lights == "continuous":
            methods += ("continuous",)
    if combined_guards:
        methods += ("combined",)
    if cubic:
        methods += tuple(m + "-cubic" for m in methods if m != "jerk")
    if repeats:
        # Warm all methods, rotate execution order and exclude STEP I/O.
        times = {m: [] for m in methods}
        for trial in range(-1, repeats):
            start = trial % len(methods)
            for method in methods[start:] + methods[:start]:
                t = process_time()
                for panel in panels:
                    _fit(panel, method, band, triangle_precision, light_rounds, trim_rounds,
                         protect_trims=protect_trims, protect_stripes=protect_stripes)
                if trial >= 0:
                    times[method].append(process_time() - t)
        (out / "fit-times.json").write_text(json.dumps(times, indent=2) + "\n")
    rows = []
    for i, panel in enumerate(panels):
        row = dict(face=i+1, areaMm2=float(panel.area), centreMm=panel.centroid.tolist())
        rim = None
        if guarded:
            boundary = np.bincount(panel.edges_unique_inverse) == 1
            rim = panel.edges_unique[boundary], panel.edges_unique_length[boundary]
            row["trimLengthMm"] = float(rim[1].sum())
        interior = None
        if interior_change_atol is not None:
            regions = _interior_regions(panel) if split_interior else None
            interior = _InteriorChanges(methods, interior_change_atol, dense=dense_interior, regions=regions)
        for method, fit in _export_fits(panel, methods, band, triangle_precision, light_rounds, trim_rounds,
                                        protect_trims=protect_trims, protect_stripes=protect_stripes):
            reference = None
            if trim_change_atol is not None and "trimPeakTrailMm" in fit.fit:
                base = _interior_reference(method)
                if interior is not None:
                    # The interior sweep already holds this span's STEP readback.
                    reference, _ = interior.saved[base]
                else:
                    shape = step.read_step(str(out / f"{i+1:02}-{base}.step"))
                    face, = classa._topology(shape)[0]
                    reference = classa._face_eval(face)
            row[method] = _measure(panel, fit, out / f"{i+1:02}-{method}.step", rim,
                                   triangle_precision, zebra_rtol, trim_spacing, match_lights=match_lights,
                                   sweep_lights=sweep_lights, reference=reference, change_atol=trim_change_atol,
                                   interior=interior, method=method, split_trim_probes=split_trim_probes)
            if reference is not None:
                row[method]["trimChangeReference"] = base
            if "trimLimitsMm" in fit.fit:
                row[method].update(trimLimitsMm=fit.fit["trimLimitsMm"],
                                   trimReferenceKept=fit.fit["trimReferenceKept"])
            if "lightTrail" in fit.fit:
                row[method]["lightTrail"] = fit.fit["lightTrail"]
            if "zebraAccepted" in fit.fit:
                row[method]["zebraAccepted"] = fit.fit["zebraAccepted"]
            if "spanAccepted" in fit.fit:
                row[method].update(spanAccepted=fit.fit["spanAccepted"], poles=fit.fit["poles"])
            if "trimPeakTrailMm" in fit.fit:
                row[method]["trimPeakTrailMm"] = fit.fit["trimPeakTrailMm"]
        rows.append(row)
    area = [row["areaMm2"] for row in rows]
    summary = {}
    for method in methods:
        values = [row[method] for row in rows]
        summary[method] = {k: float(np.sqrt(np.average([v[k]**2 for v in values], weights=area)))
                           for k in ("directionRadPerM", "logSpacingPerM", "centreRmsMm")}
        summary[method].update(maxVertexMm=max(v["vertexMaxMm"] for v in values),
                               maxCentreMm=max(v["centreMaxMm"] for v in values),
                               grades=[v["grade"] for v in values])
        if guarded:
            lengths = [row["trimLengthMm"] for row in rows]
            for k in ("trimRmsMm", "trimIntegratedRmsMm"):
                summary[method][k] = float(np.sqrt(np.average([v[k]**2 for v in values], weights=lengths)))
            summary[method]["maxTrimMm"] = max(v["trimMaxMm"] for v in values)
        if triangle_precision is not None:
            summary[method]["trimPeak"] = _worst_trim(rows, method)
            summary[method]["maxTriangleMm"] = max(v["trianglePeak"]["upper"] for v in values)
        faces = [row["face"] for row in rows]
        if "worstTrimPeakChange" in values[0]:
            summary[method]["trimChangeReference"] = values[0]["trimChangeReference"]
            summary[method]["worstTrimPeakChange"] = _combine_peaks([v["worstTrimPeakChange"] for v in values], faces)
        if "interiorPeakChange" in values[0]:
            summary[method]["interiorChangeReference"] = values[0]["interiorChangeReference"]
            summary[method]["interiorPeakChange"] = _combine_peaks([v["interiorPeakChange"] for v in values], faces)
            if dense_interior:
                summary[method]["interiorProbeChanges"] = {
                    name: _combine_peaks([v["interiorProbeChanges"][name] for v in values], faces)
                    for name in _INTERIOR_ORBITS}
                summary[method]["worstInteriorPeakChange"] = _worst_interior_change(summary[method])
            if split_interior:
                summary[method]["worstInteriorRegionChange"] = _combine_peaks(
                    [v["worstInteriorRegionChange"] for v in values], faces)
        if zebra_rtol is not None:
            summary[method]["zebraPeaks"] = _combine_peaks([v["zebraPeaks"] for v in values], faces)
            if trim_spacing is not None:
                summary[method]["trimZebraPeaks"] = _combine_peaks([v["trimZebraPeaks"] for v in values], faces)
    report = dict(bandMm=band, testAnglesDeg=[22.5, 67.5, 112.5, 157.5], faces=rows, summary=summary)
    if triangle_precision is not None:
        report["trianglePrecisionMm"] = triangle_precision
    if protect_trims:
        report["protectTrims"] = True
    if protect_stripes:
        report["protectStripes"] = True
    if light_rounds:
        report["lightRounds"] = int(light_rounds)
    if zebra_rtol is not None:
        report["zebraRtol"] = float(zebra_rtol)
    if trim_spacing is not None:
        report["trimSpacingMm"] = float(trim_spacing)
    if trim_rounds:
        report["trimRounds"] = int(trim_rounds)
    if interior_change_atol is not None:
        report["interiorChangeAtolPerM"] = float(interior_change_atol)
    if dense_interior:
        report["interiorProbeBarycentrics"] = {
            name: (a + (1-3*a)*np.eye(3)).tolist()
            for name, a in dict(standard=1/6, **_INTERIOR_ORBITS).items()}
    if trim_change_atol is not None:
        report["trimChangeAtolPerM"] = float(trim_change_atol)
    if split_trim_probes:
        report["splitTrimProbes"] = True
    if split_interior:
        report["splitInterior"] = True
    if match_lights:
        lights = highlightfit._trim_angles(sweep_lights)
        report["matchedAnglesDeg"] = np.rad2deg(lights).tolist()
    (out / "highlight.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb")
    parser.add_argument("out", type=Path)
    parser.add_argument("--band", type=float, default=.5)
    parser.add_argument("--repeats", type=int, default=0, help="warm CPU timings per method")
    parser.add_argument("--balanced", action="store_true", help="include the peak-preserving angular pass")
    parser.add_argument("--cubic", action="store_true", help="also compare cubic out-of-band penalties")
    parser.add_argument("--guarded", action="store_true", help="also protect triangle centres and trim midpoints")
    parser.add_argument("--triangle-precision", type=float,
                        help="compare whole-triangle fits and bound trim errors at this precision in mm")
    parser.add_argument("--protect-trims", action="store_true",
                        help="limit each loop's peak to the variation fit (requires --triangle-precision)")
    parser.add_argument("--protect-stripes", action="store_true",
                        help="limit both all-angle stripe peaks on each sampled trim (requires --triangle-precision)")
    parser.add_argument("--light-rounds", type=int, default=0,
                        help="extra twelve-light steps for the refined peak fit (requires --triangle-precision)")
    parser.add_argument("--zebra-rtol", type=float,
                        help="bound local peaks across all light angles at fixed STEP probes to this relative tolerance")
    parser.add_argument("--trim-spacing", type=float,
                        help="maximum distance in mm between source trim probes (requires --zebra-rtol)")
    parser.add_argument("--zebra-refine", action="store_true",
                        help="try a guarded all-angle peak correction after --light-rounds")
    parser.add_argument("--span-refine", action="store_true",
                        help="try one more guarded correction on bisected spans after --zebra-refine")
    parser.add_argument("--trim-rounds", type=int, default=0,
                        help="extra steps guarding each trim loop after --span-refine")
    parser.add_argument("--interior-change-atol", type=float,
                        help="bound matching-light interior peak increases in rad/m and 1/m between fits")
    parser.add_argument("--dense-interior", action="store_true",
                        help="compare two extra sets of STEP probes separately (requires --interior-change-atol)")
    parser.add_argument("--split-interior", action="store_true",
                        help="separate triangles touching trims from the rest (requires --interior-change-atol)")
    parser.add_argument("--trim-change-atol", type=float,
                        help="bound matched-angle peak increases over span in rad/m and 1/m on each trim")
    parser.add_argument("--split-trim-probes", action="store_true",
                        help="check vertices and edge midpoints separately (requires --trim-change-atol)")
    parser.add_argument("--match-lights", action="store_true",
                        help="also protect individual light peaks on each loop during --trim-rounds")
    parser.add_argument("--protect-interior", action="store_true",
                        help="also guard interior peaks at every light during trim steps (requires --match-lights)")
    parser.add_argument("--combined-guards", action="store_true",
                        help="also fit with continuous trim and interior guards (requires --match-lights)")
    sweep = parser.add_mutually_exclusive_group()
    sweep.add_argument("--sweep-lights", action="store_true",
                       help="also compare one-degree trim protection (requires --match-lights)")
    sweep.add_argument("--sweep-thirds", dest="sweep_lights", action="store_const", const="thirds",
                       help="compare one-degree and one-third-degree trim protection (requires --match-lights)")
    sweep.add_argument("--sweep-continuous", dest="sweep_lights", action="store_const", const="continuous",
                       help="also protect matched trim peaks at every light angle (requires --match-lights)")
    args = parser.parse_args()
    if args.repeats < 0:
        parser.error("repeats must be nonnegative")
    report = benchmark(args.glb, args.out, args.band, args.repeats, balanced=args.balanced,
                       cubic=args.cubic, guarded=args.guarded, triangle_precision=args.triangle_precision,
                       light_rounds=args.light_rounds, zebra_rtol=args.zebra_rtol, zebra_refine=args.zebra_refine,
                       span_refine=args.span_refine, trim_spacing=args.trim_spacing, trim_rounds=args.trim_rounds,
                       match_lights=args.match_lights, sweep_lights=args.sweep_lights,
                       trim_change_atol=args.trim_change_atol, protect_trims=args.protect_trims,
                       protect_stripes=args.protect_stripes, interior_change_atol=args.interior_change_atol,
                       protect_interior=args.protect_interior, dense_interior=args.dense_interior,
                       combined_guards=args.combined_guards, split_trim_probes=args.split_trim_probes,
                       split_interior=args.split_interior)
    print(json.dumps(report["summary"], indent=2))
