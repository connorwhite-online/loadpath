"""What the designer drew, checked on the delivered part.

loadpath only adds material inside a fixed exterior: it never edits the
exterior and never removes what is preserved. Two readings say whether a
delivered mesh kept that promise:

- `exterior`: the part against the design space's own surface (a mesh
  exterior), nothing proud and all of it still there bar the skin's
  declared openings (enclosure.exterior_check). A clearance keep-out that
  crossed the skin cut a hole the designer never drew: the touch
  microphone's USB-C plug path left a square 12 x 6 mm hole where round
  17 has a 9.4 x 3.8 mm stadium with a rounded mouth.
- `drawn`: per preserved region, the share of it (less the keep-outs that
  cut it, spec.cuts_of) missing from the part. The same part's board clear zone
  had taken 91% of its rails, with their stops, lips and crush ribs.
- its `features`: the outline of every opening and bore against the one
  drawn (featureshape.py): a square hole where a USB-C slot belongs lacks
  under 2% of the skin.

Both are cheap (a few seconds) and run on every switch and feel part;
evals fail a case whose part does not keep them.
"""
from __future__ import annotations


MISSING_SHARE = 0.02     # a preserved region may lack this share of itself (mesh tolerance)


def drawn_check(study, mesh) -> dict:
    """{"regions": [{id, volume, missing, missingShare, ok}], "features": [featureshape's reading of each opening and bore], "ok"}."""
    from .shapes import manifold_from_trimesh
    from .verify import _preserve_missing, drawn_kept, edge_break

    part = manifold_from_trimesh(mesh)
    rows, kept = [], {}
    for r in study.preserve:
        try:
            # less the keep-outs that cut it (a bore; for all but the skin,
            # a part's way in)
            p = drawn_kept(study, [r])
        except Exception as exc:  # noqa: BLE001 - a shape with no exact solid is not checked
            rows.append({"id": r.id, "error": f"{type(exc).__name__}: {exc}"})
            continue
        v = float(p.volume())
        if v <= 1e-6:
            continue
        kept[r.id] = p
        miss = float(_preserve_missing(p, part, mesh, broken=edge_break(study)))
        share = miss / v
        rows.append({"id": r.id, "volume": round(v, 3), "missing": round(miss, 3),
                     "missingShare": round(share, 4), "ok": bool(share <= MISSING_SHARE)})
    from .featureshape import of_study
    import manifold3d as m3d

    def joined(ids):
        return m3d.Manifold.batch_boolean([kept[i] for i in ids], m3d.OpType.Add) if ids else None
    shapes = of_study(study, part, joined(list(kept)), joined([i for i in kept if i != "skin"]))
    return {"regions": rows, "features": shapes, "ok": all(r.get("ok", True) is not False for r in rows + shapes)}


def exterior_report(study, mesh) -> dict | None:
    """The part against a mesh design space's surface, bar the skin's
    openings; None when the design space is not one mesh or there is no
    skin (a part designed to be cut away anywhere has no exterior to keep)."""
    from .enclosure import exterior_check
    from .shapes import MeshShape
    from .spec import skin_openings
    if len(study.design_space) != 1 or not isinstance(study.design_space[0], MeshShape):
        return None
    sk = study.raw.get("skin")
    if not sk or sk == "solid" or (isinstance(sk, dict) and sk.get("open")):
        return None
    base = getattr(study, "base_dir", None)
    # the cuts the openings made (a box round a drawn port opens the port only)
    openings = skin_openings(sk.get("openings") or [], study.design_space[0], base) if isinstance(sk, dict) \
        else []
    drawn = [r.shape for r in study.preserve if r.id != "skin"]
    out = exterior_check(mesh, study.design_space[0], openings=openings, drawn=drawn)
    if not out["untouched"]:
        out["why"] = ("the part is missing some of the exterior (a keep-out crossing the skin where it has no "
                      "opening?)" if out["coverage"] < 0.999 else "the part stands proud of the exterior")
    return out


def drawn_failures(report: dict) -> list[str]:
    """What a verify report's drawn and exterior readings fail on, as
    sentences (empty: kept). A region fails when it lacks more than
    MISSING_SHARE of itself and more than 1 mm^3 (the volume verify has
    always held preserveMissing to: under it is mesh tolerance)."""
    out = []
    for g in (report.get("drawn") or {}).get("regions") or []:
        if g.get("ok") is False and (g.get("missing") or 0.0) > 1.0:
            out.append(f"preserved region {g['id']!r} lost {100 * g['missingShare']:.0f}% of itself "
                       f"({g['missing']:.1f} mm^3): what is drawn must arrive as drawn")
    from .featureshape import said
    for g in (report.get("drawn") or {}).get("features") or []:
        if g.get("ok") is False and g.get("kind") == "behind":
            out.append(f"{g['id']!r} is covered from behind: {said(g)}")
        elif g.get("ok") is False:
            out.append(f"{g['id']!r} did not keep its shape: {said(g)} (limit {g['limit']:.2f} mm)")
    ext = report.get("exterior")
    if ext and ext.get("untouched") is False:
        out.append(f"the exterior was changed: {ext.get('why') or 'see exterior'} (coverage "
                   f"{ext.get('coverage')}, {ext.get('maxProud')} mm proud)")
    return out
