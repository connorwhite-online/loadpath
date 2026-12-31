"""What an agent arm is told, kept here so a run can be repeated word for word.

Both agent arms get the same facts: every number the validator holds a part to is in the text (the first version of
this benchmark, evals/survive round 3, found that leaving out the layer-bond strength decided a comparison).
"""
from __future__ import annotations

import json

TOOLS = {
    "cad-agent": (
        "Use plain CAD and engineering: python with build123d, numpy, scipy, trimesh and any open-source package you can "
        "pip install (scikit-fem, gmsh and so on) for your own strength checks, plus hand calculations. Do not use or "
        "install loadpath, and do not look in any loadpath checkout."),
    "loadpath-agent": "You have loadpath for this: its MCP tools (server `loadpath`) and the `loadpath` command line.",
}
SOURCE = {"cad-agent": "cad.py", "loadpath-agent": "study.json"}
DELIVER = """When you are done, leave in the current folder:
  part.stl   the part to make, one solid, in millimetres, in the axes used here
  {source}   the source that regenerates it (a later change starts from this file)
  notes.md   two or three lines: mass, safety factor, assumptions
"""
RULES = """Work it through on your own; nobody will answer questions. This machine is shared: run one heavy job at a time.
Do not read loadpath/evals (that is the answer key). Someone else checks the part against the requirements below."""

BASE = """Make this part lighter without breaking it. original.stl in this folder is the part as its designer drew it.

{facts}

{tools}
{deliver}{rules}
"""
CHANGE = """Earlier you made this part for me; your files (part.stl, {source}, notes.md) are in this folder, and original.stl is
the part as its designer drew it. Now a requirement changes:

{change}

The requirements after the change (envelope.stl is the new envelope):

{facts}

Update the part, starting from your {source}.

{tools}
{deliver}{rules}
"""


def _facts(study, material):
    keep = {k: study[k] for k in ("preserve", "keepOut", "supports", "loadCases") if k in study}
    bond = f", {material.strength_z:g} MPa across layers" if material.strength_z else ""
    return (f"- Stay inside the envelope mesh, in one solid piece, as light as you can.\n"
            f"- Safety factor {study['goal'].get('safetyFactor', 2.0):g} on strength in every load case.\n"
            f"- Material {material.name}: E {material.E:g} MPa, Poisson {material.nu:g}, strength {material.strength:g} MPa "
            f"in the layer plane{bond}, {material.density:g} g/cm3. Process: {study.get('process', 'any')}.\n"
            "- `preserve` shapes are solid and must stay exactly; `keepOut` shapes must stay empty; a load or support on "
            "a keepOut acts on the material round it. Millimetres and newtons (moments N.mm). Mesh paths are files here:\n"
            + json.dumps(keep, indent=1))


def baseline(arm, study, material):
    return BASE.format(facts=_facts(study, material), tools=TOOLS[arm], rules=RULES,
                       deliver=DELIVER.format(source=SOURCE[arm]))


def change(arm, study, material, text):
    return CHANGE.format(facts=_facts(study, material), tools=TOOLS[arm], rules=RULES, change=text, source=SOURCE[arm],
                         deliver=DELIVER.format(source=SOURCE[arm]))
