# Name a face, not an index

A B-rep face index changes whenever the drawing is edited, and a box round
a feature is a guess about where it is. A `faces` shape names the faces of a
CAD solid by what they are, and is a region anywhere a shape is taken: a
load's patch, a support, an assert's `near` window.

```
loadpath faces cad.py:port                          # every face, with its stable name
loadpath faces cad.py:port --select "hole r<3 axis:z"
```

```json
{"type": "faces", "path": "cad.py:port", "select": "plane top largest", "pad": 0.3, "rim": true}
```

`pad` is the mm each side of the faces the region reaches (required: how
thick a window must be depends on the grid it is read on). `rim` takes the
edges round the selected faces instead of their surface, for a mouth's lip.
The window is a region to read and load through, not a solid: it cannot be cut
or added. It needs a kernel solid (STEP, build123d, CadQuery), not a bare mesh.

## Selector tokens

A string of tokens is ANDed; a list of strings is a union. A selector that
matches nothing is an error that lists the names the solid does have.

| Token | Picks |
|---|---|
| `plane cylinder cone sphere torus bspline` | the kernel's surface type; `curved` is any but plane |
| `hole`, `boss` | a cylinder with the material outside its axis (concave), or inside (convex) |
| `top bottom left right front back`, `+x -z`... | outward normal that way (CAD convention: +z top, +x right, -y front) |
| `axis:z` | a cylinder or cone about that axis |
| `r<3`, `r>=1.5`, `r=2.5` | the surface's radius (`=` within the solid's tessellation tolerance) |
| `area>20` | face area, mm2 |
| `max:z`, `min:x` | of those left, the ones whose centre is highest / lowest along the axis |
| `largest`, `smallest` | of those left, by area |
| `name:top-2`, `index:7` | a stable name, or the kernel's own index |

Names: planes by how they face (`top` is the outermost one, `top-2` the
next in), curved faces by role and position (`hole-1` is lowest in z, then y,
then x). They survive an edit that leaves the face where it was; the kernel's
index does not.

## Names that survive a rebuild

`loadpath run --step` also writes `<part>.faces.json` and puts the same names in the STEP file's faces
(`preserve/<id>`, `keepOut/<id>`, `keepOut/<id>[1]` for the second shape of a union, `envelope:top`..., `near/<id>` for
the organic remainder). `loadpath faces-diff A.faces.json
B.faces.json` lists what moved, resized, went or is new between two parts; `rebuild.json` carries it as `faces`.
`loadpath explain OLD_OUT NEW_OUT` says why each feature changed ([REBUILD.md](REBUILD.md) 4.3).
Code: `loadpath/facenames.py`, test `tests/test_facenames.py`.

## What this borrows

The idea of selecting by meaning rather than index comes from agent mesh
modelers such as [forma](https://github.com/wrong-nebula/forma) (named
selectors). The implementation here is its own and reads the CAD kernel's
surfaces; no code was taken.

Code: `loadpath/select.py`; the shape in `loadpath/shapes.py`; the test is
`tests/test_select.py`.
