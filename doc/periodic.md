# Periodic boundaries and walls

Any epithelium can be made periodic along some axes, and closed by flat walls
along others, without a dedicated geometry class: every geometry, model and
solver works with them.

## Settings

```python
sheet.settings["boundaries"] = {"x": [0, Lx]}  # periodic axes
sheet.settings["walls"] = {"y": [0, Ly]}       # flat walls
sheet.vert_df["wall_y"]  # -1 on the low wall, +1 on the high wall, 0 elsewhere
```

An axis is either periodic or walled, not both.

- **Periodic axes.** The vertices are kept wrapped in the box. At each
  geometry update, the edge columns (`sx`, `tx`, `fx`, `cx`...) are written in
  a frame unwrapped around each cell (each face for a sheet), so areas,
  volumes and their gradients are those of the unwrapped cells. Each cell
  must lie within half a period of its center.
- **Walls.** Wall vertices are snapped on their wall by the geometry update,
  and the models (all `model_factory` models) set the wall-normal component of
  their gradient to zero, so they slide along the wall. This is the strip
  geometry of Yamamoto, Hiraiwa & Shibata (2020), *Phys. Rev. Research* 2,
  043326. A higher wall friction is per-vertex data:
  `sheet.vert_df.loc[sheet.vert_df["wall_y"] != 0, "viscosity"] = 100`.

`tyssue.geometry.periodic.mark_walls(eptm, {"y": [0, Ly]})` sets the wall
flags of a tissue built otherwise from the vertex positions.

## Creating periodic tissues

```python
from tyssue import Sheet, Monolayer, Epithelium, config
from tyssue.generation import from_periodic_voronoi, periodic_cylinder

# 2D and 2.5D sheets: periodic along x, y or both; walls along the other axis
strip = Sheet.planar_sheet_2d("strip", 10, 6, 1.0, 3**0.5 / 2, periodic="x")
torus = Sheet.planar_sheet_3d("flat", 8, 8, 1.0, 3**0.5 / 2, periodic="xy")

# monolayers inherit the box and walls of their apical sheet
mono = Monolayer.from_flat_sheet("mono", torus, config.geometry.bulk_spec())

# bulk tissues, from any points: 1, 2 or 3 periodic axes, walls along the others
datasets, specs = from_periodic_voronoi(
    points, {"x": [0, 4], "y": [0, 4], "z": [0, 4]}, periodic="xy"
)
bulk = Epithelium("bulk", datasets, specs)

# an infinite tube, periodic along z
tube = periodic_cylinder(num_t=12, num_z=8, radius=2.0)
```

For a periodic y axis, `ny` must be even, so the hexagonal rows match across
the box.

## Solvers

Fixed-box simulations need nothing more. The box can also relax:

```python
from tyssue.solvers.quasistatic import QSSolver
from tyssue.solvers.viscous import EulerSolver

# quasistatic: the box size is optimized with the vertices
QSSolver().find_energy_min(sheet, geom, model, periodic=True)  # aspect ratio kept
QSSolver().find_energy_min(sheet, geom, model, periodic=True, box="anisotropic")

# viscous: dL/dt = -dE/dL / box_viscosity, with an affine deformation
EulerSolver(sheet, geom, model, box_viscosity=10.0, box="anisotropic")
```

Walls stay put when the box relaxes.

## Topology changes

Type 1 and type 3 transitions, face removal, edge collapse, and sheet,
monolayer and bulk divisions (and the I-H / H-I transitions) run in a box
centred on the element they act on, so cells across the box are handled like
the others. Vertices merged on a wall stay on it.

## Limitations

- The height axis of a flat sheet, and closed tissues (lumen volume), can not
  be periodic, except a cylinder along z.
- Drawing functions show the wrapped vertices: edges across the box are drawn
  as long lines.
- vivarium-tyssue's Rust backend does not support periodic boundaries yet.
