import numpy as np
import pytest

from tyssue import BulkGeometry, Epithelium, PlanarGeometry, Sheet
from tyssue.generation import from_periodic_voronoi, hexa_grid2d, periodic_cylinder
from tyssue.geometry.cylinder_geometry import CylinderGeometry


def _check_walls(eptm, walls):
    for u, (lo, hi) in walls.items():
        flag = eptm.vert_df[f"wall_{u}"]
        assert (flag != 0).any()
        np.testing.assert_array_equal(eptm.vert_df.loc[flag < 0, u], lo)
        np.testing.assert_array_equal(eptm.vert_df.loc[flag > 0, u], hi)


@pytest.mark.parametrize("periodic", ["xy", "x", "y", None])
def test_periodic_voronoi_2d(periodic):
    rng = np.random.default_rng(0)
    points = rng.random((60, 2)) * [8.0, 6.0]
    bounds = {"x": [0, 8.0], "y": [0, 6.0]}
    datasets, specs = from_periodic_voronoi(points, bounds, periodic=periodic)
    sheet = Sheet("2d", datasets, specs, coords=["x", "y"])
    sheet.reset_topo()
    PlanarGeometry.update_all(sheet)
    assert sheet.validate()
    assert sheet.Nf == 60
    np.testing.assert_allclose(sheet.face_df["area"].sum(), 48.0)
    assert sheet.face_df["area"].min() > 0

    axes = list(periodic or "")
    walls = {u: b for u, b in bounds.items() if u not in axes}
    assert sheet.settings.get("walls", {}) == walls
    assert sheet.settings.get("boundaries", {}) == {u: bounds[u] for u in axes}
    # free edges are exactly the edges between wall vertices
    free = sheet.edge_df[sheet.edge_df["opposite"] < 0]
    if walls:
        _check_walls(sheet, walls)
        on_wall = sum(
            (sheet.vert_df[f"wall_{u}"] != 0).astype(int) for u in walls
        ).astype(bool)
        assert on_wall.loc[free["srce"]].all()
        assert on_wall.loc[free["trgt"]].all()
    else:
        assert free.empty


@pytest.mark.parametrize("periodic", ["xyz", "xy", "z", None])
def test_periodic_voronoi_3d(periodic):
    rng = np.random.default_rng(1)
    points = rng.random((48, 3)) * [4.0, 4.0, 3.0]
    bounds = {"x": [0, 4.0], "y": [0, 4.0], "z": [0, 3.0]}
    datasets, specs = from_periodic_voronoi(points, bounds, periodic=periodic)
    eptm = Epithelium("3d", datasets, specs)
    eptm.reset_topo()
    BulkGeometry.update_all(eptm)
    assert eptm.validate()
    assert eptm.Nc == 48
    np.testing.assert_allclose(eptm.cell_df["vol"].sum(), 48.0)
    assert eptm.cell_df["vol"].min() > 0

    axes = list(periodic or "")
    walls = {u: b for u, b in bounds.items() if u not in axes}
    if walls:
        _check_walls(eptm, walls)
    # faces without an opposite are the wall faces
    eptm.get_opposite_faces()
    free = eptm.face_df.index[eptm.face_df["opposite"] < 0]
    if not walls:
        assert free.empty
    else:
        on_wall = sum(
            (eptm.vert_df[f"wall_{u}"] != 0).astype(int) for u in walls
        ).astype(bool)
        free_verts = eptm.edge_df.loc[eptm.edge_df["face"].isin(free), "srce"]
        assert on_wall.loc[free_verts].all()


@pytest.mark.parametrize("walls", [False, None, "z", ["y"]])
def test_periodic_voronoi_free_borders(walls):
    """Non periodic axes end with a free border unless they are wall axes."""
    # a jittered grid: random points can make cells longer than half a period
    rng = np.random.default_rng(2)
    grid = np.stack(np.meshgrid(*(np.arange(n) + 0.5 for n in (4, 4, 3)), indexing="ij"))
    points = grid.reshape(3, -1).T + rng.uniform(-0.2, 0.2, (48, 3))
    bounds = {"x": [0, 4.0], "y": [0, 4.0], "z": [0, 3.0]}
    datasets, specs = from_periodic_voronoi(points, bounds, periodic="x", walls=walls)
    eptm = Epithelium("3d", datasets, specs)
    eptm.reset_topo()
    BulkGeometry.update_all(eptm)
    assert eptm.validate()
    np.testing.assert_allclose(eptm.cell_df["vol"].sum(), 48.0)

    wall_axes = list(walls or "")
    expected = {u: bounds[u] for u in wall_axes}
    assert eptm.settings.get("walls", {}) == expected
    assert eptm.settings["boundaries"] == {"x": bounds["x"]}
    assert sorted(c for c in eptm.vert_df if c.startswith("wall_")) == [
        f"wall_{u}" for u in wall_axes
    ]
    if expected:
        _check_walls(eptm, expected)
    # the free border is still flat, at the bounds
    eptm.get_opposite_faces()
    free = eptm.face_df["opposite"] < 0
    assert free.any()


def test_planar_sheet_free_borders():
    sheet = Sheet.planar_sheet_2d("p", 6, 6, 1.0, np.sqrt(3) / 2, periodic="x", walls=False)
    PlanarGeometry.update_all(sheet)
    assert sheet.validate()
    assert "walls" not in sheet.settings
    assert "wall_y" not in sheet.vert_df
    assert (sheet.edge_df["opposite"] < 0).any()
    sheet3d = Sheet.planar_sheet_3d("p", 6, 4, 1.0, 1.0, periodic="y", walls=False)
    assert sheet3d.validate()
    assert "walls" not in sheet3d.settings


def test_periodic_voronoi_errors():
    points = hexa_grid2d(4, 4, 1, 1)
    with pytest.raises(ValueError):
        from_periodic_voronoi(points, {"x": [-0.5, 4]}, periodic="x")
    with pytest.raises(ValueError):
        # a point on the wall
        from_periodic_voronoi(points, {"x": [0, 4], "y": [-0.5, 3.5]}, periodic="y")
    with pytest.raises(ValueError):
        from_periodic_voronoi(points, {"x": [-0.5, 4], "y": [-0.5, 3.5]}, periodic="w")
    with pytest.raises(ValueError):
        # walls along a periodic axis
        from_periodic_voronoi(
            points, {"x": [-0.5, 4], "y": [-0.5, 3.5]}, periodic="x", walls="x"
        )


@pytest.mark.parametrize("periodic", ["x", "y", "xy", True])
def test_planar_sheet_periodic(periodic):
    sheet = Sheet.planar_sheet_2d("p", 6, 6, 1.0, np.sqrt(3) / 2, periodic=periodic)
    PlanarGeometry.update_all(sheet)
    assert sheet.validate()
    assert sheet.Nf == 36
    box = 1.0
    for u in "xy":
        lo, hi = {**sheet.settings.get("boundaries", {}), **sheet.settings.get("walls", {})}[u]
        box *= hi - lo
    np.testing.assert_allclose(sheet.face_df["area"].sum(), box)
    if periodic in ("xy", True):
        # regular hexagons
        np.testing.assert_allclose(sheet.face_df["area"], sheet.face_df["area"].mean())
        assert (sheet.face_df["num_sides"] == 6).all()

    sheet3d = Sheet.planar_sheet_3d("p", 6, 4, 1.0, 1.0, periodic=periodic)
    assert sheet3d.validate()
    assert "z" in sheet3d.vert_df


def test_planar_sheet_odd_rows():
    with pytest.raises(ValueError):
        Sheet.planar_sheet_2d("p", 6, 5, 1.0, 1.0, periodic="y")
    # fine with walls along y
    sheet = Sheet.planar_sheet_2d("p", 6, 5, 1.0, 1.0, periodic="x")
    assert sheet.validate()


def test_periodic_cylinder():
    sheet = periodic_cylinder(12, 6, radius=2.0)
    CylinderGeometry.update_all(sheet)
    assert sheet.validate()
    assert sheet.Nf == 72
    assert (sheet.edge_df["opposite"] >= 0).all()
    np.testing.assert_allclose(sheet.face_df["area"], sheet.face_df["area"].mean())
    # the lumen volume is close to the one of the tube
    lo, hi = sheet.settings["boundaries"]["z"]
    tube = np.pi * 2.0**2 * (hi - lo)
    assert 0.9 * tube < sheet.settings["lumen_vol"] < tube
    with pytest.raises(ValueError):
        periodic_cylinder(12, 5)


def test_long_cells_warn():
    """Cells longer than half a period can not be unwrapped: warn."""
    rng = np.random.default_rng(2)
    points = rng.random((48, 3)) * [4.0, 4.0, 3.0]
    bounds = {"x": [0, 4.0], "y": [0, 4.0], "z": [0, 3.0]}
    datasets, specs = from_periodic_voronoi(points, bounds, periodic="z")
    eptm = Epithelium("3d", datasets, specs)
    eptm.reset_topo()
    with pytest.warns(RuntimeWarning, match="half a period"):
        BulkGeometry.update_all(eptm)
