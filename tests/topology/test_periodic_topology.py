import numpy as np
import pytest

from tyssue import (
    BulkGeometry,
    Epithelium,
    Monolayer,
    MonolayerGeometry,
    PlanarGeometry,
    Sheet,
    config,
)
from tyssue.generation import from_periodic_voronoi
from tyssue.topology import bulk_topology, monolayer_topology
from tyssue.topology.sheet_topology import cell_division, type1_transition


def _box_area(sheet):
    area = 1.0
    for u in "xy":
        lo, hi = {**sheet.settings.get("boundaries", {}), **sheet.settings.get("walls", {})}[u]
        area *= hi - lo
    return area


def _sheet(periodic):
    np.random.seed(0)
    sheet = Sheet.planar_sheet_2d("s", 8, 8, 1.0, np.sqrt(3) / 2, noise=0.05, periodic=periodic)
    PlanarGeometry.update_all(sheet)
    return sheet


def _check_walls(sheet):
    """Wall vertices are on the border and on their wall."""
    PlanarGeometry.update_all(sheet)
    free = sheet.edge_df[sheet.edge_df["opposite"] < 0]
    border = set(free["srce"]) | set(free["trgt"])
    for u, (lo, hi) in sheet.settings.get("walls", {}).items():
        flag = sheet.vert_df[f"wall_{u}"]
        assert set(flag.index[flag != 0]) <= border
        np.testing.assert_array_equal(sheet.vert_df.loc[flag < 0, u], lo)
        np.testing.assert_array_equal(sheet.vert_df.loc[flag > 0, u], hi)
    # every border vertex is on a wall
    on_wall = sum(
        (sheet.vert_df[f"wall_{u}"] != 0).astype(int) for u in sheet.settings["walls"]
    ).astype(bool)
    assert on_wall.loc[list(border)].all()


@pytest.mark.parametrize("periodic", ["x", "y", "xy"])
def test_division_across_box(periodic):
    sheet = _sheet(periodic)
    axis = periodic[0]
    mother = sheet.face_df.index[sheet.face_df[f"at_{axis}_boundary"]][0]
    area = sheet.face_df.loc[mother, "area"]
    daughter = cell_division(sheet, mother, PlanarGeometry, angle=0.3)
    assert daughter is not None
    assert sheet.validate()
    PlanarGeometry.update_all(sheet)
    np.testing.assert_allclose(sheet.face_df["area"].sum(), _box_area(sheet))
    np.testing.assert_allclose(
        sheet.face_df.loc[[mother, daughter], "area"].sum(), area, rtol=1e-6
    )
    if periodic != "xy":
        _check_walls(sheet)


@pytest.mark.parametrize("periodic", ["x", "xy"])
def test_t1_across_box(periodic):
    base = _sheet(periodic)
    lo, hi = base.settings["boundaries"]["x"]
    # every crossing edge: which one comes first depends on the Voronoi
    # vertex numbering, which differs between platforms
    crossing = base.edge_df.index[base.edge_df["at_x_boundary"]]
    assert len(crossing)
    for edge in crossing:
        sheet = base.copy()
        type1_transition(sheet, edge)
        assert sheet.validate()
        PlanarGeometry.update_all(sheet)
        np.testing.assert_allclose(sheet.face_df["area"].sum(), _box_area(sheet))
        # no edge is torn across the box (a T1 next to a wall can
        # legitimately merge two wall edges into one longer edge)
        assert sheet.edge_df["length"].max() < (hi - lo) / 2


def test_t1_near_wall():
    sheet = _sheet("x")
    flags = sheet.vert_df["wall_y"]
    # an edge from a wall vertex to an inner vertex
    edges = sheet.edge_df[
        (flags.loc[sheet.edge_df["srce"]].to_numpy() != 0)
        & (flags.loc[sheet.edge_df["trgt"]].to_numpy() == 0)
    ]
    edge = edges.index[0]
    type1_transition(sheet, edge)
    assert sheet.validate()
    _check_walls(sheet)
    np.testing.assert_allclose(sheet.face_df["area"].sum(), _box_area(sheet))


def _bulk():
    rng = np.random.default_rng(3)
    points = rng.random((64, 3)) * 4.0
    bounds = {u: [0, 4.0] for u in "xyz"}
    datasets, specs = from_periodic_voronoi(points, bounds, periodic="xyz")
    eptm = Epithelium("bulk", datasets, specs)
    eptm.reset_topo()
    eptm.cell_df["id"] = eptm.cell_df.index
    BulkGeometry.update_all(eptm)
    return eptm


def test_bulk_division_across_box():
    eptm = _bulk()
    crossing = eptm.cell_df["at_x_boundary"] & eptm.cell_df["at_y_boundary"]
    mother = eptm.cell_df.index[crossing][0]
    vol = eptm.cell_df.loc[mother, "vol"]
    daughter = bulk_topology.cell_division(eptm, mother, BulkGeometry)
    assert eptm.validate()
    BulkGeometry.update_all(eptm)
    np.testing.assert_allclose(eptm.cell_df["vol"].sum(), 64.0)
    np.testing.assert_allclose(
        eptm.cell_df.loc[[mother, daughter], "vol"].sum(), vol, rtol=1e-6
    )


def test_monolayer_division_across_box():
    sheet = Sheet.planar_sheet_3d("s", 6, 6, 1.0, np.sqrt(3) / 2, periodic="x")
    sheet.vert_df["z"] = 0.0
    mono = Monolayer.from_flat_sheet("m", sheet, config.geometry.bulk_spec())
    mono.cell_df["id"] = mono.cell_df.index
    MonolayerGeometry.update_all(mono)
    mother = mono.cell_df.index[mono.cell_df["at_x_boundary"]][0]
    vol = mono.cell_df.loc[mother, "vol"]
    total = mono.cell_df["vol"].sum()
    daughter = monolayer_topology.cell_division(mono, mother, orientation="vertical")
    assert mono.validate()
    MonolayerGeometry.update_all(mono)
    np.testing.assert_allclose(mono.cell_df["vol"].sum(), total)
    np.testing.assert_allclose(
        mono.cell_df.loc[[mother, daughter], "vol"].sum(), vol, rtol=1e-6
    )
