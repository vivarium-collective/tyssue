import os

from tyssue import PlanarGeometry, Sheet, SheetGeometry, config
from tyssue.io import hdf5
from tyssue.stores import stores_dir


def test_periodic_planar():
    hdf_path = hdf5.load_datasets(os.path.join(stores_dir, "planar_periodic8x8.hf5"))
    specs = config.stores.planar_periodic8x8()
    sheet = Sheet("periodic", hdf_path, specs)
    PlanarGeometry.update_all(sheet)
    assert sheet.edge_df.length.max() < 1.0
    fsx = sheet.edge_df["fx"] - sheet.edge_df["sx"]
    fsy = sheet.edge_df["fy"] - sheet.edge_df["sy"]
    lai = (fsx**2 + fsy**2) ** 0.5
    assert lai.max() < 0.7
    assert sheet.face_df.area.max() < 1.2
    assert sheet.face_df.area.min() > 0.8

    sheet.update_specs(config.geometry.sheet_spec())
    sheet = Sheet("2.5D", sheet.datasets, sheet.specs)
    SheetGeometry.update_all(sheet)
    assert sheet.edge_df.length.max() < 1.0
    fsx = sheet.edge_df["fx"] - sheet.edge_df["sx"]
    fsy = sheet.edge_df["fy"] - sheet.edge_df["sy"]
    lai = (fsx**2 + fsy**2) ** 0.5
    assert lai.max() < 0.7
    assert sheet.face_df.area.max() < 1.2
    assert sheet.face_df.area.min() > 0.8


import numpy as np
import pytest

from tyssue import BulkGeometry, Epithelium, Monolayer, MonolayerGeometry
from tyssue.dynamics import effectors, model_factory
from tyssue.dynamics.bulk_model import BulkModel
from tyssue.dynamics.planar_vertex_model import PlanarModel
from tyssue.dynamics.sheet_vertex_model import SheetModel
from tyssue.generation import from_periodic_voronoi, periodic_cylinder
from tyssue.geometry.cylinder_geometry import CylinderGeometry
from tyssue.geometry.periodic import (
    constrain_gradient,
    mark_walls,
    minimum_image,
    wrap,
)
from tyssue.solvers.quasistatic import QSSolver


def _translate(eptm, geom, rng):
    """Random translation along the periodic axes."""
    for u, (lo, hi) in eptm.settings["boundaries"].items():
        eptm.vert_df[u] += rng.random() * (hi - lo)
    geom.update_all(eptm)


def _planar(periodic, noise=0.1):
    np.random.seed(2)
    sheet = Sheet.planar_sheet_2d(
        "p", 8, 8, 1.0, np.sqrt(3) / 2, noise=noise, periodic=periodic
    )
    sheet.update_specs(PlanarModel.dimensionalize(config.dynamics.quasistatic_plane_spec()))
    PlanarGeometry.update_all(sheet)
    return sheet


def _flat(periodic, noise=0.1):
    np.random.seed(3)
    sheet = Sheet.planar_sheet_3d(
        "p", 8, 8, 1.0, np.sqrt(3) / 2, noise=noise, periodic=periodic
    )
    sheet.update_specs(SheetModel.dimensionalize(config.dynamics.quasistatic_sheet_spec()))
    sheet.vert_df["z"] = 0.1 * np.random.random(sheet.Nv)
    SheetGeometry.update_all(sheet)
    return sheet


def _monolayer(periodic):
    sheet = _flat(periodic)
    sheet.vert_df["z"] = 0.0
    mono = Monolayer.from_flat_sheet("m", sheet, config.geometry.bulk_spec())
    mono.update_specs(BulkModel.dimensionalize(config.dynamics.quasistatic_bulk_spec()))
    MonolayerGeometry.update_all(mono)
    return mono


def _bulk(periodic):
    rng = np.random.default_rng(4)
    points = rng.random((40, 3)) * [4.0, 4.0, 2.5]
    bounds = {"x": [0, 4.0], "y": [0, 4.0], "z": [0, 2.5]}
    datasets, specs = from_periodic_voronoi(points, bounds, periodic=periodic)
    eptm = Epithelium("b", datasets, specs)
    eptm.reset_topo()
    eptm.update_specs(BulkModel.dimensionalize(config.dynamics.quasistatic_bulk_spec()))
    BulkGeometry.update_all(eptm)
    return eptm


@pytest.mark.parametrize("periodic", ["x", "y", "xy"])
def test_planar_periodic_invariance(periodic):
    rng = np.random.default_rng(0)
    sheet = _planar(periodic)
    area = sheet.face_df["area"].copy()
    energy = PlanarModel.compute_energy(sheet)
    _translate(sheet, PlanarGeometry, rng)
    np.testing.assert_allclose(sheet.face_df["area"], area)
    np.testing.assert_allclose(PlanarModel.compute_energy(sheet), energy)
    # a whole period does not change the positions
    pos = sheet.vert_df[sheet.coords].copy()
    for u, (lo, hi) in sheet.settings["boundaries"].items():
        sheet.vert_df[u] += 3 * (hi - lo)
    wrap(sheet)
    np.testing.assert_allclose(sheet.vert_df[sheet.coords], pos, atol=1e-9)


def _tiled(points, bounds, periodic):
    """The same tissue in a box three times as large along the periodic
    axes, without periodicity: its central copy is the periodic tissue."""
    import itertools

    coords = list("xyz"[: points.shape[1]])
    lengths = {u: bounds[u][1] - bounds[u][0] for u in coords}
    shifts = [[0.0, -lengths[u], lengths[u]] if u in periodic else [0.0] for u in coords]
    tiled = np.concatenate([points + np.array(s) for s in itertools.product(*shifts)])
    big_bounds = {
        u: [lo - lengths[u], hi + lengths[u]] if u in periodic else [lo, hi]
        for u, (lo, hi) in bounds.items()
    }
    return tiled, big_bounds


def _build(kind, points, bounds, periodic):
    if kind in ("planar", "flat", "monolayer"):
        specs = config.geometry.planar_spec() if kind == "planar" else config.geometry.flat_sheet()
        datasets, specs = from_periodic_voronoi(points, bounds, periodic, specs=specs)
        coords = ["x", "y"] if kind == "planar" else ["x", "y", "z"]
        eptm = Sheet(kind, datasets, specs, coords=coords)
        eptm.reset_topo()
        if kind == "planar":
            eptm.update_specs(
                PlanarModel.dimensionalize(config.dynamics.quasistatic_plane_spec())
            )
            return eptm, PlanarGeometry, PlanarModel
        if kind == "flat":
            # a periodic bump, identical in every copy
            eptm.vert_df["z"] = 0.2 * np.sin(2 * np.pi * eptm.vert_df["x"] / 6.0)
            eptm.update_specs(
                SheetModel.dimensionalize(config.dynamics.quasistatic_sheet_spec())
            )
            return eptm, SheetGeometry, SheetModel
        eptm.vert_df["z"] = 0.0
        eptm = Monolayer.from_flat_sheet("m", eptm, config.geometry.bulk_spec())
        geom = MonolayerGeometry
    else:
        datasets, specs = from_periodic_voronoi(points, bounds, periodic)
        eptm = Epithelium("bulk", datasets, specs)
        eptm.reset_topo()
        geom = BulkGeometry
    eptm.update_specs(BulkModel.dimensionalize(config.dynamics.quasistatic_bulk_spec()))
    return eptm, geom, BulkModel


@pytest.mark.parametrize(
    "kind, periodic",
    [
        ("planar", "x"),
        ("planar", "xy"),
        ("flat", "x"),
        ("flat", "xy"),
        ("monolayer", "y"),
        ("monolayer", "xy"),
        ("bulk", "x"),
        ("bulk", "xyz"),
    ],
)
def test_periodic_gradients(kind, periodic):
    """The periodic energy gradient is the one of the tiled, non periodic
    tissue, and it does not depend on where the box is."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(7)
    if kind == "bulk":
        # a jittered grid: random points can make cells longer than half
        # a period, which can not be unwrapped
        bounds = {"x": [0, 4.0], "y": [0, 4.0], "z": [0, 4.0]}
        grid = np.stack(np.meshgrid(*[np.arange(4) + 0.5] * 3, indexing="ij"))
        points = grid.reshape(3, -1).T + rng.uniform(-0.25, 0.25, (64, 3))
    else:
        bounds = {"x": [0, 6.0], "y": [0, 6.0]}
        points = rng.random((36, 2)) * 6.0
    eptm, geom, model = _build(kind, points, bounds, periodic)
    geom.update_all(eptm)
    big, _, _ = _build(kind, *_tiled(points, bounds, periodic), None)
    geom.update_all(big)

    grad = model.compute_gradient(eptm)
    big_grad = model.compute_gradient(big).to_numpy()
    tree = cKDTree(big.vert_df[big.coords].to_numpy())
    dist, match = tree.query(eptm.vert_df[eptm.coords].to_numpy())
    assert dist.max() < 1e-8
    np.testing.assert_allclose(grad.to_numpy(), big_grad[match], atol=1e-8)

    energy = model.compute_energy(eptm)
    _translate(eptm, geom, rng)
    np.testing.assert_allclose(model.compute_energy(eptm), energy, rtol=1e-10)
    np.testing.assert_allclose(model.compute_gradient(eptm), grad, atol=1e-8)
    # wall vertices do not move across their wall
    for u in eptm.settings.get("walls", {}):
        on_wall = eptm.vert_df[f"wall_{u}"] != 0
        assert on_wall.any()
        assert (grad.loc[on_wall, "g" + u] == 0).all()


@pytest.mark.parametrize("periodic", ["x", "xy"])
def test_planar_check_grad(periodic):
    sheet = _planar(periodic)
    err = QSSolver().check_grad(sheet, PlanarGeometry, PlanarModel)
    grad = PlanarModel.compute_gradient(sheet).to_numpy()
    assert err / np.linalg.norm(grad) < 1e-4


def test_monolayer_volume():
    mono = _monolayer("x")
    lo, hi = mono.settings["boundaries"]["x"]
    ylo, yhi = mono.settings["walls"]["y"]
    np.testing.assert_allclose(mono.cell_df["vol"].sum(), (hi - lo) * (yhi - ylo))


def test_minimum_image_and_walls():
    sheet = _planar("x")
    lo, hi = sheet.settings["boundaries"]["x"]
    period = hi - lo
    d = minimum_image(np.array([[0.7 * period, 1.0], [-0.7 * period, 1.0]]), sheet)
    np.testing.assert_allclose(d, [[-0.3 * period, 1.0], [0.3 * period, 1.0]])

    flags = sheet.vert_df["wall_y"].copy()
    mark_walls(sheet, tol=1e-6)
    np.testing.assert_array_equal(sheet.vert_df["wall_y"], flags)

    grad = PlanarModel.compute_gradient(sheet, components=False)
    grad.loc[:, "gy"] = 1.0
    constrain_gradient(sheet, grad)
    assert (grad.loc[flags != 0, "gy"] == 0).all()
    assert (grad.loc[flags == 0, "gy"] == 1).all()


def test_box_and_walls_on_same_axis():
    sheet = _planar("x")
    sheet.settings["walls"]["x"] = [0, 1]
    with pytest.raises(ValueError):
        PlanarGeometry.update_all(sheet)


def test_scale_scales_box():
    sheet = _planar("x")
    lo, hi = sheet.settings["boundaries"]["x"]
    area = sheet.face_df["area"].sum()
    PlanarGeometry.scale(sheet, 1.1, sheet.coords)
    PlanarGeometry.update_all(sheet)
    np.testing.assert_allclose(sheet.settings["boundaries"]["x"], [1.1 * lo, 1.1 * hi])
    np.testing.assert_allclose(sheet.face_df["area"].sum(), 1.21 * area)


def test_periodic_cylinder_geometry():
    rng = np.random.default_rng(6)
    np.random.seed(6)
    sheet = periodic_cylinder(12, 8, radius=2.0, noise=0.05)
    CylinderGeometry.update_all(sheet)
    vol = sheet.settings["lumen_vol"]
    dev = sheet.vert_df["dev_length"].copy()
    area = sheet.face_df["area"].copy()
    _translate(sheet, CylinderGeometry, rng)
    np.testing.assert_allclose(sheet.settings["lumen_vol"], vol)
    np.testing.assert_allclose(sheet.vert_df["dev_length"], dev, atol=1e-10)
    np.testing.assert_allclose(sheet.face_df["area"], area)
