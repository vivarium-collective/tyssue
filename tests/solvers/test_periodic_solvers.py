from pathlib import Path

import numpy as np
import pytest

from tyssue import (
    Monolayer,
    MonolayerGeometry,
    PlanarGeometry,
    Sheet,
    SheetGeometry,
    config,
    stores,
)
from tyssue.dynamics import effectors, model_factory
from tyssue.dynamics.bulk_model import BulkModel
from tyssue.dynamics.planar_vertex_model import PlanarModel
from tyssue.geometry.periodic import box_lengths, minimum_image
from tyssue.io import hdf5
from tyssue.solvers.quasistatic import QSSolver
from tyssue.solvers.viscous import EulerSolver


def _store_sheet():
    dsets = hdf5.load_datasets(Path(stores.stores_dir) / "planar_periodic8x8.hf5")
    specs = config.geometry.planar_sheet()
    specs["settings"]["boundaries"] = {"x": [-0.1, 8.1], "y": [-0.1, 8.1]}
    sheet = Sheet("periodic", dsets, specs)
    sheet.update_specs(
        PlanarModel.dimensionalize(config.dynamics.quasistatic_plane_spec()), reset=True
    )
    PlanarGeometry.update_all(sheet)
    return sheet


def test_qs_fixed_box():
    sheet = _store_sheet()
    box = {u: list(b) for u, b in sheet.settings["boundaries"].items()}
    energy = PlanarModel.compute_energy(sheet)
    res = QSSolver().find_energy_min(sheet, PlanarGeometry, model=PlanarModel)
    assert res["success"]
    assert sheet.settings["boundaries"] == box
    assert PlanarModel.compute_energy(sheet) < energy
    # the cells fill the box
    np.testing.assert_allclose(sheet.face_df["area"].sum(), 8.2**2)


def test_qs_anisotropic_box():
    sheet = _store_sheet()
    # stretch the box along x only
    sheet.settings["boundaries"]["x"] = [-0.1, 9.1]
    PlanarGeometry.update_all(sheet)
    solver = QSSolver()
    for _ in range(4):
        res = solver.find_energy_min(
            sheet, PlanarGeometry, PlanarModel, periodic=True, box="anisotropic"
        )
    assert res["x"].size == sheet.Nv * 2 + 2
    lx, ly = box_lengths(sheet)
    # both relax towards the isotropic equilibrium, around 6.06
    assert 5.5 < lx < 6.6
    assert 5.5 < ly < 6.6
    np.testing.assert_allclose(sheet.face_df["area"].sum(), lx * ly)
    with pytest.raises(ValueError):
        solver.find_energy_min(sheet, PlanarGeometry, PlanarModel, periodic=True, box="no")


def test_euler_periodic_sheet_and_box():
    sheet = _store_sheet()
    sheet.vert_df["viscosity"] = 1.0
    energy = PlanarModel.compute_energy(sheet)
    solver = EulerSolver(sheet, PlanarGeometry, PlanarModel)
    solver.solve(tf=1.0, dt=0.05)
    assert PlanarModel.compute_energy(sheet) < energy
    assert box_lengths(sheet)[0] == pytest.approx(8.2)

    sheet = _store_sheet()
    sheet.vert_df["viscosity"] = 1.0
    solver = EulerSolver(
        sheet, PlanarGeometry, PlanarModel, box_viscosity=1.0, box="anisotropic"
    )
    solver.solve(tf=5.0, dt=0.05)
    lx, ly = box_lengths(sheet)
    # the box shrinks from 8.2 towards the equilibrium
    assert lx < 8.0 and ly < 8.0
    np.testing.assert_allclose(sheet.face_df["area"].sum(), lx * ly)
    assert sheet.validate()


def test_euler_periodic_monolayer():
    sheet = Sheet.planar_sheet_3d("s", 6, 6, 1.0, np.sqrt(3) / 2, periodic="xy")
    sheet.vert_df["z"] = 0.0
    mono = Monolayer.from_flat_sheet("m", sheet, config.geometry.bulk_spec())
    specs = config.dynamics.quasistatic_bulk_spec()
    specs["cell"]["prefered_vol"] = 1.2
    mono.update_specs(BulkModel.dimensionalize(specs))
    mono.vert_df["viscosity"] = 1.0
    MonolayerGeometry.update_all(mono)
    energy = BulkModel.compute_energy(mono)
    solver = EulerSolver(mono, MonolayerGeometry, BulkModel)
    solver.solve(tf=0.5, dt=0.01)
    assert BulkModel.compute_energy(mono) < energy
    assert mono.validate()


def test_chiral_strip_with_walls():
    """A strip periodic in x with walls in y, with a chiral torque in the cells
    (Yamamoto, Hiraiwa & Shibata 2020): the wall vertices stay on their walls
    and slide along them, in opposite directions on each wall."""
    np.random.seed(1)
    sheet = Sheet.planar_sheet_3d("strip", 10, 6, 1.0, np.sqrt(3) / 2, periodic="x")
    model = model_factory(
        [
            effectors.ChiralTorque,
            effectors.LineTension,
            effectors.FaceAreaElasticity,
        ]
    )
    sheet.update_specs(model.specs, reset=True)
    sheet.face_df["torque_coef"] = 0.2
    sheet.face_df["prefered_area"] = sheet.face_df["area"].mean()
    sheet.vert_df["viscosity"] = 1.0
    SheetGeometry.update_all(sheet)
    sheet.face_df["prefered_area"] = sheet.face_df["area"].mean()

    ylo, yhi = sheet.settings["walls"]["y"]
    flags = sheet.vert_df["wall_y"].copy()
    pos0 = sheet.vert_df[["x", "y"]].to_numpy().copy()
    solver = EulerSolver(sheet, SheetGeometry, model)
    solver.solve(tf=2.0, dt=0.01)

    np.testing.assert_array_equal(sheet.vert_df.loc[flags < 0, "y"], ylo)
    np.testing.assert_array_equal(sheet.vert_df.loc[flags > 0, "y"], yhi)
    disp = minimum_image(sheet.vert_df[["x", "y"]].to_numpy() - pos0, sheet, ["x", "y"])
    low = disp[flags.to_numpy() < 0, 0].mean()
    high = disp[flags.to_numpy() > 0, 0].mean()
    assert abs(low) > 1e-3 and abs(high) > 1e-3
    assert np.sign(low) != np.sign(high)


def test_free_border_strip():
    """Without walls, the border vertices of a strip periodic in x move
    freely: the strip contracts along y under line tension."""
    sheet = Sheet.planar_sheet_2d(
        "strip", 10, 6, 1.0, np.sqrt(3) / 2, periodic="x", walls=False
    )
    model = model_factory([effectors.LineTension, effectors.FaceAreaElasticity])
    sheet.update_specs(model.specs, reset=True)
    PlanarGeometry.update_all(sheet)
    sheet.face_df["prefered_area"] = sheet.face_df["area"].mean()
    sheet.edge_df["line_tension"] = 0.2
    sheet.vert_df["viscosity"] = 1.0
    height = np.ptp(sheet.vert_df["y"])
    EulerSolver(sheet, PlanarGeometry, model).solve(tf=2.0, dt=0.02)
    assert np.ptp(sheet.vert_df["y"]) < height
    assert box_lengths(sheet)[0] == pytest.approx(10.0)
    assert sheet.validate()
