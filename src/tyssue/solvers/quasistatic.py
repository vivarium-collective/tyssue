"""Quasistatic solver for vertex models

"""
import logging
from itertools import count

import numpy as np
from scipy import optimize

from .. import config
from ..geometry.periodic import box_gradient, box_lengths, set_box
from ..topology import _t2_flag, auto_t1, auto_t2
from .base import TopologyChangeError, set_pos

log = logging.getLogger(__name__)

MAX_ITER = 100
# Smallest allowed period of a periodic box
MIN_PERIOD = 1e-2


class QSSolver:
    """Quasistatic solver performing a gradient descent on a :class:`tyssue.Epithelium`
    object.

    Methods
    -------
    find_energy_min : energy minimization calling `scipy.optimize.minimize`
    approx_grad : uses `optimize.approx_fprime` to compute an approximated
      gradient.
    check_grad : compares the approximated gradient with the one provided
      by the model
    """

    def __init__(self, with_t1=False, with_t2=False, with_t3=None):
        """Creates a quasistatic gradient descent solver with optional
        type1 and type2 transition solving routines.

        Parameters
        ----------
        with_t1 : bool, default False
            whether or not to solve type 1 transitions at each
            iteration.
        with_t2 : bool, default False
            whether or not to solve type 2 transitions
            (i.e. elimnation of small triangular faces) at each
            iteration.
        with_t3 : bool, optional
            deprecated alias of `with_t2`

        Those corrections are applied in this order: first the type 1, then the
        type 2

        """
        with_t2 = _t2_flag(with_t2, with_t3)
        self.set_pos = set_pos
        if with_t1:
            self.set_pos = auto_t1(self.set_pos)
        if with_t2:
            self.set_pos = auto_t2(self.set_pos)
        self.restart = True
        self.rearange = with_t1 or with_t2
        self.res = {"success": False, "message": "Not Started"}
        self.num_restarts = 0

    def find_energy_min(
        self, eptm, geom, model, periodic=False, box="isotropic", **minimize_kw
    ):
        """Energy minimization function.

        The epithelium's total energy is minimized by displacing its vertices.
        This is a wrapper around `scipy.optimize.minimize`

        Parameters
        ----------
        eptm : a :class:`tyssue.Epithlium` object
        geom : a geometry class
        geom must provide an `update_all` method that takes `eptm`
            as sole argument and updates the relevant geometrical quantities
        model : a model class
            model must provide `compute_energy` and `compute_gradient` methods
            that take `eptm` as first and unique positional argument.
        periodic : bool, default False
            if True, the periodic box (`eptm.settings["boundaries"]`) is
            relaxed with the vertices. The result's last element(s) are the
            box period(s). A periodic epithelium is also relaxed with
            `periodic=False`, in a fixed box.
        box : {"isotropic", "anisotropic"}, default "isotropic"
            with `periodic=True`, whether the box keeps its aspect ratio
            (a single degree of freedom, the period of the first periodic
            axis), or each periodic axis relaxes on its own

        """
        log.info("initial number of vertices: %i", eptm.Nv)
        settings = config.solvers.quasistatic()
        settings.update(**minimize_kw)
        if not periodic:
            res = self._minimize(eptm, geom, model, **settings)
        else:
            res = self._minimize_pbc(eptm, geom, model, box=box, **settings)
        log.info("final number of vertices: %i", eptm.Nv)

        return res

    def _minimize(self, eptm, geom, model, **kwargs):
        for i in count():
            if i == MAX_ITER:
                return self.res
            pos0 = eptm.vert_df.loc[
                eptm.vert_df.is_active.astype(bool), eptm.coords
            ].values.flatten()
            try:
                self.res = optimize.minimize(
                    self._opt_energy,
                    pos0,
                    args=(eptm, geom, model),
                    jac=self._opt_grad,
                    **kwargs
                )
                return self.res
            except TopologyChangeError:
                log.info("TopologyChange")
                self.num_restarts = i + 1

    def _opt_energy(self, pos, eptm, geom, model):
        if self.rearange and eptm.topo_changed:
            # reset switch
            eptm.topo_changed = False
            raise TopologyChangeError("Topology changed before energy evaluation")
        self.set_pos(eptm, geom, pos)
        return model.compute_energy(eptm)

    # The unused arguments bellow are legit, we need the same signature as _opt_energy
    def _opt_grad(self, pos, eptm, geom, model):
        if self.rearange and eptm.topo_changed:
            raise TopologyChangeError("Topology changed before gradient evaluation")
        grad_i = model.compute_gradient(eptm)
        return grad_i.loc[eptm.vert_df.is_active.astype(bool)].values.ravel()

    def approx_grad(self, eptm, geom, model):
        pos0 = eptm.vert_df.loc[
            eptm.vert_df.is_active.astype(bool), eptm.coords
        ].values.ravel()
        grad = optimize.approx_fprime(pos0, self._opt_energy, 1e-9, eptm, geom, model)
        return grad

    def check_grad(self, eptm, geom, model):
        pos0 = eptm.vert_df.loc[
            eptm.vert_df.is_active.astype(bool), eptm.coords
        ].values.ravel()
        grad_err = optimize.check_grad(
            self._opt_energy, self._opt_grad, pos0.flatten(), eptm, geom, model
        )
        return grad_err

    # Periodic box relaxation
    def _box_dofs(self, eptm):
        lengths = box_lengths(eptm, self._box_axes)
        if self._box == "isotropic":
            return lengths[:1]
        return lengths

    def _set_box_dofs(self, eptm, dofs):
        if self._box == "isotropic":
            lengths = dofs[0] * self._box_ratios
        else:
            lengths = dofs
        set_box(eptm, lengths, self._box_axes)

    def _minimize_pbc(self, eptm, geom, model, box="isotropic", **kwargs):
        if box not in ("isotropic", "anisotropic"):
            raise ValueError(f"box must be 'isotropic' or 'anisotropic', not {box}")
        if not eptm.settings.get("boundaries"):
            raise ValueError("periodic=True needs settings['boundaries']")
        self._box = box
        self._box_axes = list(eptm.settings["boundaries"])
        lengths = box_lengths(eptm, self._box_axes)
        self._box_ratios = lengths / lengths[0]
        for i in count():
            if i == MAX_ITER:
                return self.res
            pos0 = eptm.vert_df.loc[
                eptm.vert_df.is_active.astype(bool), eptm.coords
            ].values.flatten()
            box0 = self._box_dofs(eptm)
            self._n_box = box0.size
            pos0 = np.concatenate([pos0, box0])
            # the box periods must stay positive
            bounds = [(None, None)] * (pos0.size - box0.size) + [
                (MIN_PERIOD, None)
            ] * box0.size
            try:
                self.res = optimize.minimize(
                    self._opt_energy_pbc,
                    pos0,
                    args=(eptm, geom, model),
                    jac=self._opt_grad_pbc,
                    bounds=bounds,
                    **kwargs
                )
                return self.res
            except TopologyChangeError:
                log.info("TopologyChange")
                self.num_restarts = i + 1

    def _opt_energy_pbc(self, pos, eptm, geom, model):
        """Energy for the vertices positions and box periods in `pos`.

        The last element(s) of `pos` are the box period(s): one for an
        isotropic box (the period of the first periodic axis), one per
        periodic axis for an anisotropic one.
        """
        if self.rearange and eptm.topo_changed:
            # reset switch
            eptm.topo_changed = False
            raise TopologyChangeError("Topology changed before energy evaluation")
        n_box = self._n_box
        self._set_box_dofs(eptm, pos[-n_box:])
        self.set_pos(eptm, geom, pos[:-n_box])
        return model.compute_energy(eptm)

    def _opt_grad_pbc(self, pos, eptm, geom, model, box_increment=0.0001):
        """Gradient w/r to the vertices and the box period(s).

        The box derivatives are approximated by finite differences, see
        :func:`tyssue.geometry.periodic.box_gradient`.

        Parameters
        ----------
        pos: positions of vertices followed by the box period(s)
        eptm: a :class:`tyssue.Epithlium` object
        geom : a geometry class
        model : a model class
        box_increment: box size increment of the finite difference
        """
        if self.rearange and eptm.topo_changed:
            raise TopologyChangeError("Topology changed before gradient evaluation")
        grad_i = model.compute_gradient(eptm)
        grad_box = box_gradient(
            eptm,
            geom,
            model,
            isotropic=self._box == "isotropic",
            step=box_increment,
        )
        return np.append(
            grad_i.loc[eptm.vert_df.is_active.astype(bool)].values.ravel(),
            grad_box,
        )
