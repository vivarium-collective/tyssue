"""Viscosity based ODE solver


"""
import logging
import warnings

import numpy as np

from ..core.history import History
from ..core.sheet import Sheet
from ..geometry.periodic import box_gradient, box_lengths, set_box
from ..geometry.planar_geometry import topology_signature
from ..behaviors.event_manager import EventManager
from ..behaviors.sheet.basic_events import reconnect, t3


log = logging.getLogger(__name__)
MAX_ITER = 1000

# Events that only change vertex positions and topology. When only these ran
# and changed nothing, the geometry update after the events is skipped.
MESH_FLAGGING_EVENTS = frozenset({"wait", "reconnect", "t3"})


def set_pos(eptm, geom, pos):
    """Updates the vertex position of the :class:`Epithelium` object.

    Assumes that pos is passed as a 1D array to be reshaped as (eptm.Nv, eptm.dim)

    """
    log.debug("set pos")
    eptm.vert_df.loc[eptm.active_verts, eptm.coords] = pos.reshape((-1, eptm.dim))
    geom.update_all(eptm)


class EulerSolver:
    """Explicit Euler solver



    """

    def __init__(
        self,
        eptm,
        geom,
        model,
        history=None,
        auto_reconnect=False,
        manager=None,
        bounds=None,
        with_t1=False,
        with_t3=False,
        box_viscosity=None,
        box="isotropic",
    ):
        """creates an instance of EulerSolver

        Parameters
        ----------
        eptm : a :class:`tyssue.Epithelium` instance
        geom : a Geometry class
        model : a Model class
        history : a :class:`tyssue.History` or :class:`tyssue.Hdf5History` instance
        auto_reconnect : bool
            if True, will automatically perform reconnections, default False
        manager : a :class:`tyssue.EventManager` instance
        bounds : tuple of (min, max),
            bonds the displacement of the vertices at each time step
        with_t1 : bool
            deprecated, has no effect (use `auto_reconnect`)
        with_t3 : bool
            if True, will automatically perform type 3 transitions (see
            :func:`tyssue.behaviors.sheet.basic_events.t3`), default False.
            Only for :class:`Sheet` objects.
        box_viscosity : float, optional
            for a periodic epithelium, if given, the box period(s) also
            relax, with `dL/dt = -dE/dL / box_viscosity`. The vertices are
            scaled with the box (affine deformation).
        box : {"isotropic", "anisotropic"}, default "isotropic"
            with `box_viscosity`, whether the box keeps its aspect ratio or
            each periodic axis relaxes on its own

        """
        if box not in ("isotropic", "anisotropic"):
            raise ValueError(f"box must be 'isotropic' or 'anisotropic', not {box}")
        self.box_viscosity = box_viscosity
        self.box = box

        self._set_pos = set_pos
        if with_t1:
            warnings.warn("with_t1 is deprecated and has no effect")
            # self._set_pos = auto_t1(self._set_pos)

        self.eptm = eptm
        self.geom = geom
        self.model = model
        if history is None:
            self.history = History(eptm)
        else:
            self.history = history
        self.prev_t = 0

        if auto_reconnect:
            if manager is None:
                manager = EventManager()
            if not "reconnect" in [n[0].__name__ for n in manager.next]:
                manager.append(reconnect)

        if with_t3:
            if not isinstance(eptm, Sheet):
                raise ValueError("with_t3 is only implemented for Sheet objects")
            if manager is None:
                # t3 runs from the first step, in place of the placeholder wait
                manager = EventManager()
                manager.current.clear()
                manager.current.append((t3, {}))
            elif not "t3" in [n[0].__name__ for n in manager.next]:
                manager.append(t3)

        self.manager = manager
        self.bounds = bounds

    @property
    def current_pos(self):
        return self.eptm.vert_df.loc[
            self.eptm.active_verts, self.eptm.coords
        ].values.ravel()

    def set_pos(self, pos):
        """Updates the eptm vertices position
        """
        return self._set_pos(self.eptm, self.geom, pos)

    def record(self, t):
        self.history.record(time_stamp=t)

    def solve(self, tf, dt, on_topo_change=None, topo_change_args=()):
        """Solves the system of differential equations from the current time
        to tf with steps of dt with a forward Euler method.

        Parameters
        ----------
        tf : float, final time when we stop solving
        dt : float, time step
        on_topo_change : function, optional, default None
             function of `self.eptm`
        topo_change_args : tuple, arguments passed to `on_topo_change`

        """
        self.eptm.settings["dt"] = dt
        for t in np.arange(self.prev_t, tf + dt, dt):
            pos = self.current_pos
            dot_r = self.ode_func(t, pos)
            if self.bounds is not None:
                dot_r = np.clip(dot_r, *self.bounds)
            pos = pos + dot_r * dt
            if self.box_viscosity is not None and self.eptm.settings.get(
                "boundaries"
            ):
                pos = self._relax_box(pos, dt)
            self.set_pos(pos)
            self.prev_t = t
            if self.manager is not None:
                self.execute_events()

            if self.eptm.topo_changed:
                log.info("Topology changed")
                if on_topo_change is not None:
                    on_topo_change(*topo_change_args)
                self.eptm.topo_changed = False
            self.record(t)

            if t == tf:
                self.history.update_datasets()

    def execute_events(self):
        """Executes the manager's current events, then updates the geometry.

        The update is skipped only when all the events are in
        `MESH_FLAGGING_EVENTS`, the geometry's `update_all` is idempotent, and
        the events changed neither positions nor topology.
        """
        eptm = self.eptm
        names = {behavior.__name__ for behavior, _ in self.manager.current}
        can_skip = names <= MESH_FLAGGING_EVENTS and getattr(
            self.geom, "idempotent_update", False
        )
        if can_skip:
            signature = topology_signature(eptm)
            positions = self._positions()
        previous = getattr(eptm, "network_changed", False)
        eptm.network_changed = False
        self.manager.execute(eptm)
        flagged = eptm.network_changed
        eptm.network_changed = previous or flagged
        if (
            not can_skip
            or flagged
            or topology_signature(eptm) != signature
            or not np.array_equal(self._positions(), positions)
        ):
            self.geom.update_all(eptm)
        self.manager.update()

    def _positions(self):
        # column by column, faster than vert_df[coords]
        return np.column_stack(
            [self.eptm.vert_df[c].to_numpy() for c in self.eptm.coords]
        )

    def _relax_box(self, pos, dt):
        """Moves the box period(s) by one Euler step, and scales the new
        vertex positions `pos` (not yet set) with it.
        """
        eptm = self.eptm
        isotropic = self.box == "isotropic"
        axes = list(eptm.settings["boundaries"])
        lengths = box_lengths(eptm, axes)
        grad = box_gradient(
            eptm, self.geom, self.model, isotropic=isotropic, affine=True
        )
        if isotropic:
            ratio = 1 - dt * grad[0] / self.box_viscosity / lengths[0]
            new_lengths = lengths * ratio
        else:
            new_lengths = lengths - dt * grad / self.box_viscosity
        pos = pos.reshape((-1, eptm.dim)).copy()
        for k, u in enumerate(axes):
            lo = eptm.settings["boundaries"][u][0]
            i = eptm.coords.index(u)
            pos[:, i] = lo + (pos[:, i] - lo) * new_lengths[k] / lengths[k]
        set_box(eptm, new_lengths, axes)
        return pos.ravel()

    def ode_func(self, t, pos):
        """Computes the models' gradient.


        Returns
        -------
        dot_r : 1D np.ndarray of shape (self.eptm.Nv * self.eptm.dim, )
        """

        grad_U = self.model.compute_gradient(self.eptm).loc[self.eptm.active_verts]
        return (
            -grad_U.values
            / self.eptm.vert_df.loc[self.eptm.active_verts, "viscosity"].values[:, None]
        ).ravel()

class IVPSolver:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            """It is not yet clear how to use scipy's `solve_ivp` with topology changes

Previous attempts where made but turned out to be clumsy..."""
        )
