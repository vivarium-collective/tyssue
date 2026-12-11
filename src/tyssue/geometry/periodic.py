"""Periodic boundary conditions and flat walls, for every geometry.

A tissue is made periodic along some axes by setting::

    eptm.settings["boundaries"] = {"x": [lo, hi], ...}

Positions in `vert_df` are kept wrapped in the box. Each geometry update
writes the edge columns `s*`, `t*` (and so `f*`, `c*`, `r*`) in a frame
unwrapped for each cell (each face when there is no cell level), so every
difference-based geometry and gradient works unchanged. Each cell must lie
within half a period of its center (its circular mean), e.g. cells and edges
shorter than half a period.

The axes that are not periodic can be closed by flat walls::

    eptm.settings["walls"] = {"y": [lo, hi]}

and a `vert_df["wall_y"]` integer column, -1 for the vertices on the low wall,
+1 on the high wall and 0 elsewhere. Wall vertices are kept on their wall by
the geometry update (:func:`snap_to_walls`) and slide along it, because the
models' gradients have their wall-normal component set to zero
(:func:`constrain_gradient`).
"""

import inspect
import logging
import warnings
from contextlib import contextmanager
from functools import wraps

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

__all__ = [
    "is_periodic",
    "has_walls",
    "wrap",
    "minimum_image",
    "update_periodic_dcoords",
    "recentered",
    "periodic_local",
    "constrain_gradient",
    "snap_to_walls",
    "mark_walls",
    "update_wall_flags",
    "box_lengths",
    "set_box",
    "box_gradient",
]


def is_periodic(eptm):
    """True if `eptm.settings["boundaries"]` defines at least one periodic axis."""
    return bool(eptm.settings.get("boundaries"))


def has_walls(eptm):
    """True if `eptm.settings["walls"]` defines at least one wall axis."""
    return bool(eptm.settings.get("walls"))


def _check_box(eptm):
    boundaries = eptm.settings.get("boundaries") or {}
    walls = eptm.settings.get("walls") or {}
    both = set(boundaries) & set(walls)
    if both:
        raise ValueError(
            f"Axes {sorted(both)} are both periodic and walls, choose one"
        )
    for u, (lo, hi) in {**boundaries, **walls}.items():
        if u not in eptm.coords:
            raise ValueError(f"Box axis {u} is not one of {eptm.coords}")
        if hi <= lo:
            raise ValueError(f"Box axis {u} has an empty range [{lo}, {hi}]")
    if (
        eptm.settings.get("geometry") == "flat"
        and eptm.settings.get("height_axis", "z") in boundaries
    ):
        raise ValueError("The height axis of a flat sheet can not be periodic")


def wrap(eptm):
    """Wraps the vertex positions in the periodic box, in place."""
    for u, (lo, hi) in (eptm.settings.get("boundaries") or {}).items():
        x = eptm.vert_df[u].to_numpy(dtype=float)
        eptm.vert_df[u] = lo + np.mod(x - lo, hi - lo)


def minimum_image(values, eptm, coords=None):
    """Applies the minimum image convention to an array of vectors.

    Parameters
    ----------
    values : array-like of shape (n, len(coords))
        vectors, e.g. differences of positions
    eptm : the epithelium, giving the periodic box
    coords : list of str, default `eptm.coords`
        the axes of the columns of `values`

    Returns
    -------
    image : np.ndarray, the shortest periodic image of each vector
    """
    coords = eptm.coords if coords is None else coords
    image = np.array(values, dtype=float, copy=True)
    for u, (lo, hi) in (eptm.settings.get("boundaries") or {}).items():
        if u not in coords:
            continue
        k = coords.index(u)
        period = hi - lo
        image[:, k] -= period * np.round(image[:, k] / period)
    return image


def _group_key(eptm):
    if "cell" in eptm.edge_df.columns and "cell" in eptm.datasets:
        return "cell"
    return "face"


def update_periodic_dcoords(eptm):
    """Updates the edge coordinates of a periodic or walled epithelium.

    * wraps the vertices in the box and snaps the wall vertices on their wall
    * `s*` and `t*` are unwrapped consistently for each cell (or face, for a
      sheet), around its circular mean, so centroids, areas, volumes and
      their gradients are those of the unwrapped cell, and `d* = t* - s*`
    * the `at_<u>_boundary` columns of the edges, faces (and cells) flag the
      elements crossing the box along `u`
    """
    _check_box(eptm)
    wrap(eptm)
    snap_to_walls(eptm)

    coords = eptm.coords
    pos = eptm.vert_df[coords]
    srce = eptm.upcast_srce(pos).to_numpy(dtype=float)
    trgt = eptm.upcast_trgt(pos).to_numpy(dtype=float)
    raw = trgt - srce
    dpos = minimum_image(raw, eptm)

    boundaries = eptm.settings.get("boundaries") or {}
    if boundaries:
        key = _group_key(eptm)
        groups = eptm.edge_df[key].to_numpy()
        _, inverse = np.unique(groups, return_inverse=True)
        inverse = inverse.ravel()
        # reference point of each cell: its circular mean along the periodic
        # axes, so a cell can span up to almost a full period
        ref = srce.copy()
        for u, (lo, hi) in boundaries.items():
            k = coords.index(u)
            angle = 2 * np.pi * (srce[:, k] - lo) / (hi - lo)
            cos = np.bincount(inverse, weights=np.cos(angle))
            sin = np.bincount(inverse, weights=np.sin(angle))
            mean = np.mod(np.arctan2(sin, cos), 2 * np.pi)[inverse]
            ref[:, k] = lo + (hi - lo) * mean / (2 * np.pi)
        srce = ref + minimum_image(srce - ref, eptm)
        trgt = ref + minimum_image(trgt - ref, eptm)
        short = dpos
        dpos = trgt - srce
        # a cell longer than about half a period is unwrapped across the box:
        # its edges are then not their minimum image any more
        scale = max(hi - lo for lo, hi in boundaries.values())
        torn = np.abs(dpos - short).max(axis=1) > 1e-9 * scale
        if torn.any():
            warnings.warn(
                f"{np.unique(groups[torn]).size} {key}(s) span more than about "
                "half a period and are unwrapped across the box: their geometry "
                "is wrong. Use a larger box, or smaller cells.",
                RuntimeWarning,
                stacklevel=2,
            )

    eptm.edge_df[["s" + c for c in coords]] = srce
    eptm.edge_df[["t" + c for c in coords]] = trgt
    eptm.edge_df[eptm.dcoords] = dpos

    for u in boundaries:
        k = coords.index(u)
        crossing = np.abs(dpos[:, k] - raw[:, k]) > 0
        eptm.edge_df[f"at_{u}_boundary"] = crossing
        for element in ("face", "cell"):
            if element in eptm.edge_df.columns and element in eptm.datasets:
                df = eptm.datasets[element]
                df[f"at_{u}_boundary"] = (
                    eptm.edge_df.groupby(element)[f"at_{u}_boundary"]
                    .any()
                    .reindex(df.index, fill_value=False)
                )


# Walls


def snap_to_walls(eptm):
    """Puts the wall vertices exactly on their wall, in place."""
    for u, (lo, hi) in (eptm.settings.get("walls") or {}).items():
        col = f"wall_{u}"
        if col not in eptm.vert_df.columns:
            continue
        flag = eptm.vert_df[col].to_numpy()
        if not flag.any():
            continue
        x = eptm.vert_df[u].to_numpy(dtype=float, copy=True)
        x[flag < 0] = lo
        x[flag > 0] = hi
        eptm.vert_df[u] = x


def constrain_gradient(eptm, grad):
    """Sets to zero the wall-normal component of the wall vertices gradient.

    `grad` is a DataFrame indexed like `vert_df` with `g<u>` columns, it is
    modified in place and returned. Does nothing without walls.
    """
    walls = eptm.settings.get("walls")
    if not walls:
        return grad
    for u in walls:
        col = f"wall_{u}"
        if col not in eptm.vert_df.columns:
            continue
        on_wall = (eptm.vert_df[col] != 0).reindex(grad.index, fill_value=False)
        if on_wall.any():
            grad.loc[on_wall.to_numpy(), "g" + u] = 0.0
    return grad


def mark_walls(eptm, walls=None, tol=1e-6):
    """Sets the `wall_<u>` vertex flags from the vertex positions.

    Parameters
    ----------
    eptm : the epithelium
    walls : dict, optional
        `{"y": [lo, hi]}`, stored in `eptm.settings["walls"]`. By default
        the current `eptm.settings["walls"]`.
    tol : float
        vertices closer than `tol` times the box width to a wall are on it
    """
    if walls is not None:
        eptm.settings["walls"] = {u: list(b) for u, b in walls.items()}
    for u, (lo, hi) in (eptm.settings.get("walls") or {}).items():
        x = eptm.vert_df[u].to_numpy(dtype=float)
        eps = tol * (hi - lo)
        flag = np.zeros(x.shape, dtype=int)
        flag[np.abs(x - lo) <= eps] = -1
        flag[np.abs(x - hi) <= eps] = 1
        eptm.vert_df[f"wall_{u}"] = flag
    snap_to_walls(eptm)


def update_wall_flags(eptm):
    """Keeps the wall flags of a sheet consistent after a topology change.

    A wall vertex must be on the border of the tissue. Flagged vertices that
    are not on a free edge anymore are unflagged, and unflagged border
    vertices whose free-edge neighbours are all on the same wall are flagged.
    Only for 2D sheets (no cell level).
    """
    walls = eptm.settings.get("walls")
    if not walls or "cell" in eptm.datasets or "opposite" not in eptm.edge_df:
        return
    edge_df, vert_df = eptm.edge_df, eptm.vert_df
    free = edge_df["opposite"].to_numpy() < 0
    srce = edge_df["srce"].to_numpy()[free]
    trgt = edge_df["trgt"].to_numpy()[free]
    border = np.isin(vert_df.index.to_numpy(), np.concatenate([srce, trgt]))
    for u in walls:
        col = f"wall_{u}"
        if col not in vert_df.columns:
            continue
        flag = vert_df[col].to_numpy(copy=True)
        flag[~border] = 0
        # border vertices between two vertices of the same wall
        nb = pd.DataFrame(
            {
                "vert": np.concatenate([srce, trgt]),
                "flag": vert_df[col].reindex(np.concatenate([trgt, srce])).to_numpy(),
            }
        ).groupby("vert")["flag"]
        lo, hi, size = nb.min(), nb.max(), nb.size()
        same = lo[(lo == hi) & (lo != 0) & (size >= 2)]
        pos = vert_df.index.get_indexer(same.index)
        keep = (pos >= 0) & (flag[np.clip(pos, 0, None)] == 0)
        flag[pos[keep]] = same.to_numpy()[keep]
        vert_df[col] = flag


def _inherit_wall_flags(eptm, target, sources):
    """Gives `target` the first non zero wall flag of the `sources` vertices."""
    for u in eptm.settings.get("walls") or {}:
        col = f"wall_{u}"
        if col not in eptm.vert_df.columns:
            continue
        flags = eptm.vert_df.loc[list(sources), col].to_numpy()
        nonzero = flags[flags != 0]
        eptm.vert_df.loc[target, col] = int(nonzero[0]) if nonzero.size else 0


# Recentring for topology changes


def _update_centroids(eptm):
    """dcoords and face (and cell) centroids, enough for the topology functions."""
    from .base_geometry import BaseGeometry

    BaseGeometry.update_dcoords(eptm)
    BaseGeometry.update_centroid(eptm)
    if "cell" in eptm.datasets and "cell" in eptm.edge_df.columns:
        scoords = ["s" + c for c in eptm.coords]
        eptm.cell_df[eptm.coords] = eptm.edge_df.groupby("cell")[scoords].mean()


@contextmanager
def recentered(eptm, geom=None, point=None):
    """Context in which the periodic box is centred on `point`.

    The vertices are wrapped in the shifted box and the geometry updated
    (with `geom.update_all` if given, else only the edge coordinates and
    centroids), so that the code inside can use raw `vert_df` positions
    around `point`. The box is restored on exit, even after an exception, and
    the vertices wrapped back in it (the geometry is updated again if `geom`
    is given).

    Parameters
    ----------
    eptm : the epithelium
    geom : a geometry class, optional
    point : sequence or dict of coordinates, the new box center
    """
    boundaries = eptm.settings.get("boundaries")
    if not boundaries:
        yield
        return
    saved = {u: list(b) for u, b in boundaries.items()}
    if not isinstance(point, dict):
        point = dict(zip(eptm.coords, np.asarray(point, dtype=float)))
    for u, (lo, hi) in saved.items():
        half = (hi - lo) / 2
        boundaries[u] = [point[u] - half, point[u] + half]
    try:
        if geom is not None:
            geom.update_all(eptm)
        else:
            _update_centroids(eptm)
        yield
    finally:
        for u, b in saved.items():
            boundaries[u] = b
        wrap(eptm)
        if geom is not None:
            geom.update_all(eptm)


def _element_vertex(eptm, kind, element):
    if kind == "vert":
        return element
    if kind == "edge":
        return eptm.edge_df.loc[element, "srce"]
    edges = eptm.edge_df[eptm.edge_df[kind] == element]
    if not len(edges):
        return None
    return edges["srce"].iloc[0]


def periodic_local(kind, default_geom=None):
    """Decorator for topology functions working around one element.

    The decorated function must take the epithelium and the element index
    as its first two arguments. For a periodic epithelium, it runs in a box
    centred on the element (see :func:`recentered`), so it can use raw vertex
    positions. Without boundaries, or when already called from a decorated
    function, it is called directly. Wall flags of sheets are updated
    afterwards.

    Parameters
    ----------
    kind : {"vert", "edge", "face", "cell"}, the kind of element
    default_geom : geometry class used when the function takes none
    """

    def decorator(func):
        sig = inspect.signature(func)

        @wraps(func)
        def wrapper(eptm, element, *args, **kwargs):
            local = is_periodic(eptm) and not getattr(eptm, "_pbc_local", False)
            if not local:
                out = func(eptm, element, *args, **kwargs)
                if has_walls(eptm) and not getattr(eptm, "_pbc_local", False):
                    update_wall_flags(eptm)
                return out
            geom = sig.bind_partial(eptm, element, *args, **kwargs).arguments.get(
                "geom", default_geom
            )
            vert = _element_vertex(eptm, kind, element)
            if vert is None:
                return func(eptm, element, *args, **kwargs)
            point = eptm.vert_df.loc[vert, eptm.coords].to_numpy(dtype=float)
            eptm._pbc_local = True
            try:
                with recentered(eptm, geom, point):
                    out = func(eptm, element, *args, **kwargs)
            finally:
                eptm._pbc_local = False
            if has_walls(eptm):
                update_wall_flags(eptm)
            return out

        wrapper.__signature__ = sig
        return wrapper

    return decorator


# Box size


def box_lengths(eptm, axes=None):
    """Periods of the box along `axes` (default: all periodic axes)."""
    boundaries = eptm.settings.get("boundaries") or {}
    axes = list(boundaries) if axes is None else axes
    return np.array([boundaries[u][1] - boundaries[u][0] for u in axes], dtype=float)


def set_box(eptm, lengths, axes=None, affine=False):
    """Sets the periods of the box, keeping its lower bounds.

    If `affine` is True, the vertices are scaled along each axis
    with the box, from its lower bound. The geometry is not updated.
    """
    boundaries = eptm.settings["boundaries"]
    axes = list(boundaries) if axes is None else axes
    lengths = np.broadcast_to(np.asarray(lengths, dtype=float), (len(axes),))
    for u, length in zip(axes, lengths):
        lo, hi = boundaries[u]
        if affine:
            eptm.vert_df[u] = lo + (eptm.vert_df[u] - lo) * length / (hi - lo)
        boundaries[u] = [lo, lo + float(length)]


def box_gradient(
    eptm, geom, model, isotropic=True, step=1e-4, affine=False, energy=None
):
    """Finite-difference derivative of the energy w/r to the box size.

    Parameters
    ----------
    eptm, geom, model : epithelium, geometry and model
    isotropic : bool, default True
        if True, returns a single value, the derivative w/r to the period of
        the first periodic axis, the others keeping their ratio to it.
        Else, one value per periodic axis.
    step : float, the box increment
    affine : bool, default False
        if True, the vertices are scaled with the box, else they stay put
    energy : float, optional, the current energy if already computed

    The epithelium is left as it was, with an updated geometry.
    """
    axes = list(eptm.settings["boundaries"])
    lengths = box_lengths(eptm, axes)
    saved_pos = eptm.vert_df[eptm.coords].copy()
    e0 = model.compute_energy(eptm) if energy is None else energy
    if isotropic:
        directions = [lengths / lengths[0]]
    else:
        directions = list(np.eye(len(axes)))
    grad = []
    try:
        for direction in directions:
            set_box(eptm, lengths + step * direction, axes, affine=affine)
            geom.update_all(eptm)
            grad.append((model.compute_energy(eptm) - e0) / step)
            set_box(eptm, lengths, axes)
            eptm.vert_df[eptm.coords] = saved_pos
    finally:
        set_box(eptm, lengths, axes)
        eptm.vert_df[eptm.coords] = saved_pos
        geom.update_all(eptm)
    return np.array(grad)
