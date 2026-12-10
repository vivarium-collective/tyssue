import numpy as np
import pandas as pd

from ..config.geometry import bulk_spec, planar_spec
from .utils import make_df

"""
Generate datasets and epithelia from Voronoi tessalations
-------------------------
"""


def from_3d_voronoi(voro):
    """Creates 3D (bulk geometry) datasets from a Voronoï  tessalation

    Parameters
    ----------
    voro: a :class:`scipy.spatial.Voronoi` object

    Returns
    -------
    datasets: dict
      datasets suitable for :class:`Epithelium` implementation

    Notes
    -----
    It is important to reset the index of the created epithelium after creation

    Example
    -------

        cells = hexa_grid3d(3, 3, 3)
        datasets = from_3d_voronoi(Voronoi(cells))
        bulk = Epithelium('bulk', datasets)
        bulk.reset_topo()
        bulk.reset_index(order=True)
        bulk.sanitize()

    """

    specs3d = bulk_spec()

    el_idx = []
    n_single_faces = len(voro.ridge_vertices)

    for f_idx, (rv, rp) in enumerate(zip(voro.ridge_vertices, voro.ridge_points)):

        if -1 in rv:
            continue
        face_verts = voro.vertices[rv]
        f_center = face_verts.mean(axis=0)
        c0 = voro.points[rp[0]]
        ctof = f_center - c0

        for rv0, rv1 in zip(rv, np.roll(rv, 1, axis=0)):
            fv0 = voro.vertices[rv0]
            fv1 = voro.vertices[rv1]
            edge_v = fv1 - fv0
            fto0 = fv0 - f_center
            normal = np.cross(fto0, edge_v)
            dotp = np.dot(ctof, normal)
            if np.sign(dotp) > 0:
                el_idx.append([rv0, rv1, f_idx, rp[0]])
                el_idx.append([rv1, rv0, f_idx + n_single_faces, rp[1]])
            else:
                el_idx.append([rv1, rv0, f_idx, rp[0]])
                el_idx.append([rv0, rv1, f_idx + n_single_faces, rp[1]])

    el_idx = np.array(el_idx)

    coords = ["x", "y", "z"]
    edge_idx = pd.Index(range(el_idx.shape[0]), name="edge")
    edge_df = make_df(edge_idx, specs3d["edge"])

    for i, elem in enumerate(["srce", "trgt", "face", "cell"]):
        edge_df[elem] = el_idx[:, i]

    vert_idx = pd.Index(range(voro.vertices.shape[0]), name="vert")
    vert_df = make_df(vert_idx, specs3d["vert"])
    vert_df[coords] = voro.vertices
    included_verts = edge_df["srce"].unique()
    vert_df = vert_df.loc[included_verts].copy()

    cell_idx = pd.Index(range(voro.points.shape[0]), name="cell")
    cell_df = make_df(cell_idx, specs3d["cell"])
    cell_df[coords] = voro.points
    included_cells = edge_df["cell"].unique()
    cell_df = cell_df.loc[included_cells].copy()

    included_faces = edge_df["face"].unique()
    face_df = make_df(included_faces, specs3d["face"])
    edge_df.sort_values(by="cell", inplace=True)

    datasets = {"vert": vert_df, "edge": edge_df, "face": face_df, "cell": cell_df}
    return datasets


def from_2d_voronoi(voro, specs=None):
    """Creates 2D (sheet geometry) datasets from a Voronoï  tessalation

    Parameters
    ----------
    voro: a :class:`scipy.spatial.Voronoi` object

    Returns
    -------
    datasets: dict
      datasets suitable for :class:`Epithelium` implementation

    """
    if specs is None:
        specs = planar_spec()
    el_idx = []

    for rv, rp in zip(voro.ridge_vertices, voro.ridge_points):

        if -1 in rv:
            continue
        f_center = voro.points[rp[0]]
        for rv0, rv1 in zip(rv, np.roll(rv, 1, axis=0)):
            fv0 = voro.vertices[rv0]
            fv1 = voro.vertices[rv1]
            edge_v = fv1 - fv0
            fto0 = fv0 - f_center
            # z component of the 2D cross product
            normal = fto0[0] * edge_v[1] - fto0[1] * edge_v[0]
            if np.sign(normal) > 0:
                el_idx.append([rv0, rv1, rp[0]])
            else:
                el_idx.append([rv0, rv1, rp[1]])

    el_idx = np.array(el_idx)
    coords = ["x", "y"]
    edge_idx = pd.Index(range(el_idx.shape[0]), name="edge")
    edge_df = make_df(edge_idx, specs["edge"])

    for i, elem in enumerate(["srce", "trgt", "face"]):
        edge_df[elem] = el_idx[:, i]

    vert_idx = pd.Index(range(voro.vertices.shape[0]), name="vert")
    vert_df = make_df(vert_idx, specs["vert"])

    vert_df[coords] = voro.vertices

    face_idx = pd.Index(range(voro.points.shape[0]), name="face")
    face_df = make_df(face_idx, specs["face"])
    face_df[coords] = voro.points

    datasets = {"vert": vert_df, "edge": edge_df, "face": face_df}
    return datasets


_AXES = ("x", "y", "z")


def _periodic_axes(periodic, coords):
    """Normalizes `periodic` (None, True, "xy", ["x", "y"]...) to a list of axes."""
    if periodic is None or periodic is False:
        return []
    if periodic is True:
        return list(coords)
    axes = list(periodic)
    unknown = [u for u in axes if u not in coords]
    if unknown:
        raise ValueError(f"Periodic axes {unknown} are not in {coords}")
    return [u for u in coords if u in axes]


def _wall_axes(walls, coords, periodic):
    """Normalizes `walls` (True, False, None, "y", ["y", "z"]...) to the list
    of the non-periodic axes of `coords` closed by walls."""
    free = [u for u in coords if u not in periodic]
    if walls is True:
        return free
    if walls is None or walls is False:
        return []
    axes = list(walls)
    wrong = [u for u in axes if u not in free]
    if wrong:
        raise ValueError(
            f"Wall axes {wrong} must be non periodic axes of {coords}, not {periodic}"
        )
    return [u for u in free if u in axes]


def _merge_points(pos, lower, lengths, periodic_mask, tol):
    """Labels the points of `pos` that are within `tol` of each other,
    accounting for periodicity along the axes of `periodic_mask`."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    shifted = np.empty_like(pos)
    boxsize = np.empty(pos.shape[1])
    for k in range(pos.shape[1]):
        if periodic_mask[k]:
            x = np.mod(pos[:, k] - lower[k], lengths[k])
            x[x >= lengths[k]] = 0.0
            shifted[:, k] = x
            boxsize[k] = lengths[k]
        else:
            x = pos[:, k] - pos[:, k].min()
            shifted[:, k] = x
            # large enough for the topology to stay open
            boxsize[k] = 4 * (x.max() + lengths[k]) + 1.0
    tree = cKDTree(shifted, boxsize=boxsize)
    pairs = tree.query_pairs(r=tol, output_type="ndarray")
    n = pos.shape[0]
    graph = coo_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)
    )
    _, labels = connected_components(graph, directed=False)
    return labels


def _ordered(vertices, center, normal=None):
    """Indices ordering the vertices of a convex polygon counter-clockwise
    around `center` (seen from the tip of `normal` in 3D)."""
    rel = vertices - center
    if normal is None:
        angles = np.arctan2(rel[:, 1], rel[:, 0])
    else:
        normal = normal / np.linalg.norm(normal)
        e1 = rel[np.argmax(np.linalg.norm(rel, axis=1))]
        e1 = e1 - np.dot(e1, normal) * normal
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(normal, e1)
        angles = np.arctan2(rel @ e2, rel @ e1)
    return np.argsort(angles)


def from_periodic_voronoi(
    points, bounds, periodic=None, specs=None, tol=1e-6, walls=True
):
    """Creates a 2D sheet or a 3D bulk tissue from the Voronoi tessellation
    of `points` in a box, periodic along some axes. Along the others, the
    tissue ends at the bounds, with a free border or closed by a flat wall.

    The points are tiled across the periodic images and mirrored across the
    bounds of the other axes, so the Voronoi ridges fall exactly on those
    bounds. Only the cells of the original points are kept, and the periodic
    images of their vertices are merged.

    Parameters
    ----------
    points : np.ndarray of shape (n, 2) or (n, 3)
        the cell centers, a 2D sheet is created from 2D points and a bulk
        tissue from 3D points
    bounds : dict
        `{"x": [lo, hi], "y": [lo, hi], ...}` for every axis
    periodic : str, list or bool, optional
        the periodic axes, e.g. "x", "xy" or ["x", "z"]; True for all of them.
    specs : dict, optional
        the specs to update with the box settings, by default
        :func:`tyssue.config.geometry.planar_spec` in 2D and
        :func:`tyssue.config.geometry.bulk_spec` in 3D
    tol : float, default 1e-6
        relative tolerance (to the largest box length) for merging vertices
        and finding the wall vertices
    walls : bool, str or list, default True
        the non periodic axes closed by flat walls: True for all of them,
        False (or None) for none, or e.g. "z" or ["y", "z"]. Along the other
        non periodic axes, the tissue has a free border at the bounds.

    Returns
    -------
    datasets : dict of DataFrames
        the vertex, edge, face (and cell) datasets
    specs : dict
        the specs, with `settings["boundaries"]` for the periodic axes and
        `settings["walls"]` for the wall axes, and a `wall_<u>` vertex column
        per wall axis (-1 on the low wall, 1 on the high wall, 0 elsewhere)

    Example
    -------
    ::

        points = np.random.random((100, 2)) * 10
        datasets, specs = from_periodic_voronoi(
            points, {"x": [0, 10], "y": [0, 10]}, periodic="x"
        )
        sheet = Sheet("strip", datasets, specs)

        # the same strip with free borders along y
        datasets, specs = from_periodic_voronoi(
            points, {"x": [0, 10], "y": [0, 10]}, periodic="x", walls=False
        )
    """
    import itertools

    from scipy.spatial import Voronoi

    points = np.array(points, dtype=float, copy=True)
    dim = points.shape[1]
    if dim not in (2, 3):
        raise ValueError("points must be 2D or 3D")
    coords = list(_AXES[:dim])
    missing = [u for u in coords if u not in bounds]
    if missing:
        raise ValueError(f"No bounds for axes {missing}")
    periodic = _periodic_axes(periodic, coords)
    walls = _wall_axes(walls, coords, periodic)
    lower = np.array([bounds[u][0] for u in coords], dtype=float)
    upper = np.array([bounds[u][1] for u in coords], dtype=float)
    lengths = upper - lower
    if np.any(lengths <= 0):
        raise ValueError("Empty bounds")
    is_periodic = np.array([u in periodic for u in coords])

    for k in range(dim):
        if is_periodic[k]:
            points[:, k] = lower[k] + np.mod(points[:, k] - lower[k], lengths[k])
        elif np.any((points[:, k] <= lower[k]) | (points[:, k] >= upper[k])):
            raise ValueError(f"Points must be strictly between the {coords[k]} bounds")

    options = []
    for k in range(dim):
        if is_periodic[k]:
            options.append([("shift", 0.0), ("shift", -lengths[k]), ("shift", lengths[k])])
        else:
            options.append([("shift", 0.0), ("mirror", lower[k]), ("mirror", upper[k])])
    images = []
    for combo in itertools.product(*options):
        image = points.copy()
        for k, (kind, value) in enumerate(combo):
            if kind == "shift":
                image[:, k] += value
            else:
                image[:, k] = 2 * value - image[:, k]
        images.append(image)
    all_points = np.concatenate(images)
    voro = Voronoi(all_points)
    n_cells = points.shape[0]

    # polygons as lists of Voronoi vertices, with their cell
    polygons, poly_cells = [], []
    if dim == 2:
        for i in range(n_cells):
            region = voro.regions[voro.point_region[i]]
            if not region or -1 in region:
                raise ValueError("Unbounded cell, check the bounds")
            region = np.asarray(region)
            order = _ordered(voro.vertices[region], points[i])
            polygons.append(region[order])
            poly_cells.append(i)
    else:
        for (p0, p1), ridge in zip(voro.ridge_points, voro.ridge_vertices):
            for cell, other in ((p0, p1), (p1, p0)):
                if cell >= n_cells:
                    continue
                if -1 in ridge:
                    raise ValueError("Unbounded cell, check the bounds")
                ridge = np.asarray(ridge)
                face_verts = voro.vertices[ridge]
                order = _ordered(
                    face_verts,
                    face_verts.mean(axis=0),
                    all_points[other] - all_points[cell],
                )
                polygons.append(ridge[order])
                poly_cells.append(cell)

    used = np.unique(np.concatenate(polygons))
    abs_tol = tol * lengths.max()
    labels = _merge_points(
        voro.vertices[used], lower, lengths, is_periodic, abs_tol
    )
    relabel = np.full(voro.vertices.shape[0], -1)
    relabel[used] = labels
    n_verts = labels.max() + 1
    _, first = np.unique(labels, return_index=True)
    vert_pos = voro.vertices[used][first]
    for k in range(dim):
        if is_periodic[k]:
            vert_pos[:, k] = lower[k] + np.mod(vert_pos[:, k] - lower[k], lengths[k])

    edges = []
    face = 0
    face_cells = []
    for polygon, cell in zip(polygons, poly_cells):
        verts = relabel[polygon]
        # drop the zero length edges left by merged vertices
        keep = verts != np.roll(verts, -1)
        verts = verts[keep]
        if verts.size < 3:
            continue
        for srce, trgt in zip(verts, np.roll(verts, -1)):
            edges.append((srce, trgt, face, cell))
        face_cells.append(cell)
        face += 1
    edges = np.array(edges, dtype=int)

    if specs is None:
        specs = planar_spec() if dim == 2 else bulk_spec()
    else:
        specs = {key: dict(value) for key, value in specs.items()}
    for u in walls:
        specs["vert"][f"wall_{u}"] = 0
    specs["settings"] = dict(specs.get("settings", {}))
    if periodic:
        specs["settings"]["boundaries"] = {
            u: [float(bounds[u][0]), float(bounds[u][1])] for u in periodic
        }
    if walls:
        specs["settings"]["walls"] = {
            u: [float(bounds[u][0]), float(bounds[u][1])] for u in walls
        }

    vert_df = make_df(pd.Index(range(n_verts), name="vert"), specs["vert"])
    vert_df[coords] = vert_pos
    for u in walls:
        k = coords.index(u)
        eps = tol * lengths[k] * 10
        flag = np.zeros(n_verts, dtype=int)
        flag[np.abs(vert_pos[:, k] - lower[k]) <= eps] = -1
        flag[np.abs(vert_pos[:, k] - upper[k]) <= eps] = 1
        vert_df[f"wall_{u}"] = flag
        vert_df.loc[flag < 0, u] = lower[k]
        vert_df.loc[flag > 0, u] = upper[k]

    edge_df = make_df(pd.Index(range(edges.shape[0]), name="edge"), specs["edge"])
    edge_df["srce"] = edges[:, 0]
    edge_df["trgt"] = edges[:, 1]
    edge_df["face"] = edges[:, 2]

    face_df = make_df(pd.Index(range(face), name="face"), specs["face"])
    datasets = {"vert": vert_df, "edge": edge_df, "face": face_df}
    if dim == 2:
        face_df[coords] = points[face_cells]
    else:
        edge_df["cell"] = edges[:, 3]
        cell_df = make_df(pd.Index(range(n_cells), name="cell"), specs["cell"])
        cell_df[coords] = points
        datasets["cell"] = cell_df
        face_df[coords] = (
            pd.DataFrame(vert_pos[edges[:, 0]], columns=coords)
            .groupby(edges[:, 2])
            .mean()
            .to_numpy()
        )
    return datasets, specs


def periodic_cylinder(num_t, num_z, radius=1.0, distz=None, noise=None):
    """Creates an infinite tube around the z axis, periodic along z.

    The cells are the Voronoi tessellation of a periodic hexagonal grid in
    the (radius * theta, z) plane, mapped on the cylinder.

    Parameters
    ----------
    num_t : int, number of cells around the tube
    num_z : int, number of cells in one period along z, must be even
    radius : float, the tube radius
    distz : float, optional
        the distance between cell rows along z, by default such that the
        cells are regular hexagons
    noise : float, optional, position noise of the cell centers

    Returns
    -------
    sheet : a :class:`tyssue.Sheet` with `settings["boundaries"]` set along z
        and the :func:`tyssue.config.geometry.cylindrical_sheet` specs
    """
    from ..config.geometry import cylindrical_sheet
    from ..core.sheet import Sheet
    from .hexagonal_grids import hexa_grid2d

    if num_z % 2:
        raise ValueError("num_z must be even for a periodic hexagonal grid")
    distt = 2 * np.pi * radius / num_t
    if distz is None:
        distz = distt * np.sqrt(3) / 2
    grid = hexa_grid2d(num_t, num_z, distt, distz, noise)
    length = num_z * distz
    bounds = {"x": [0.0, num_t * distt], "y": [-distz / 2, length - distz / 2]}
    flat, _ = from_periodic_voronoi(grid, bounds, periodic="xy")

    specs = cylindrical_sheet()
    specs["settings"]["boundaries"] = {"z": list(bounds["y"])}

    def to_tube(df):
        theta = df["x"].to_numpy() / radius
        return np.column_stack(
            [radius * np.cos(theta), radius * np.sin(theta), df["y"].to_numpy()]
        )

    vert_df = make_df(flat["vert"].index, specs["vert"])
    vert_df[["x", "y", "z"]] = to_tube(flat["vert"])
    face_df = make_df(flat["face"].index, specs["face"])
    face_df[["x", "y", "z"]] = to_tube(flat["face"])
    edge_df = make_df(flat["edge"].index, specs["edge"])
    edge_df[["srce", "trgt", "face"]] = flat["edge"][["srce", "trgt", "face"]]
    sheet = Sheet(
        "periodic_cylinder",
        {"vert": vert_df, "edge": edge_df, "face": face_df},
        specs,
    )
    sheet.reset_topo()
    return sheet
