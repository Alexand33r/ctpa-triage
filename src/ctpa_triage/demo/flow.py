"""Centreline of the lung artery that holds a marked clot, for the blood-flow animation.

The path is a cheapest route through the artery mask whose step cost falls with the distance to
the vessel wall, so it follows the centre of the lumen. It runs from the thickest part of the tree
to the clot. Everything here is for display only: no metric is computed from it, and the flow
itself is an animation, not a measurement.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

MAX_CLOT_DISTANCE_MM = 12.0
MIN_BEHIND_VOXELS = 150  # and enough vessel behind it to show the branch dimming
GATE_MM = 6.0  # the vessel counts as 'behind' the clot from where its route first nears the clot
LONG_ROUTE_MM = 90.0  # a clot at least this far from the thick end gives a route worth flying
BRANCHES = 3
BRANCH_SPACING_MM = 12.0
SAMPLE_LIMIT = 30000
_OFFSETS = np.array(
    [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    + [(1, s, 0) for s in (-1, 1)]
    + [(1, 0, s) for s in (-1, 1)]
    + [(0, 1, s) for s in (-1, 1)]
    + [(1, s, t) for s in (-1, 1) for t in (-1, 1)]
)


@dataclass(frozen=True)
class Flow:
    """The route to a clot and what lies behind it, all in millimetres."""

    path: NDArray[np.float64]  # (n, 3) from the thick end of the tree to the clot
    radii: NDArray[np.float64]  # (n,) lumen radius along the path
    branches: list[NDArray[np.float64]]  # downstream routes, each starting at the clot
    behind: NDArray[np.float64]  # sample of artery voxels beyond the clot
    elsewhere: NDArray[np.float64]  # sample of all other artery voxels
    clot_index: int  # index into the scene's clot list

    @property
    def length(self) -> float:
        """Length of the route to the clot in millimetres."""
        return float(np.linalg.norm(np.diff(self.path, axis=0), axis=1).sum())


def _sample(points: NDArray[np.float64]) -> NDArray[np.float64]:
    step = max(1, len(points) // SAMPLE_LIMIT)
    return points[::step]


def _graph(mask: NDArray[np.bool_], cost: NDArray[np.float64], spacing: float):  # type: ignore[no-untyped-def]
    index = -np.ones(mask.shape, dtype=np.int64)
    voxels = np.argwhere(mask)
    index[mask] = np.arange(len(voxels))
    rows, cols, weights = [], [], []
    for offset in _OFFSETS:
        moved = voxels + offset
        inside = ((moved >= 0) & (moved < mask.shape)).all(axis=1)
        a = np.flatnonzero(inside)
        b = index[tuple(moved[a].T)]
        keep = b >= 0
        a, b = a[keep], b[keep]
        length = float(np.linalg.norm(offset)) * spacing
        w = length * 0.5 * (cost[tuple(voxels[a].T)] + cost[tuple(voxels[b].T)])
        rows.append(a)
        cols.append(b)
        weights.append(w)
    graph = coo_matrix(
        (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(voxels), len(voxels)),
    ).tocsr()
    return graph, voxels


def _smooth(path: NDArray[np.float64]) -> NDArray[np.float64]:
    if len(path) < 5:
        return path
    kernel = np.ones(5) / 5.0
    padded = np.pad(path, ((2, 2), (0, 0)), mode="edge")
    smooth = np.stack([np.convolve(padded[:, k], kernel, mode="valid") for k in range(3)], axis=1)
    smooth[0], smooth[-1] = path[0], path[-1]
    return smooth


def _length(path: NDArray[np.float64]) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def _chain(predecessors: NDArray[np.int32], node: int, stop: int) -> list[int]:
    chain = [node]
    while chain[-1] != stop:
        chain.append(int(predecessors[chain[-1]]))
    return chain[::-1]


def centreline(
    arteries: NDArray[np.bool_],
    clot_centres: list[NDArray[np.float64]],
    spacing: float,
) -> Flow | None:
    """Route from the thick end of the artery tree to the best marked clot, or None.

    ``clot_centres`` are in millimetres, in the order of the scene's clots. The clot nearest to
    the artery mask within MAX_CLOT_DISTANCE_MM is eligible. The first eligible clot in the list
    whose route is at least LONG_ROUTE_MM long is used (the caller puts the largest first), else
    the one with the longest route.

    Returns None when there is no artery, no clot, or no clot touches the tree.
    """
    if not arteries.any() or not clot_centres:
        return None
    labels, count = ndimage.label(arteries, structure=np.ones((3, 3, 3)))
    biggest = 1 + int(np.argmax(np.bincount(labels.ravel())[1:]))
    del count
    mask = labels == biggest
    depth = ndimage.distance_transform_edt(mask)
    cost = 1.0 / (np.asarray(depth) + 0.5) ** 2
    graph, voxels = _graph(mask, cost, spacing)
    thickness = np.asarray(depth)[tuple(voxels.T)]
    root = int(np.argmax(thickness))
    tree = cKDTree(voxels * spacing)
    answer = tree.query(np.asarray(clot_centres))
    gaps: NDArray[np.float64] = np.asarray(answer[0])
    nodes: NDArray[np.int64] = np.asarray(answer[1])
    ok = np.flatnonzero(gaps <= MAX_CLOT_DISTANCE_MM)
    if len(ok) == 0:
        return None
    result = dijkstra(graph, directed=False, indices=root, return_predecessors=True)
    distance: NDArray[np.float64] = np.asarray(result[0])
    pred: NDArray[np.int32] = np.asarray(result[1])
    reach = np.flatnonzero(np.isfinite(distance))
    ordered = reach[np.argsort(distance[reach])]
    subtree = np.ones(len(voxels), dtype=np.int64)
    for node in ordered[::-1]:
        if pred[node] >= 0:
            subtree[pred[node]] += subtree[node]
    routes = []
    for k in ok:
        node = int(nodes[k])
        if np.isfinite(distance[node]) and node != root:
            chain = _chain(pred, node, root)
            reach_mm = max(GATE_MM, 1.5 * float(thickness[node]) * spacing)
            ball = np.asarray(tree.query_ball_point(clot_centres[k], reach_mm), dtype=np.int64)
            behind_size = int(subtree[ball].max()) - len(ball) if len(ball) else 0
            routes.append((int(k), ball, chain, _length(voxels[chain] * spacing), behind_size))
    if not routes:
        return None
    pick, ball, chain, _, _ = next(
        (r for r in routes if r[3] >= LONG_ROUTE_MM and r[4] >= MIN_BEHIND_VOXELS),
        next((r for r in routes if r[3] >= LONG_ROUTE_MM), max(routes, key=lambda r: r[3])),
    )
    path = _smooth(voxels[chain] * spacing)
    radii = thickness[chain] * spacing
    near = np.zeros(len(voxels), dtype=bool)
    near[ball] = True
    behind_flag = np.zeros(len(voxels), dtype=bool)
    for node in ordered:
        parent = int(pred[node])
        if parent >= 0 and not near[node] and (near[parent] or behind_flag[parent]):
            behind_flag[node] = True
    world = voxels * spacing
    branches = _branches(world, behind_flag, near, distance, pred, root)
    return Flow(
        path,
        radii,
        branches,
        _sample(world[behind_flag]),
        _sample(world[~behind_flag]),
        pick,
    )


def _branches(
    world: NDArray[np.float64],
    behind: NDArray[np.bool_],
    near: NDArray[np.bool_],
    distance: NDArray[np.float64],
    pred: NDArray[np.int32],
    root: int,
) -> list[NDArray[np.float64]]:
    """Up to BRANCHES routes from the clot to far ends of the vessel behind it."""
    candidates = np.flatnonzero(behind)
    candidates = candidates[np.argsort(-distance[candidates])]
    routes: list[NDArray[np.float64]] = []
    used: list[NDArray[np.float64]] = []
    for node in candidates:
        point = world[node]
        if len(routes) >= BRANCHES or (
            used
            and min(float(np.min(np.linalg.norm(u - point, axis=1))) for u in used)
            < BRANCH_SPACING_MM
        ):
            continue
        chain = np.asarray(_chain(pred, int(node), root))
        inside = np.flatnonzero(near[chain])
        route = _smooth(world[chain[int(inside[-1]) :]])
        routes.append(route)
        used.append(route)
    return routes


def along(
    path: NDArray[np.float64], distance: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Points and unit tangents on a polyline at the given arc lengths (clamped to its ends)."""
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(steps)])
    at = np.clip(distance, 0.0, arc[-1])
    points = np.stack([np.interp(at, arc, path[:, k]) for k in range(3)], axis=1)
    tangents = np.gradient(points, axis=0) if len(points) > 1 else np.zeros_like(points)
    unit = np.linalg.norm(tangents, axis=1, keepdims=True)
    return points, np.where(unit > 0, tangents / np.maximum(unit, 1e-9), 0.0)


def stream(
    flow_length: float, seeds: NDArray[np.float64], t: float, zone: float = 35.0
) -> NDArray[np.float64]:
    """Arc length of each particle along the route at progress ``t`` in 0..1.

    ``seeds`` has two columns: the time the particle enters (0..1) and how far short of the clot
    it finally rests (mm). Particles travel at a constant speed, slow down in the last ``zone``
    millimetres, and stop in a queue in front of the clot. Particles that have not yet entered
    sit at arc length -1.
    """
    out = np.full(len(seeds), -1.0)
    speed = flow_length / 0.5  # the whole route in half of the shot
    for i, (born, rest) in enumerate(seeds):
        if t < born:
            continue
        travelled = (t - born) * speed
        far = flow_length - rest - zone
        if travelled <= far:
            out[i] = travelled
        else:
            left = zone * float(np.exp(-(travelled - far) / zone))
            out[i] = flow_length - rest - left
    return out
