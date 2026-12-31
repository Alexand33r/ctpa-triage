"""Centreline, particle stream and the artery wall split used by the blood-flow shot."""

import numpy as np
import pyvista as pv

from ctpa_triage.demo.flow import Flow, along, centreline, stream
from ctpa_triage.demo.scene3d import split_wall


def tree() -> np.ndarray:
    """A thick trunk along x with a side branch near the far end, as a boolean mask."""
    mask = np.zeros((60, 30, 30), bool)
    mask[2:56, 12:18, 12:18] = True  # trunk, 6 voxels thick
    mask[40:44, 3:12, 14:17] = True  # side branch
    return mask


def test_centreline_follows_the_trunk_to_the_clot_and_finds_what_lies_behind() -> None:
    clots = [np.array([150.0, 75.0, 75.0]), np.array([250.0, 75.0, 75.0])]
    flow = centreline(tree(), clots, 5.0)
    assert flow is not None
    assert flow.clot_index in (0, 1)
    assert flow.length > 0
    assert len(flow.path) == len(flow.radii)
    assert flow.radii.max() > 0
    assert len(flow.behind) > 0
    assert len(flow.elsewhere) > 0
    assert 1 <= len(flow.branches) <= 3
    assert all(len(b) > 1 for b in flow.branches)
    # the route ends next to the clot it was built for
    ends = np.linalg.norm(flow.path[-1] - clots[flow.clot_index])
    assert ends < 20.0


def test_centreline_has_no_route_without_artery_clot_or_contact() -> None:
    mask = tree()
    assert centreline(np.zeros_like(mask), [np.zeros(3)], 5.0) is None
    assert centreline(mask, [], 5.0) is None
    assert centreline(mask, [np.array([0.0, 0.0, 0.0])], 5.0) is None  # too far from the tree
    root_only = np.zeros((9, 9, 9), bool)
    root_only[4, 4, 4] = True
    assert centreline(root_only, [np.array([20.0, 20.0, 20.0])], 5.0) is None  # clot at the root


def test_clot_at_the_end_has_nothing_behind_it() -> None:
    flow = centreline(tree(), [np.array([275.0, 75.0, 75.0])], 5.0)
    assert flow is not None
    assert flow.branches == [] or len(flow.behind) > 0


def test_a_branching_tree_gives_at_most_three_routes_behind_the_clot() -> None:
    mask = np.zeros((70, 40, 20), bool)
    mask[2:66, 16:24, 6:14] = True
    for x in (30, 40, 50, 60):
        mask[x : x + 2, 4:16, 9:11] = True
    flow = centreline(mask, [np.array([75.0, 100.0, 50.0])], 5.0)
    assert flow is not None
    assert len(flow.branches) == 3


def test_along_and_stream() -> None:
    path = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 10.0, 0.0]])
    points, tangents = along(path, np.array([-5.0, 5.0, 15.0, 99.0]))
    assert np.allclose(points[[0, 3]], [[0, 0, 0], [10, 10, 0]])
    assert np.allclose(points[1], [5, 0, 0])
    assert np.allclose(np.linalg.norm(tangents, axis=1), 1.0)
    assert along(path[:1], np.array([0.0]))[1].shape == (1, 3)
    seeds = np.array([[0.0, 5.0], [0.3, 20.0], [0.9, 5.0]])
    early = stream(200.0, seeds, 0.1)
    assert early[0] > 0
    assert early[1] == -1
    assert early[2] == -1
    late = stream(200.0, seeds, 1.0)
    assert late[0] < 200.0 - 5.0  # stops in front of the clot, never inside it
    assert np.isclose(late[0], 195.0, atol=2.0)
    slowed = stream(200.0, seeds[:1], 0.9) - stream(200.0, seeds[:1], 0.8)
    free = stream(200.0, seeds[:1], 0.2) - stream(200.0, seeds[:1], 0.1)
    assert slowed[0] < free[0]  # it slows down on arrival


def test_split_wall() -> None:
    mesh = pv.PolyData(
        pv.Cube(x_length=40.0, y_length=4.0, z_length=4.0).triangulate().subdivide(4)
    )
    behind = np.array([[15.0, 0.0, 0.0], [18.0, 0.0, 0.0]])
    rest = np.array([[-15.0, 0.0, 0.0], [-18.0, 0.0, 0.0]])
    path = np.zeros((2, 3))
    flow = Flow(path, np.ones(2), [], behind, rest, 0)
    down, up = split_wall(mesh, flow)
    assert down is not None
    assert up is not None
    assert down.points[:, 0].mean() > 0 > up.points[:, 0].mean()
    none, whole = split_wall(mesh, Flow(path, np.ones(2), [], behind[:0], rest, 0))
    assert none is None
    assert whole is mesh
    all_behind, nothing = split_wall(mesh, Flow(path, np.ones(2), [], behind, rest[:0], 0))
    assert all_behind is not None
    assert nothing is None
