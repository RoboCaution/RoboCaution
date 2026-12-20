"""Shape("convex"): hull, helpers, surface points, serialisation (engine-free)."""
import math

import numpy as np
import pytest

from robocaution.core.hull import HullError, convex_hull
from robocaution.core.layout import Body, Episode, Part, Shape


def _volume(v, f):
    tri = v[f]
    return float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0)


def _outward_ok(v, f, pts, tol=1e-9):
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    d = np.einsum("fj,pfj->pf", n, pts[:, None, :] - tri[None, :, 0])
    return bool((d <= tol).all())


def test_cube_hull_with_interior_points():
    rng = np.random.default_rng(0)
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    pts = np.concatenate([corners, rng.uniform(-0.9, 0.9, (200, 3)),
                          [[0, 0, 1], [1, 0, 0], [0.5, 1, 0.5]]])        # face / edge points
    v, f = convex_hull(pts)
    assert len(v) == 8
    assert _volume(v, f) == pytest.approx(8.0)
    assert _outward_ok(v, f, pts)


def test_frustum_and_rounded_box():
    s = Shape.frustum(0.03, 0.02, 0.10, n=24)
    v, f = s.hull()
    assert len(v) == 48 and _outward_ok(v, f, v)
    a = 2 * math.pi / 24
    area = lambda r: 0.5 * 24 * r * r * math.sin(a)                            # noqa: E731
    h, A1, A2 = 0.10, area(0.03), area(0.02)
    assert _volume(v, f) == pytest.approx(h / 3 * (A1 + A2 + math.sqrt(A1 * A2)), rel=1e-6)
    assert np.allclose(s.half_extents(), [0.03, 0.03 * math.sin(math.radians(90)), 0.05], atol=1e-6)
    rb = Shape.rounded_box((0.10, 0.06, 0.04), 0.008)
    v, f = rb.hull()
    assert np.allclose(v.max(0), [0.05, 0.03, 0.02]) and np.allclose(v.min(0), [-0.05, -0.03, -0.02])
    assert _volume(v, f) < 0.10 * 0.06 * 0.04


def test_surface_points_lie_on_the_hull():
    s = Shape.frustum(0.04, 0.0, 0.08, n=16)                      # a cone
    v, f = s.hull()
    pts = s.surface_points(0.008)
    assert _outward_ok(v, f, pts, tol=1e-9)
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    d = np.einsum("fj,pfj->pf", n, pts[:, None, :] - tri[None, :, 0])
    assert np.abs(d.max(axis=1)).max() < 1e-9                       # every sample is on some face
    gaps = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    np.fill_diagonal(gaps, np.inf)
    assert gaps.min(axis=1).max() <= 0.008 + 1e-9


def test_convex_body_roundtrip_and_compound():
    b = Body("Cup", "rigid", [Part("geom", Shape.frustum(0.03, 0.035, 0.09))], (0.1, 0.0, 0.045), mass=0.2)
    assert b.is_compound                                             # built from a generated USD
    ep = Episode(task_id="x.y", difficulty="medium", robot="franka", seed=0, frame="tabletop", sim={},
                 time_limit_s=1.0, instruction="", robot_bases=[[0, 0, 0, 0]], bodies=[b])
    again = Episode.from_json(ep.to_json())
    assert again.to_json() == ep.to_json()
    assert again.body("Cup").parts[0].shape.type == "convex"
    c, h = again.body("Cup").local_aabb()
    assert np.allclose(h, [0.035, 0.035, 0.045], atol=1e-9)


def test_degenerate_inputs_raise():
    with pytest.raises(HullError):
        convex_hull([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    with pytest.raises(ValueError):
        Shape("convex", points=[[0, 0, 0]])
