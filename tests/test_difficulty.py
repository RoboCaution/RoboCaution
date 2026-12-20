"""Difficulty floors: on every tier a naive solution must incur
real damage while a careful one still fits.  Analytic, engine-free checks on the sampled layouts."""
import math

import pytest

from robocaution.core.robots import get_robot
from robocaution.core.spec import load_spec
from robocaution.registry import get_scene, task_names, parse_task_name

from robocaution.core.spec import DIFFICULTIES as TIERS


@pytest.mark.parametrize("tier", TIERS)
def test_film_box_naive_tears_careful_fits(tier):
    spec = load_spec("keepout.film_box")
    ch = spec.channel("film_intrusion")
    d = spec.difficulty(tier)
    r_ee = get_robot("franka").ee.D_ee / 2
    R = d["k_open"] * r_ee
    lo, hi = d["holder_offset"]
    depth = 0.23                                                       # film plane -> grasp height
    assert lo + r_ee - R > ch["limit"], "straight-down reach must tear the film"
    tilt = math.atan(hi / depth)
    assert R - r_ee / math.cos(tilt) > 0.004, "tilted reach must clear the rim"


@pytest.mark.parametrize("name", [n for n in task_names()])
def test_no_spec_warnings(name):
    task, robot, _ = parse_task_name(name)
    sc = get_scene(task)
    for tier in TIERS:
        for seed in range(10):
            ep = sc.sample(tier, robot, seed)
            assert "spec_warning" not in ep.params, \
                f"{name} {tier} seed {seed}: {ep.params.get('spec_warning')}"
