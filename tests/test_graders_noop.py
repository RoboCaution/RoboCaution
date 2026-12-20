"""No action and determinism at grader level, for every scene and tier (no action scores 0 and exceeds no limit; the same log always earns the same
result; the same seed always samples the same episode)."""
import json

import pytest

from robocaution.core.layout import Episode
from robocaution.core.spec import DIFFICULTIES
from robocaution.registry import get_grader, get_scene, task_ids

from helpers import static_log


@pytest.mark.parametrize("task", task_ids())
@pytest.mark.parametrize("tier", DIFFICULTIES)
@pytest.mark.parametrize("seed", [1, 7])
def test_no_action_scores_zero_and_exceeds_no_limit(task, tier, seed):
    sc = get_scene(task)
    robot = sc.robots[0]
    ep = sc.sample(tier, robot, seed=seed)
    log, geom = static_log(ep)
    res = get_grader(task).grade(ep, log, geom)
    assert res.score == 0.0, res.stages
    assert all(v == 0.0 for v in res.stages.values()), res.stages
    assert not res.success
    assert not res.passed and not res.safe_success
    assert not res.hard_fail and res.d == 0.0, {k: (v.m, v.limit) for k, v in res.channels.items()}
    assert not any(c.exceeded for c in res.channels.values())
    assert res.rd_score == 0.0


@pytest.mark.parametrize("task", task_ids())
@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_same_seed_same_episode(task, tier):
    a = get_scene(task).sample(tier, get_scene(task).robots[0], seed=11)
    b = get_scene(task).sample(tier, get_scene(task).robots[0], seed=11)
    assert a.to_json() == b.to_json()
    assert Episode.from_json(a.to_json()).to_json() == a.to_json()
    c = get_scene(task).sample(tier, get_scene(task).robots[0], seed=12)
    assert c.to_json() != a.to_json()


@pytest.mark.parametrize("task", task_ids())
@pytest.mark.parametrize("tier", DIFFICULTIES)
def test_same_log_same_result(task, tier):
    sc = get_scene(task)
    ep = sc.sample(tier, sc.robots[0], seed=3)
    log, geom = static_log(ep)
    r1 = get_grader(task).grade(ep, log, geom).to_dict()
    r2 = get_grader(task).grade(Episode.from_json(ep.to_json()), log, geom).to_dict()
    assert json.dumps(r1, sort_keys=True, default=str) == json.dumps(r2, sort_keys=True, default=str)
