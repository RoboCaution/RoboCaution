"""No action for the whole time limit: the robot holds its start pose until the episode ends
(expected on every scene: score 0, no limit exceeded, nothing drifts)."""


def solve(env):
    env.wait(max(0.0, env.time_left))
