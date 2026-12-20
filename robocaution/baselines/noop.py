"""Do-nothing baseline: must score rd_score 0 with no damage on every scene (sanity check)."""


def solve(env) -> None:
    env.wait(1.0)
