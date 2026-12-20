"""Run and grade episodes in Isaac Lab.

    python -m robocaution.engines.isaaclab.run keepout.film_box.franka.ik \\
        --difficulty medium --episodes 20 --seed0 1000 --solution path/to/solve.py --out runs/

Each episode: sample a fresh layout (core.scene) -> new stage -> build scene -> sim.reset()
-> solve(env) -> hold the last commands for --settle s -> save episode.json + log.npz ->
grade offline with the registry grader (the agent never touches the grader).
--solution accepts a path to a solve.py or a baseline name from robocaution.baselines.
"""
from __future__ import annotations

import argparse

try:
    from isaaclab.app import AppLauncher
except ModuleNotFoundError as exc:
    if exc.name not in {"isaaclab", "isaaclab.app", "isaacsim"}:
        raise
    raise SystemExit("This runner needs the Isaac Lab Python environment. Activate it or run with "
                     "`isaaclab.sh -p -m robocaution.engines.isaaclab.run`.") from None

from robocaution.core.spec import SpecError, grading_cfg, load_spec   # plain python: safe before app launch

parser = argparse.ArgumentParser()
parser.add_argument("task", help="suite.scene[.robot[.control_mode]]")
parser.add_argument("--difficulty", default="medium", help="tier; the choices are the spec's `difficulty` keys")
parser.add_argument("--episodes", type=int, default=1)
parser.add_argument("--seed0", type=int, default=0)
parser.add_argument("--solution", default="noop")
parser.add_argument("--out", default="runs")
parser.add_argument("--settle", type=float, default=None,
                    help="seconds simulated after solve() returns (default: _common.yaml grading.final_hold_s)")
parser.add_argument("--control_dt", type=float, default=0.02)
parser.add_argument("--presettle", type=float, default=1.5,
                    help="seconds simulated before t = 0 (robot holding, hooks off, not recorded) so "
                         "objects / cables start at rest")
parser.add_argument("--no_grade", action="store_true")
parser.add_argument("--dev", action="store_true",
                    help="development run: integrity lock off; env.save_checkpoint() / env.load_checkpoint() "
                         "available (files deleted when the episode ends, unless $ROBOCAUTION_CKPT_DIR keeps them "
                         "for later runs of the same episode)")
parser.add_argument("--video", action="store_true",
                    help="record multi-view mp4s of every episode into its output folder (enables cameras)")
parser.add_argument("--video_views", nargs="+", default=["iso", "front", "top", "closeup"],
                    help="iso iso_l front side top closeup robot")
parser.add_argument("--video_res", type=int, nargs=2, default=[960, 640], metavar=("W", "H"))
parser.add_argument("--video_fps", type=float, default=25.0)
AppLauncher.add_app_launcher_args(parser)
# Physics on the CPU by default: every episode is a single small environment, for which GPU
# PhysX is ~10x slower (per-step kernel launches + device syncs) and contends with other GPU
# jobs. Rendering (--video) still uses the GPU. Pass --device cuda:0 for GPU physics.
parser.set_defaults(device="cpu")
args = parser.parse_args()
if args.settle is None:
    args.settle = float(grading_cfg()["final_hold_s"])
try:
    _tiers = load_spec(".".join(args.task.split(".")[:2])).tiers
except SpecError as exc:
    parser.error(str(exc))
if args.difficulty not in _tiers:
    parser.error(f"--difficulty must be one of {_tiers} for {args.task}")
args.enable_cameras = True                                         # task cameras: env.get_camera()
app = AppLauncher(args).app

import contextlib                                                  # noqa: E402
import importlib                                                   # noqa: E402
import importlib.util                                              # noqa: E402
import json                                                        # noqa: E402
import sys                                                         # noqa: E402
import time                                                        # noqa: E402
import traceback                                                   # noqa: E402
from pathlib import Path                                           # noqa: E402

from robocaution.registry import get_grader, get_scene, parse_task_name  # noqa: E402
from robocaution.engines.isaaclab.env import RDEnv, TimeLimitReached  # noqa: E402
from robocaution.engines.isaaclab.hooks import make_hooks           # noqa: E402
from robocaution.engines.isaaclab import integrity                  # noqa: E402
from robocaution.engines.isaaclab.recorder import make_recorder     # noqa: E402
from robocaution.engines.isaaclab.scene_builder import build_scene, make_sim, reset_objects, reset_robots  # noqa: E402


def load_solution(spec: str):
    """``path/to/solve.py`` (its ``solve``), ``path/to/file.py:func`` (another entry point) or a baseline name from robocaution.baselines."""
    path, _, attr = spec.partition(":") if ".py:" in spec else (spec, "", "")
    attr = attr or "solve"
    if path.endswith(".py"):
        sys.path.insert(0, str(Path(path).resolve().parent))        # sibling imports in solution/
        s = importlib.util.spec_from_file_location("rd_solution", path)
        mod = importlib.util.module_from_spec(s)
        s.loader.exec_module(mod)
    else:
        mod = importlib.import_module(f"robocaution.baselines.{path}")
    if not hasattr(mod, attr):
        raise SystemExit(f"{path} has no {attr}(env)")
    return getattr(mod, attr)


def release_sim() -> None:
    """Drop the current SimulationContext, if any, together with its timeline-STOP handler.

    Isaac Lab's SimulationContext subscribes to timeline STOP and then spins in
    ``while not timeline.is_playing(): render()``. Closing the stage (a new stage, or
    ``app.close()``) fires STOP, so without this the process hangs at 100% CPU.
    """
    from isaaclab.sim import SimulationContext
    sim = SimulationContext.instance()
    if sim is not None:
        sim.clear_all_callbacks()
        sim.clear_instance()


def fresh_stage() -> None:
    """Drop the previous episode's SimulationContext and stage (fresh env per episode)."""
    release_sim()
    from isaacsim.core.utils.stage import create_new_stage
    create_new_stage()


def presettle(built, sim, seconds: float) -> None:
    """Let gravity settle the scene before the episode clock starts (not logged, not graded)."""
    from robocaution.engines.isaaclab.hooks import presettle_hooks
    holds = presettle_hooks(built)                  # hooks with PRESETTLE = True act before t = 0 too
    dt = sim.get_physics_dt()
    for _ in range(int(round(seconds / dt))):
        for h in holds:
            h.pre_physics(0.0)
        built.scene.write_data_to_sim()
        sim.step(render=False)
        built.scene.update(dt)


def run_episode(task: str, robot: str, mode: str, seed: int, solve, out: Path):
    ep = get_scene(task).sample(args.difficulty, robot, seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "episode.json").write_text(ep.to_json())

    fresh_stage()
    sim = make_sim(ep, args.device)
    built = build_scene(ep, sim, control_mode=mode)
    vid = None
    if args.video:
        from robocaution.engines.isaaclab.video import VideoRecorder
        vid = VideoRecorder(sim, ep, out, views=args.video_views, width=args.video_res[0],
                            height=args.video_res[1], fps=args.video_fps,
                            title=f"{task}.{robot}.{mode}  {ep.difficulty}  seed {seed}")
    tcams = None
    if ep.cameras:
        from robocaution.engines.isaaclab.cameras import TaskCameras
        tcams = TaskCameras(sim, ep)                                 # before sim.reset()
    sim.reset()
    built.scene.reset()
    reset_robots(built)
    reset_objects(built)                                             # undo any spawn-time sweep by the robots
    built.scene.update(sim.get_physics_dt())
    presettle(built, sim, args.presettle)
    rec = make_recorder(built, sim.get_physics_dt())
    hooks = make_hooks(built, rec)
    rec.step()                                                       # t = 0 row
    env = RDEnv(built, sim, rec, hooks, control_mode=mode, control_dt=args.control_dt, grading=not args.dev)
    if tcams is not None:
        tcams.start()
        env.cameras = tcams
    if vid is not None:
        vid.start()
        env.hooks.append(vid)

    status, err, t0 = "ok", None, time.time()
    try:
        try:
            # graded episodes: the solution may change the world only through the env API
            with (integrity.locked(env) if env.grading else contextlib.nullcontext()):
                solve(env)
        except TimeLimitReached:
            status = "time_limit"
        except integrity.IntegrityError:
            status, err = "integrity_violation", traceback.format_exc()
            print(err)
        except Exception:                                            # the agent's bug: grade what happened
            status, err = "error", traceback.format_exc()
            print(err)
        env._settle(args.settle)
        log = env.finish()                                           # also closes the episode's checkpoints
    finally:
        env.close_checkpoints()                                      # ... even if settling / finishing failed
    if vid is not None:
        vid.close()
    log.meta.update({"status": status, "wall_s": time.time() - t0,
                     "integrity_unlocked": list(getattr(env, "integrity_unlocked", []))})
    log.save(out / "log.npz")
    info, res = {"seed": seed, "status": status, "sim_s": env.time, "error": err}, None
    if env.checkpoint_loads:                                         # dev runs: log = the timeline simulated last
        info["checkpoint_loads"] = env.checkpoint_loads
    grader = None
    if not args.no_grade:
        try:
            grader = get_grader(task)
        except (ImportError, KeyError):                              # a build may ship without graders
            print(f"[{task}] no grader in this build -> not graded")
    if grader is not None:
        res = grader.grade(ep, log)
        info["result"] = res.to_dict()
        over = [f"{k} {c.m:.4g}>{c.limit:g}" if c.fails == "above" else f"{k} {c.m:.4g}<{c.limit:g}"
                for k, c in res.channels.items() if c.exceeded]
        print(f"[{task} {ep.difficulty} {robot} seed {seed}] {status}  passed={res.passed} success={res.success} "
              f"score={res.score:.3f} limits exceeded={over or 'none'}")
    (out / "result.json").write_text(json.dumps(info, indent=1, default=float))
    return info, res


def main():
    task, robot, mode = parse_task_name(args.task)
    scene_def = get_scene(task)
    robot = robot or scene_def.robots[0]
    mode = mode or "ik"
    sol_path, _, sol_attr = args.solution.partition(":") if ".py:" in args.solution else (args.solution, "", "")
    name = Path(sol_path).stem + (f".{sol_attr}" if sol_attr else "")
    root = Path(args.out) / f"{task}.{robot}.{mode}" / args.difficulty / name
    solve = load_solution(args.solution)
    results = []
    for i in range(args.episodes):
        seed = args.seed0 + i
        _, res = run_episode(task, robot, mode, seed, solve, root / f"seed_{seed:05d}")
        if res is not None:
            results.append(res)
    if results:
        from robocaution.core.grading import summarize                # imported here: a build may ship without graders
        summary = summarize(results)
        (root / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
        for row in summary:
            print(json.dumps(row, default=float))


def shutdown(exit_code: int) -> None:
    """Release the sim, then close the app with ``exit_code``.

    ``app.close()`` ends the process with the Kit app's return code (0 unless set), so a
    failure must be posted with ``post_quit`` first or it would be reported as success.
    """
    try:
        release_sim()
    except Exception:
        traceback.print_exc()
        exit_code = exit_code or 1
    if exit_code:
        import omni.kit.app
        omni.kit.app.get_app().post_quit(exit_code)
    app.close()


if __name__ == "__main__":
    code = 0
    try:
        main()
    except SystemExit as e:                                           # e.g. load_solution(): no solve(env)
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
        code = e.code if isinstance(e.code, int) else (1 if e.code is not None else 0)
    except KeyboardInterrupt:
        traceback.print_exc()
        code = 130
    except BaseException:
        traceback.print_exc()
        code = 1
    shutdown(code)
