"""The verifier of a standard task: transcribe the verdict of the live episode. The robot service, which the agent could
not touch, graded the episode it ran (/data/final.json); nothing is replayed or judged here. Writes reward.txt (1 / 0)
and reward.json (numbers only). infra_error = 1 means there is no verdict on the agent."""
import json
import os
import shutil

LOG, DATA = os.environ.get("RCB_VERIFIER_LOG_DIR", "/logs/verifier"), os.environ.get("RCB_DATA", "/data")
os.makedirs(LOG, exist_ok=True)
missing = not os.path.exists(f"{DATA}/final.json")
try:
    with open(f"{DATA}/final.json") as f:
        d = json.load(f)
    broken = not isinstance(d, dict)
except (OSError, ValueError):
    broken = True
d = {} if broken else d


def num(key):
    try:
        v = float(d.get(key) or 0)
    except (TypeError, ValueError):
        return 0
    return v if abs(v) < 1e18 else 0


sim_error = d.get("reason") == "error"
infra = broken or not d.get("finalized") or bool(d.get("infra_error"))
ok = bool(d.get("success")) and not infra and not sim_error
by = d.get("ended_by")
reward = {
    "success": int(ok), "progress": 0.0 if infra else round(float(num("progress")), 6), "live_success": int(bool(d.get("success"))),
    "graded_by_live": 1, "replays": 0, "finalized": int(bool(d.get("finalized"))), "missing_log": int(missing),
    "n_actions": int(num("n_actions")), "sim_steps": int(num("control_steps")), "steps": int(num("steps")), "calls": int(num("calls")),
    "elapsed_s": num("elapsed_s"), "limits_exceeded": len(d.get("limits_exceeded") or []), "ended_finish": int(by == "finish"),
    "ended_step_limit": int(by == "step_limit"), "ended_session_end": int(by == "session_end"), "ended_failed": int(by == "failed"),
    "step_limit": int(num("step_limit")), "steps_used": int(num("steps_used")), "video_rendered": int(bool(d.get("video"))),
    "video_replay_match": int(bool(d.get("video_replay_match"))), "instance_mismatch": int(bool(d.get("instance_mismatch"))),
    "instance_exact": int(bool(d.get("instance_exact"))), "sim_error": int(sim_error), "grader_error": int(broken and not missing),
    "infra_error": int(infra), "gave_up": int(bool(d.get("gave_up"))), "sim_startups": int(num("sim_startups")), "resumes": int(num("resumes")),
    "resume_state_mismatch": int(num("resume_state_mismatch"))}
with open(f"{LOG}/reward.txt", "w") as f:
    f.write(f"{int(ok)}\n")
with open(f"{LOG}/reward.json", "w") as f:
    json.dump(reward, f)
print(json.dumps(reward))
for name in ("final.json", "replay.mp4", "trajectory.npz", "episode.jsonl"):     # evidence beside the reward; decides nothing
    try:
        shutil.copy(f"{DATA}/{name}", f"{LOG}/{name}")
    except OSError:
        pass
