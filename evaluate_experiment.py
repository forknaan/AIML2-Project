"""Experimental Sweep Runner (Module 6: Tiers E1..E4 Crewmate A2C + Bayes Net).

Directly answers the project Experimental Question by training and evaluating
from-scratch Crewmate A2C policies (`a2c.py`) coupled to RRT* (`motion_planner.py`)
and `AmongUsBayesNet` (`social_bayes.py`) across Bayesian evidence tiers E1..E4:
- Measures held-out Crewmate Win Rate (`IMPOSTOR_EJECTED` vs. `TASKS_COMPLETED`),
  Voting Accuracy, Top-1 Meeting Accuracy, Mean Return, and Convergence Speed.
- Supports `"quick"`, `"standard"`, and `"full_report"` presets plus per-seed
  automatic checkpoint/CSV resume for reliable Google Colab execution.

References:
- Mnih, V., et al. (2016), *ICML 2016* (A2C).
- Sutton, R. S., & Barto, A. G. (2018), *Reinforcement Learning: An Introduction*.
- Koller, D., & Friedman, N. (2009), *Probabilistic Graphical Models* (4-tier Bayes Net).
- Harris, C. R., et al. (2020), *NumPy*; Paszke, A., et al. (2019), *PyTorch*; see REFERENCES.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from a2c import A2CConfig, ActorCriticNet, evaluate_policy, load_checkpoint, train_a2c
from engine import (
    CORRIDOR_VISUAL_RECTS,
    CREWMATE_LIGHTS_OUT_VISION,
    CREWMATE_VISION,
    EMERGENCY_BUTTON_POS,
    LIGHTS_PANEL_POS,
    PLAYERS,
    ROOM_AABBS,
    ROOM_CENTERS,
    TASK_STATIONS,
    TASKS_PER_CREWMATE,
    TASKS_WIN_THRESHOLD,
    VENTS,
    WORLD_HEIGHT,
    WORLD_WIDTH,
)
from env import ACTION_NAMES, MiniAmongUsEnv
from social_bayes import AmongUsBayesNet, _parse_binary, format_quick_chat, load_meeting_csv

SWEEP_PRESETS: dict[str, dict[str, Any]] = {
    "quick": {"n_episodes": 30, "seeds": (0, 1), "eval_episodes": 15},
    "standard": {"n_episodes": 150, "seeds": (0, 1, 2), "eval_episodes": 30},
    "full_report": {"n_episodes": 250, "seeds": (0, 1, 2, 3, 4), "eval_episodes": 40},
}


def _load_shared_bayes_net(model_path: str | Path | None = None) -> AmongUsBayesNet:
    if model_path is not None and Path(model_path).exists():
        return AmongUsBayesNet.load(model_path)
    default_json = Path("models/human_bayes_net.json")
    if default_json.exists():
        return AmongUsBayesNet.load(default_json)
    live_csv = Path("data/meeting_features.csv")
    if live_csv.exists():
        rows = load_meeting_csv(live_csv, human_only=False)
        weights = [5.0 if _parse_binary(r.get("is_human")) == "1" else 1.0 for r in rows]
        return AmongUsBayesNet(strict_partial_obs=True).fit(
            rows, default_alpha=1.0, sample_weights=weights
        )
    # Minimal fallback if invoked outside repo root
    return MiniAmongUsEnv(meeting_mode="bayes_net").bayes_net  # type: ignore[return-value]


def _compute_convergence_stats(
    episode_logs: list[dict[str, Any]],
    win_target: float = 0.40,
    return_target: float = 0.0,
    window: int = 20,
) -> dict[str, Any]:
    """Compute episodes & env steps required to cross rolling Crewmate targets."""
    min_ep = min(len(episode_logs), max(5, window // 2))
    ep_to_win: int | None = None
    steps_to_win: int | None = None
    ep_to_ret: int | None = None
    steps_to_ret: int | None = None

    for idx in range(len(episode_logs)):
        ep_num = int(episode_logs[idx]["episode"])
        if ep_num < min_ep:
            continue
        start_i = max(0, idx - window + 1)
        win_slice = [float(r["crewmate_win"]) for r in episode_logs[start_i : idx + 1]]
        ret_slice = [float(r["episode_return"]) for r in episode_logs[start_i : idx + 1]]
        avg_w = sum(win_slice) / len(win_slice)
        avg_r = sum(ret_slice) / len(ret_slice)
        if ep_to_win is None and avg_w >= win_target:
            ep_to_win = ep_num
            steps_to_win = int(episode_logs[idx]["global_steps"])
        if ep_to_ret is None and avg_r >= return_target:
            ep_to_ret = ep_num
            steps_to_ret = int(episode_logs[idx]["global_steps"])

    return {
        "episodes_to_target_winrate": ep_to_win if ep_to_win is not None else "",
        "steps_to_target_winrate": steps_to_win if steps_to_win is not None else "",
        "episodes_to_target_return": ep_to_ret if ep_to_ret is not None else "",
        "steps_to_target_return": steps_to_ret if steps_to_ret is not None else "",
    }


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _mean_std_valid(vals: list[Any]) -> tuple[float, float]:
    nums = []
    for v in vals:
        if v is None or v == "":
            continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            continue
        if not math.isnan(x):
            nums.append(x)
    if not nums:
        return (float("nan"), float("nan"))
    arr = np.asarray(nums, dtype=np.float64)
    return (round(float(arr.mean()), 4), round(float(arr.std(ddof=0)), 4))


def run_tier_sweep(
    tiers: tuple[int, ...] = (1, 2, 3, 4),
    preset: str = "standard",
    n_episodes: int | None = None,
    seeds: tuple[int, ...] | None = None,
    eval_episodes: int | None = None,
    output_dir: str | Path = "results/e1_e4_sweep",
    bayes_model_path: str | Path | None = None,
    bayes_n_samples_train: int = 600,
    bayes_n_samples_eval: int = 1000,
    rrt_max_iter: int = 150,
    config: A2CConfig | None = None,
    resume: bool = True,
    log_every: int = 25,
) -> dict[str, Any]:
    """Train & evaluate Crewmate A2C across Tiers E1..E4, saving resumable CSVs/checkpoints."""
    if preset not in SWEEP_PRESETS:
        raise ValueError(f"Unknown preset '{preset}', expected one of {tuple(SWEEP_PRESETS)}")

    p_cfg = SWEEP_PRESETS[preset]
    ep_budget = int(p_cfg["n_episodes"] if n_episodes is None else n_episodes)
    seed_list = tuple(p_cfg["seeds"] if seeds is None else seeds)
    eval_budget = int(p_cfg["eval_episodes"] if eval_episodes is None else eval_episodes)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shared_bayes = _load_shared_bayes_net(bayes_model_path)
    a2c_cfg = config or A2CConfig()

    all_episodes: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    print(
        f"Starting E{min(tiers)}-E{max(tiers)} sweep | preset={preset} | "
        f"episodes={ep_budget} | seeds={seed_list} | eval_episodes={eval_budget} | out={out_dir}",
        flush=True,
    )

    for tier in tiers:
        for seed in seed_list:
            ep_csv = out_dir / f"tier_E{tier}_seed_{seed}_episodes.csv"
            ckpt_pt = out_dir / f"tier_E{tier}_seed_{seed}_ckpt.pt"
            eval_json = out_dir / f"tier_E{tier}_seed_{seed}_eval.json"

            loaded_existing = False
            if resume and ep_csv.exists() and eval_json.exists() and ckpt_pt.exists():
                cached_eps = _read_csv_rows(ep_csv)
                if len(cached_eps) == ep_budget:
                    cached_eval = json.loads(eval_json.read_text(encoding="utf-8"))
                    all_episodes.extend(cached_eps)
                    eval_rows.append(cached_eval)
                    loaded_existing = True
                    print(
                        f"[RESUMED] Tier E{tier} seed={seed} "
                        f"(win={cached_eval['win_rate']:.3f}, vote={cached_eval['voting_accuracy']})",
                        flush=True,
                    )

            if loaded_existing:
                continue

            print(f"\n>>> Training Crewmate A2C | Tier E{tier} | seed={seed}", flush=True)
            train_env = MiniAmongUsEnv(
                role_mode="crewmate",
                bayes_tier=tier,
                meeting_mode="bayes_net",
                bayes_net=shared_bayes,
                bayes_n_samples=bayes_n_samples_train,
                rrt_max_iter=rrt_max_iter,
                seed=seed * 100 + tier,
            )
            train_res = train_a2c(
                train_env,
                n_episodes=ep_budget,
                config=a2c_cfg,
                seed=seed * 100 + tier,
                metrics_csv_path=ep_csv,
                checkpoint_path=ckpt_pt,
                log_every=log_every,
                log_interval_sec=20.0,
            )
            ep_logs = train_res["episode_logs"]
            conv = _compute_convergence_stats(ep_logs)

            eval_env = MiniAmongUsEnv(
                role_mode="crewmate",
                bayes_tier=tier,
                meeting_mode="bayes_net",
                bayes_net=shared_bayes,
                bayes_n_samples=bayes_n_samples_eval,
                rrt_max_iter=rrt_max_iter,
                seed=50000 + seed * 100 + tier,
            )
            ev = evaluate_policy(
                train_res["net"],
                eval_env,
                n_episodes=eval_budget,
                seed=60000 + seed * 100 + tier,
                log_interval_sec=20.0,
            )

            eval_row = {
                "bayes_tier": tier,
                "seed": seed,
                "train_episodes": ep_budget,
                "total_steps": int(train_res["global_steps"]),
                "win_rate": ev["win_rate"],
                "win_by_ejection_rate": ev["win_by_ejection_rate"],
                "win_by_tasks_rate": ev["win_by_tasks_rate"],
                "voting_accuracy": ev["voting_accuracy"],
                "top1_meeting_acc": ev["top1_meeting_acc"],
                "mean_return": ev["mean_return"],
                "mean_tasks_completed": ev["mean_tasks_completed"],
                "mean_steps": ev["mean_steps"],
                **conv,
            }
            eval_json.write_text(json.dumps(eval_row, indent=2), encoding="utf-8")
            all_episodes.extend(ep_logs)
            eval_rows.append(eval_row)
            print(
                f"  [EVAL E{tier} seed={seed}] win={ev['win_rate']:.3f} "
                f"(eject={ev['win_by_ejection_rate']:.3f}, tasks={ev['win_by_tasks_rate']:.3f}) | "
                f"vote_acc={ev['voting_accuracy']} | ret={ev['mean_return']:.2f}",
                flush=True,
            )

    all_ep_csv = out_dir / "all_episodes.csv"
    eval_csv = out_dir / "eval_summary.csv"
    _write_csv_rows(all_ep_csv, all_episodes)
    _write_csv_rows(eval_csv, eval_rows)

    tier_summary: list[dict[str, Any]] = []
    for tier in tiers:
        t_rows = [r for r in eval_rows if int(r["bayes_tier"]) == tier]
        win_m, win_s = _mean_std_valid([r["win_rate"] for r in t_rows])
        ej_m, _ = _mean_std_valid([r["win_by_ejection_rate"] for r in t_rows])
        tk_m, _ = _mean_std_valid([r["win_by_tasks_rate"] for r in t_rows])
        vot_m, vot_s = _mean_std_valid([r["voting_accuracy"] for r in t_rows])
        t1_m, t1_s = _mean_std_valid([r["top1_meeting_acc"] for r in t_rows])
        ret_m, ret_s = _mean_std_valid([r["mean_return"] for r in t_rows])
        tasks_m, _ = _mean_std_valid([r["mean_tasks_completed"] for r in t_rows])
        st_m, _ = _mean_std_valid([r["steps_to_target_winrate"] for r in t_rows])
        ep_m, _ = _mean_std_valid([r["episodes_to_target_winrate"] for r in t_rows])
        tier_summary.append(
            {
                "bayes_tier": f"E{tier}",
                "win_rate_mean": win_m,
                "win_rate_std": win_s,
                "win_eject_mean": ej_m,
                "win_tasks_mean": tk_m,
                "voting_acc_mean": vot_m,
                "voting_acc_std": vot_s,
                "top1_meet_mean": t1_m,
                "top1_meet_std": t1_s,
                "mean_tasks_done": tasks_m,
                "mean_return": ret_m,
                "return_std": ret_s,
                "steps_to_40pct_win": st_m,
                "eps_to_40pct_win": ep_m,
            }
        )

    _write_csv_rows(out_dir / "tier_summary.csv", tier_summary)
    return {
        "output_dir": str(out_dir),
        "all_episodes": all_episodes,
        "eval_rows": eval_rows,
        "tier_summary": tier_summary,
    }


def simulate_replay_game(
    bayes_tier: int = 4,
    checkpoint_path: str | Path | None = None,
    bayes_model_path: str | Path | None = None,
    bayes_n_samples: int = 600,
    seed: int = 42,
    greedy: bool = False,
) -> dict[str, Any]:
    """Run one complete simulated game and return 5 Hz map frames + meeting transcripts."""
    shared_bayes = _load_shared_bayes_net(bayes_model_path)
    env = MiniAmongUsEnv(
        role_mode="crewmate",
        bayes_tier=bayes_tier,
        meeting_mode="bayes_net",
        bayes_net=shared_bayes,
        bayes_n_samples=bayes_n_samples,
        frame_skip=2,
        rrt_max_iter=150,
        seed=seed,
    )
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        net, _ = load_checkpoint(checkpoint_path, device="cpu")
        policy_source = f"Trained A2C ({Path(checkpoint_path).name})"
    else:
        torch.manual_seed(seed)
        net = ActorCriticNet()
        policy_source = "Untrained Baseline Policy"
    net.eval()

    obs, info = env.reset(seed=seed)

    def _capture_frame(action_label: str) -> dict[str, Any]:
        eng = env.engine
        alive_list = eng.alive_players()
        return {
            "t": round(float(eng.map_time), 1),
            "round": int(eng.round_num),
            "phase": str(eng.phase),
            "lights_out": bool(eng.lights_out),
            "tasks_completed_total": int(eng.tasks_completed_total),
            "alive": list(alive_list),
            "positions": {p: (round(eng.positions[p][0], 1), round(eng.positions[p][1], 1)) for p in alive_list},
            "doing_task": {p: bool(eng.is_doing_task[p]) for p in alive_list},
            "bodies": [(round(float(b["x"]), 1), round(float(b["y"]), 1), str(b["victim"])) for b in eng.bodies],
            "agent_action": action_label,
            "suspicion": {k: round(float(v), 3) for k, v in env.suspicion.items()},
        }

    frames: list[dict[str, Any]] = [_capture_frame("START")]
    current_label = "START"
    tick_count = 0
    orig_step = env.engine.step

    def _wrapped_step(inputs: dict[str, dict[str, bool]], dt: float = 0.1) -> Any:
        nonlocal tick_count
        res = orig_step(inputs, dt=dt)
        tick_count += 1
        if tick_count % 2 == 0 or env.engine.phase != "MAP":
            lbl = (
                current_label
                if env.agent_id in env.engine.alive_set
                else "SPECTATING (ELIMINATED)"
            )
            fr = _capture_frame(lbl)
            if fr["t"] != frames[-1]["t"] or fr["phase"] != frames[-1]["phase"]:
                frames.append(fr)
        return res

    done = False
    ep_return = 0.0
    steps = 0
    env.engine.step = _wrapped_step  # type: ignore[method-assign]
    try:
        while not done and steps < 1200:
            action, _, _, _ = net.act(obs, info["action_mask"], greedy=greedy)
            current_label = ACTION_NAMES[action]
            obs, rew, done, info = env.step(action)
            ep_return += float(rew)
            steps += 1
    finally:
        env.engine.step = orig_step  # type: ignore[method-assign]

    final_lbl = (
        current_label
        if env.agent_id in env.engine.alive_set
        else "SPECTATING (ELIMINATED)"
    )
    final_fr = _capture_frame(final_lbl)
    if final_fr["t"] != frames[-1]["t"] or final_fr["phase"] != frames[-1]["phase"]:
        frames.append(final_fr)

    # Merge full meeting chat/vote logs with Bayesian posterior records
    env_m_by_id = {int(m["meeting_id"]): m for m in info.get("meetings", [])}
    detailed_meetings: list[dict[str, Any]] = []
    for raw_m in env.engine.meetings_log:
        mid = int(raw_m["meeting_id"])
        bayes_rec = env_m_by_id.get(mid, {})
        chat_lines = [
            {
                "player": c["player"],
                "role": env.engine.roles[c["player"]],
                "is_rl_agent": c["player"] == env.agent_id,
                "chat_type": c["type"],
                "text": format_quick_chat(c["type"], c.get("args")),
            }
            for c in raw_m.get("quick_chat", [])
        ]
        detailed_meetings.append(
            {
                "meeting_id": mid,
                "round": int(raw_m["round"]),
                "t_called": float(raw_m["t_called"]),
                "trigger": str(raw_m["trigger"]),
                "caller": str(raw_m["caller"]),
                "victim": raw_m.get("victim"),
                "body_zone": raw_m.get("body_zone"),
                "alive_at_meeting": list(raw_m.get("alive_at_meeting", [])),
                "chat_lines": chat_lines,
                "votes": {p: v["target"] for p, v in raw_m.get("votes", {}).items()},
                "ejected": raw_m.get("ejected"),
                "ejected_role": raw_m.get("ejected_role"),
                "pre_chat_posterior": bayes_rec.get("pre_chat_posterior", {}),
                "post_chat_posterior": bayes_rec.get("post_chat_posterior", {}),
                "voted_impostor": bayes_rec.get("voted_impostor"),
                "top1_correct": bayes_rec.get("top1_correct"),
            }
        )

    return {
        "bayes_tier": bayes_tier,
        "seed": seed,
        "policy_source": policy_source,
        "agent_id": env.agent_id,
        "impostor_id": env.engine.impostor_id,
        "roles": dict(env.engine.roles),
        "winner": info["winner"],
        "win_reason": info["win_reason"],
        "crewmate_win": bool(info["crewmate_win"]),
        "tasks_completed_personal": int(info["tasks_completed_personal"]),
        "tasks_completed_total": int(env.engine.tasks_completed_total),
        "total_return": round(ep_return, 3),
        "voting_accuracy": info["voting_accuracy"],
        "frames": frames,
        "meetings": detailed_meetings,
    }


def render_replay_html(replay: dict[str, Any], autoplay: bool = True) -> str:
    """Render an interactive, auto-playing 60 FPS HTML5 Canvas replay viewer for Colab."""
    uid = f"mau_{int(replay.get('seed', 0))}_{random.SystemRandom().randint(10000, 99999)}"
    payload = {
        "world": {
            "width": WORLD_WIDTH,
            "height": WORLD_HEIGHT,
            "vision": CREWMATE_VISION,
            "lightsOutVision": CREWMATE_LIGHTS_OUT_VISION,
            "tasksPerCrewmate": TASKS_PER_CREWMATE,
            "tasksWinThreshold": TASKS_WIN_THRESHOLD,
            "players": list(PLAYERS),
            "colors": {
                "P0": "#ef4444",
                "P1": "#38bdf8",
                "P2": "#22c55e",
                "P3": "#facc15",
                "P4": "#c084fc",
            },
            "rooms": {k: list(v) for k, v in ROOM_AABBS.items()},
            "roomCenters": {k: list(v) for k, v in ROOM_CENTERS.items()},
            "corridors": [list(v) for v in CORRIDOR_VISUAL_RECTS.values()],
            "tasks": [
                {"x": float(st["x"]), "y": float(st["y"]), "label": str(st["label"])}
                for st in TASK_STATIONS
            ],
            "vents": [{"x": float(v["x"]), "y": float(v["y"])} for v in VENTS],
            "button": list(EMERGENCY_BUTTON_POS),
            "lights": list(LIGHTS_PANEL_POS),
        },
        "replay": {
            "bayes_tier": int(replay["bayes_tier"]),
            "seed": int(replay["seed"]),
            "policy_source": str(replay["policy_source"]),
            "agent_id": str(replay["agent_id"]),
            "impostor_id": str(replay["impostor_id"]),
            "winner": replay["winner"],
            "win_reason": replay["win_reason"],
            "crewmate_win": bool(replay["crewmate_win"]),
            "tasks_completed_personal": int(replay["tasks_completed_personal"]),
            "tasks_completed_total": int(replay["tasks_completed_total"]),
            "voting_accuracy": (
                None
                if replay["voting_accuracy"] is None
                or not math.isfinite(float(replay["voting_accuracy"]))
                else float(replay["voting_accuracy"])
            ),
            "frames": replay["frames"],
            "meetings": replay["meetings"],
        },
        "autoplay": bool(autoplay),
    }
    safe_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")

    return f"""
<div id="{uid}_root" style="font-family:Inter,system-ui,-apple-system,sans-serif;background:#0b1220;color:#e2e8f0;border:1px solid #1e293b;border-radius:14px;padding:14px;max-width:1100px;box-sizing:border-box;">
  <style>
    #{uid}_root * {{ box-sizing:border-box; }}
    #{uid}_wrap {{ display:flex;flex-wrap:wrap;gap:14px;align-items:stretch; }}
    #{uid}_stage {{ flex:1 1 640px;min-width:300px;display:flex;flex-direction:column;gap:8px; }}
    #{uid}_canvas {{ width:100%;height:auto;border-radius:10px;border:1px solid #334155;background:#050914;display:block; }}
    #{uid}_ctrl {{ display:flex;flex-wrap:wrap;gap:8px;align-items:center;background:#111b2e;border:1px solid #1e293b;border-radius:10px;padding:8px 10px;font-size:12px; }}
    #{uid}_ctrl button {{ background:#1e293b;color:#f8fafc;border:1px solid #334155;border-radius:7px;padding:5px 10px;font-size:12px;font-weight:600;cursor:pointer; }}
    #{uid}_ctrl button:hover {{ background:#334155; }}
    #{uid}_ctrl button.active {{ background:#2563eb;border-color:#60a5fa; }}
    #{uid}_hud {{ flex:1 1 320px;min-width:280px;max-height:515px;overflow-y:auto;background:#111b2e;border:1px solid #1e293b;border-radius:10px;padding:12px;display:flex;flex-direction:column;gap:10px; }}
    .{uid}_card {{ background:#0b1324;border:1px solid #1e293b;border-radius:8px;padding:9px 10px; }}
    .{uid}_chat {{ background:#162033;border-radius:7px;padding:6px 8px;margin-top:5px;font-size:12px;line-height:1.35; }}
  </style>
  <div id="{uid}_wrap">
    <div id="{uid}_stage">
      <canvas id="{uid}_canvas" width="900" height="600"></canvas>
      <div id="{uid}_ctrl">
        <button id="{uid}_play" type="button">Pause</button>
        <button id="{uid}_restart" type="button">Restart</button>
        <button id="{uid}_nextm" type="button">Next Meeting</button>
        <span style="color:#94a3b8;margin-left:2px;">Speed:</span>
        <button class="{uid}_spd" data-spd="0.5" type="button">0.5x</button>
        <button class="{uid}_spd active" data-spd="1" type="button">1x</button>
        <button class="{uid}_spd" data-spd="2" type="button">2x</button>
        <button class="{uid}_spd" data-spd="4" type="button">4x</button>
        <input id="{uid}_scrub" type="range" min="0" max="1" step="0.05" value="0" style="flex:1 1 120px;accent-color:#38bdf8;cursor:pointer;">
        <label style="display:flex;align-items:center;gap:4px;cursor:pointer;color:#cbd5e1;user-select:none;">
          <input id="{uid}_reveal" type="checkbox" checked style="accent-color:#f43f5e;">Reveal Impostor
        </label>
      </div>
    </div>
    <div id="{uid}_hud">
      <div id="{uid}_header" class="{uid}_card"></div>
      <div id="{uid}_susp" class="{uid}_card"></div>
      <div id="{uid}_meetings" class="{uid}_card"></div>
    </div>
  </div>
</div>
<script>
(() => {{
  const DATA = {safe_json};
  const W = DATA.world;
  const R = DATA.replay;
  const frames = R.frames || [];
  if (!frames.length) return;

  const canvas = document.getElementById("{uid}_canvas");
  const ctx = canvas.getContext("2d");
  const playBtn = document.getElementById("{uid}_play");
  const restartBtn = document.getElementById("{uid}_restart");
  const nextMBtn = document.getElementById("{uid}_nextm");
  const scrub = document.getElementById("{uid}_scrub");
  const revealBox = document.getElementById("{uid}_reveal");
  const hdrEl = document.getElementById("{uid}_header");
  const suspEl = document.getElementById("{uid}_susp");
  const meetEl = document.getElementById("{uid}_meetings");
  const spdBtns = Array.from(document.querySelectorAll(".{uid}_spd"));

  scrub.max = String(Math.max(1, frames.length - 1));
  const sx = canvas.width / W.width;
  const sy = canvas.height / W.height;

  // Deterministic background stars
  const stars = Array.from({{ length: 65 }}, (_, i) => ({{
    x: ((i * 197 + 53) % W.width) * sx,
    y: ((i * 313 + 97) % W.height) * sy,
    r: 0.8 + (i % 3) * 0.55,
    a: 0.25 + (i % 5) * 0.13,
  }}));

  // Map each meeting to its exact frame index
  const meetingEvents = (R.meetings || []).map((m, idx) => {{
    let fi = frames.findIndex((f, k) => k > 0 && f.t >= m.t_called - 1e-6);
    if (fi < 0) fi = frames.length - 1;
    return {{ m, idx, fi }};
  }});

  let playhead = 0.0;
  let playing = Boolean(DATA.autoplay);
  let speed = 1.0;
  let meetingHold = 0.0;
  let activeMeetingOverlay = null;
  let shownMeetings = new Set();
  let lastTs = null;
  let animTick = 0;

  function esc(s) {{
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }}

  function lerp(a, b, t) {{ return a + (b - a) * t; }}

  function setPlayState(val) {{
    playing = val;
    playBtn.textContent = playing ? "Pause" : (playhead >= frames.length - 1 ? "Play Again" : "Play");
  }}
  setPlayState(playing);

  spdBtns.forEach((b) => {{
    b.addEventListener("click", () => {{
      speed = parseFloat(b.dataset.spd || "1");
      spdBtns.forEach((x) => x.classList.toggle("active", x === b));
    }});
  }});

  playBtn.addEventListener("click", () => {{
    if (playhead >= frames.length - 1) {{
      playhead = 0.0;
      shownMeetings.clear();
      activeMeetingOverlay = null;
      meetingHold = 0.0;
      lastHudBucket = -1;
      scrub.value = "0";
    }}
    setPlayState(!playing);
  }});

  restartBtn.addEventListener("click", () => {{
    playhead = 0.0;
    meetingHold = 0.0;
    activeMeetingOverlay = null;
    shownMeetings.clear();
    lastHudBucket = -1;
    scrub.value = "0";
    setPlayState(true);
  }});

  nextMBtn.addEventListener("click", () => {{
    const nextEv = meetingEvents.find((ev) => ev.fi > Math.floor(playhead) + 1) || meetingEvents[0];
    if (!nextEv) return;
    playhead = nextEv.fi;
    scrub.value = String(playhead);
    activeMeetingOverlay = nextEv.m;
    meetingHold = 2.6;
    shownMeetings.add(nextEv.idx);
    lastHudBucket = nextEv.fi;
    updateHud(frames[nextEv.fi]);
  }});

  scrub.addEventListener("input", () => {{
    playhead = parseFloat(scrub.value || "0");
    meetingHold = 0.0;
    activeMeetingOverlay = null;
    shownMeetings.clear();
    for (const ev of meetingEvents) {{
      if (ev.fi <= playhead + 0.5) shownMeetings.add(ev.idx);
    }}
    const idxNow = Math.min(frames.length - 1, Math.round(playhead));
    lastHudBucket = idxNow;
    updateHud(frames[idxNow]);
    setPlayState(playing);
  }});

  canvas.addEventListener("click", () => {{
    if (activeMeetingOverlay) {{
      meetingHold = 0.0;
      activeMeetingOverlay = null;
      if (playhead >= frames.length - 1) setPlayState(false);
    }}
  }});

  function drawCrewmate(x, y, color, opts) {{
    const r = opts.isMe ? 13 : 11;
    const bob = opts.moving ? Math.sin(animTick * 0.35 + opts.phase) * 2.1 : 0;
    const cy = y + bob;
    ctx.save();

    if (opts.isMe) {{
      ctx.beginPath();
      ctx.arc(x, cy, r + 6, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(255,255,255,0.85)";
      ctx.lineWidth = 2.2;
      ctx.stroke();
    }}
    if (opts.showImp) {{
      ctx.beginPath();
      ctx.arc(x, cy, r + 9, 0, Math.PI * 2);
      ctx.strokeStyle = "#f43f5e";
      ctx.lineWidth = 2.2;
      ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.setLineDash([]);
    }}
    if (opts.doingTask) {{
      const prog = (animTick % 40) / 40;
      ctx.beginPath();
      ctx.arc(x, cy, r + 6, -Math.PI / 2, -Math.PI / 2 + prog * Math.PI * 2);
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 3.0;
      ctx.stroke();
    }}

    // Backpack
    ctx.fillStyle = color;
    ctx.strokeStyle = "#090d16";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.roundRect(x - r - 4, cy - r * 0.45, 6, r * 0.95, 3);
    ctx.fill();
    ctx.stroke();

    // Main bean body
    ctx.beginPath();
    ctx.roundRect(x - r * 0.78, cy - r * 0.95, r * 1.56, r * 1.9, [r * 0.78, r * 0.78, 5, 5]);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.stroke();

    // Reflective visor
    ctx.beginPath();
    ctx.roundRect(x - r * 0.1, cy - r * 0.58, r * 0.85, r * 0.55, 4);
    ctx.fillStyle = "#bae6fd";
    ctx.fill();
    ctx.strokeStyle = "#0c4a6e";
    ctx.lineWidth = 1.2;
    ctx.stroke();

    // Label
    ctx.font = (opts.isMe ? "bold 11px" : "600 10px") + " Inter,system-ui,sans-serif";
    ctx.textAlign = "center";
    const lbl = opts.pid + (opts.isMe ? " (YOU)" : "") + (opts.showImp ? " [IMP]" : "") + (opts.doingTask ? " [TASK]" : "");
    ctx.fillStyle = "rgba(5,9,20,0.75)";
    const tw = ctx.measureText(lbl).width + 8;
    ctx.fillRect(x - tw / 2, cy - r - 18, tw, 13);
    ctx.fillStyle = opts.showImp ? "#fda4af" : (opts.isMe ? "#ffffff" : "#e2e8f0");
    ctx.fillText(lbl, x, cy - r - 8);
    ctx.restore();
  }}

  function drawDeadBody(x, y, victim) {{
    const col = W.colors[victim] || "#ef4444";
    ctx.save();
    ctx.beginPath();
    ctx.arc(x, y, 16, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(239,68,68,0.22)";
    ctx.fill();
    ctx.fillStyle = col;
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.ellipse(x, y + 3, 11, 7, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.strokeStyle = "#fca5a5";
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    ctx.moveTo(x - 6, y - 6); ctx.lineTo(x + 6, y + 6);
    ctx.moveTo(x + 6, y - 6); ctx.lineTo(x - 6, y + 6);
    ctx.stroke();
    ctx.font = "bold 10px Inter,system-ui,sans-serif";
    ctx.textAlign = "center";
    ctx.fillStyle = "#fca5a5";
    ctx.fillText(victim + " DEAD", x, y - 13);
    ctx.restore();
  }}

  let lastHudBucket = -1;
  function updateHud(fr) {{
    const winBg = R.crewmate_win ? "#064e3b" : "#4c0519";
    const winFg = R.crewmate_win ? "#34d399" : "#fb7185";
    const winTxt = R.winner ? (R.winner + " WIN (" + R.win_reason + ")") : "IN PROGRESS";
    const voteTxt = R.voting_accuracy === null ? "N/A" : Math.round(R.voting_accuracy * 100) + "%";
    const pct = Math.min(100, Math.round((fr.tasks_completed_total / W.tasksWinThreshold) * 100));

    hdrEl.innerHTML =
      `<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
         <span style="font-weight:700;font-size:13px;color:#f8fafc;">Evidence E${{R.bayes_tier}} &middot; Seed ${{R.seed}}</span>
         <span style="background:${{winBg}};color:${{winFg}};padding:2px 8px;border-radius:999px;font-size:11px;font-weight:700;">${{esc(winTxt)}}</span>
       </div>
       <div style="font-size:11px;color:#94a3b8;margin-top:4px;">Model: <b style="color:#cbd5e1;">${{esc(R.policy_source)}}</b></div>
       <div style="display:flex;justify-content:space-between;font-size:11.5px;margin-top:6px;color:#cbd5e1;">
         <span>Time: <b>${{fr.t.toFixed(1)}}s</b> (R${{fr.round}})</span>
         <span>Personal: <b>${{R.tasks_completed_personal}}/${{W.tasksPerCrewmate}}</b></span>
         <span>Votes: <b>${{voteTxt}}</b></span>
       </div>
       <div style="margin-top:6px;">
         <div style="display:flex;justify-content:space-between;font-size:11px;color:#94a3b8;margin-bottom:2px;">
           <span>Team Tasks</span><span><b>${{fr.tasks_completed_total}}/${{W.tasksWinThreshold}}</b></span>
         </div>
         <div style="height:7px;background:#1e293b;border-radius:999px;overflow:hidden;">
           <div style="width:${{pct}}%;height:100%;background:linear-gradient(90deg,#22c55e,#38bdf8);"></div>
         </div>
       </div>
       <div style="margin-top:6px;font-size:11.5px;color:#94a3b8;">
         Agent Action (${{R.agent_id}}): <span style="background:#172554;color:#93c5fd;padding:1px 6px;border-radius:5px;font-family:monospace;">${{esc(fr.agent_action)}}</span>
       </div>`;

    const reveal = revealBox.checked;
    const others = W.players.filter((p) => p !== R.agent_id);
    let suspHtml = `<div style="font-weight:700;font-size:12px;color:#cbd5e1;margin-bottom:6px;">Live Suspicion (${{R.agent_id}}'s View)</div>`;
    for (const p of others) {{
      const val = Math.round((fr.suspicion && fr.suspicion[p] ? fr.suspicion[p] : 0) * 100);
      const isDead = !(fr.alive || []).includes(p);
      const isImp = reveal && p === R.impostor_id;
      const barCol = isImp ? "#f43f5e" : (W.colors[p] || "#38bdf8");
      suspHtml +=
        `<div style="margin-bottom:5px;opacity:${{isDead ? 0.45 : 1}};">
           <div style="display:flex;justify-content:space-between;font-size:11px;margin-bottom:2px;">
             <span><b style="color:${{W.colors[p]}};">${{p}}</b>${{isImp ? ' <span style="color:#fb7185;">(IMP)</span>' : ''}}${{isDead ? ' (DEAD)' : ''}}</span>
             <span>${{val}}%</span>
           </div>
           <div style="height:6px;background:#1e293b;border-radius:999px;overflow:hidden;">
             <div style="width:${{val}}%;height:100%;background:${{barCol}};"></div>
           </div>
         </div>`;
    }}
    suspEl.innerHTML = suspHtml;

    const visibleMeetings = (R.meetings || []).filter((m) => m.t_called <= fr.t + 1e-6);
    if (!visibleMeetings.length) {{
      meetEl.innerHTML = `<div style="font-weight:700;font-size:12px;color:#cbd5e1;">Meetings & Quick Chat</div><div style="font-size:11.5px;color:#64748b;margin-top:4px;">No meetings called yet in playback...</div>`;
    }} else {{
      let mh = `<div style="font-weight:700;font-size:12px;color:#cbd5e1;margin-bottom:4px;">Meetings & Quick Chat (${{visibleMeetings.length}})</div>`;
      for (const m of visibleMeetings) {{
        const trig = m.victim ? `Body: ${{m.victim}} (${{m.body_zone || ""}})` : "Emergency Button";
        mh += `<div style="border-top:1px solid #1e293b;padding-top:6px;margin-top:6px;">
          <div style="font-size:11.5px;font-weight:700;color:#fbbf24;">M#${{m.meeting_id}} @ ${{m.t_called.toFixed(1)}}s &middot; ${{esc(m.caller)}} (${{esc(trig)}})</div>`;
        for (const ln of (m.chat_lines || [])) {{
          const tag = (ln.is_rl_agent ? " [YOU]" : "") + (reveal && ln.player === R.impostor_id ? " [IMP]" : "");
          mh += `<div class="{uid}_chat"><b style="color:${{W.colors[ln.player] || '#e2e8f0'}};">${{ln.player}}${{esc(tag)}}:</b> "${{esc(ln.text)}}"</div>`;
        }}
        const votes = Object.entries(m.votes || {{}}).sort().map(([v, tg]) => `${{v}}->${{tg}}`).join(", ");
        const ej = m.ejected ? `${{m.ejected}} (${{m.ejected_role}})` : "Nobody (Skip/Tie)";
        mh += `<div style="font-size:11px;color:#94a3b8;margin-top:4px;">Votes: ${{esc(votes)}}<br>Ejected: <b style="color:#f8fafc;">${{esc(ej)}}</b></div></div>`;
      }}
      meetEl.innerHTML = mh;
    }}
  }}

  function renderFrame() {{
    const i0 = Math.min(frames.length - 1, Math.floor(playhead));
    const i1 = Math.min(frames.length - 1, i0 + 1);
    const alpha = Math.max(0, Math.min(1, playhead - i0));
    const f0 = frames[i0];
    const f1 = frames[i1];
    const fCur = alpha < 0.5 ? f0 : f1;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#050914";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    for (const s of stars) {{
      ctx.fillStyle = `rgba(226,232,240,${{s.a}})`;
      ctx.beginPath();
      ctx.arc(s.x, s.y, s.r, 0, Math.PI * 2);
      ctx.fill();
    }}

    // Corridors
    ctx.lineWidth = 1.4;
    for (const [x1, y1, x2, y2] of W.corridors) {{
      ctx.fillStyle = "#152238";
      ctx.strokeStyle = "#334155";
      ctx.fillRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
      ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
    }}

    // Rooms
    for (const [name, box] of Object.entries(W.rooms)) {{
      const [x1, y1, x2, y2] = box;
      ctx.fillStyle = "#1b2a44";
      ctx.strokeStyle = "#475569";
      ctx.lineWidth = 2.0;
      ctx.fillRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
      ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
      const [rcx] = W.roomCenters[name];
      ctx.font = "bold 10px Inter,system-ui,sans-serif";
      ctx.textAlign = "center";
      ctx.fillStyle = "#94a3b8";
      ctx.fillText(name.toUpperCase(), rcx * sx, y1 * sy + 15);
    }}

    // Tasks, Vents, Button, Lights
    for (const st of W.tasks) {{
      ctx.fillStyle = "#facc15";
      ctx.strokeStyle = "#422006";
      ctx.lineWidth = 1;
      ctx.fillRect(st.x * sx - 4, st.y * sy - 4, 8, 8);
      ctx.strokeRect(st.x * sx - 4, st.y * sy - 4, 8, 8);
    }}
    for (const v of W.vents) {{
      ctx.fillStyle = "#a855f7";
      ctx.beginPath();
      ctx.moveTo(v.x * sx, v.y * sy - 5);
      ctx.lineTo(v.x * sx - 5, v.y * sy + 4);
      ctx.lineTo(v.x * sx + 5, v.y * sy + 4);
      ctx.closePath();
      ctx.fill();
    }}
    ctx.fillStyle = "#ef4444";
    ctx.beginPath();
    ctx.arc(W.button[0] * sx, W.button[1] * sy, 7, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#fb923c";
    ctx.fillRect(W.lights[0] * sx - 6, W.lights[1] * sy - 6, 12, 12);

    // Agent vision circle
    const mePos0 = f0.positions[R.agent_id];
    const mePos1 = f1.positions[R.agent_id] || mePos0;
    if (mePos0 && mePos1) {{
      const vx = lerp(mePos0[0], mePos1[0], alpha) * sx;
      const vy = lerp(mePos0[1], mePos1[1], alpha) * sy;
      const vr = (fCur.lights_out ? W.lightsOutVision : W.vision) * sx;
      const grad = ctx.createRadialGradient(vx, vy, 8, vx, vy, vr);
      grad.addColorStop(0, fCur.lights_out ? "rgba(239,68,68,0.16)" : "rgba(56,189,248,0.14)");
      grad.addColorStop(1, "rgba(56,189,248,0.0)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(vx, vy, vr, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = fCur.lights_out ? "rgba(248,113,113,0.45)" : "rgba(56,189,248,0.28)";
      ctx.lineWidth = 1.2;
      ctx.setLineDash([5, 4]);
      ctx.stroke();
      ctx.setLineDash([]);
    }}

    // Bodies
    for (const [bx, by, vic] of (fCur.bodies || [])) {{
      drawDeadBody(bx * sx, by * sy, vic);
    }}

    // Alive Players (smoothly interpolated)
    const reveal = revealBox.checked;
    W.players.forEach((pid, pIdx) => {{
      const p0 = f0.positions[pid];
      if (!p0) return;
      const p1 = f1.positions[pid] || p0;
      const px = lerp(p0[0], p1[0], alpha) * sx;
      const py = lerp(p0[1], p1[1], alpha) * sy;
      const moving = Math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > 0.5;
      drawCrewmate(px, py, W.colors[pid] || "#38bdf8", {{
        pid,
        isMe: pid === R.agent_id,
        showImp: reveal && pid === R.impostor_id,
        doingTask: Boolean(fCur.doing_task && fCur.doing_task[pid]),
        moving,
        phase: pIdx * 1.3,
      }});
    }});

    // Lights sabotaged top alert
    if (fCur.lights_out) {{
      ctx.fillStyle = "rgba(185,28,28,0.85)";
      ctx.fillRect(canvas.width / 2 - 95, 10, 190, 24);
      ctx.font = "bold 12px Inter,system-ui,sans-serif";
      ctx.textAlign = "center";
      ctx.fillStyle = "#fef2f2";
      ctx.fillText("LIGHTS SABOTAGED!", canvas.width / 2, 26);
    }}

    // Meeting Overlay Card during meeting hold
    if (activeMeetingOverlay && meetingHold > 0) {{
      const m = activeMeetingOverlay;
      ctx.fillStyle = "rgba(2,6,23,0.78)";
      ctx.fillRect(canvas.width / 2 - 225, canvas.height / 2 - 75, 450, 150);
      ctx.strokeStyle = m.victim ? "#ef4444" : "#facc15";
      ctx.lineWidth = 2.5;
      ctx.strokeRect(canvas.width / 2 - 225, canvas.height / 2 - 75, 450, 150);
      ctx.textAlign = "center";
      ctx.font = "bold 18px Inter,system-ui,sans-serif";
      ctx.fillStyle = m.victim ? "#fca5a5" : "#fde047";
      ctx.fillText(m.victim ? "DEAD BODY REPORTED!" : "EMERGENCY MEETING CALLED!", canvas.width / 2, canvas.height / 2 - 36);
      ctx.font = "13px Inter,system-ui,sans-serif";
      ctx.fillStyle = "#e2e8f0";
      const sub = m.victim ? `${{m.caller}} found ${{m.victim}} in ${{m.body_zone || "unknown"}}` : `${{m.caller}} pressed the Emergency Button`;
      ctx.fillText(sub, canvas.width / 2, canvas.height / 2 - 8);
      ctx.font = "bold 14px Inter,system-ui,sans-serif";
      ctx.fillStyle = m.ejected ? "#38bdf8" : "#94a3b8";
      const ej = m.ejected ? `Voted out: ${{m.ejected}} (${{m.ejected_role}})` : "Outcome: Nobody ejected (Tie / Skip)";
      ctx.fillText(ej, canvas.width / 2, canvas.height / 2 + 24);
      ctx.font = "11px Inter,system-ui,sans-serif";
      ctx.fillStyle = "#94a3b8";
      ctx.fillText("See Quick Chat messages & votes on the right ->", canvas.width / 2, canvas.height / 2 + 52);
    }} else if (playhead >= frames.length - 1.05 && R.winner) {{
      ctx.fillStyle = "rgba(2,6,23,0.76)";
      ctx.fillRect(canvas.width / 2 - 195, canvas.height - 68, 390, 50);
      ctx.strokeStyle = R.crewmate_win ? "#10b981" : "#f43f5e";
      ctx.lineWidth = 2;
      ctx.strokeRect(canvas.width / 2 - 195, canvas.height - 68, 390, 50);
      ctx.textAlign = "center";
      ctx.font = "bold 16px Inter,system-ui,sans-serif";
      ctx.fillStyle = R.crewmate_win ? "#34d399" : "#fb7185";
      ctx.fillText(`${{R.winner}} WIN!`, canvas.width / 2, canvas.height - 46);
      ctx.font = "11.5px Inter,system-ui,sans-serif";
      ctx.fillStyle = "#cbd5e1";
      ctx.fillText(`Reason: ${{R.win_reason}}`, canvas.width / 2, canvas.height - 27);
    }}

    const bucket = Math.floor(playhead);
    if (bucket !== lastHudBucket) {{
      lastHudBucket = bucket;
      updateHud(fCur);
    }}
  }}

  revealBox.addEventListener("change", () => updateHud(frames[Math.min(frames.length - 1, Math.round(playhead))]));

  function tick(ts) {{
    if (lastTs === null) lastTs = ts;
    const dt = Math.min(0.1, (ts - lastTs) / 1000.0);
    lastTs = ts;
    animTick += 1;

    if (playing) {{
      if (meetingHold > 0) {{
        meetingHold -= dt * Math.max(0.75, speed * 0.75);
        if (meetingHold <= 0) {{
          meetingHold = 0;
          activeMeetingOverlay = null;
          if (playhead >= frames.length - 1) {{
            setPlayState(false);
          }}
        }}
      }} else {{
        const prevP = playhead;
        playhead = Math.min(frames.length - 1, playhead + dt * 5.0 * speed);
        for (const ev of meetingEvents) {{
          if (!shownMeetings.has(ev.idx) && prevP < ev.fi && playhead >= ev.fi) {{
            playhead = ev.fi;
            activeMeetingOverlay = ev.m;
            meetingHold = 2.4;
            shownMeetings.add(ev.idx);
            lastHudBucket = ev.fi;
            updateHud(frames[ev.fi]);
            break;
          }}
        }}
        scrub.value = String(playhead);
        if (playhead >= frames.length - 1 && meetingHold <= 0) {{
          setPlayState(false);
        }}
      }}
    }}

    renderFrame();
    requestAnimationFrame(tick);
  }}

  updateHud(frames[0]);
  requestAnimationFrame(tick);
}})();
</script>
""".strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E1..E4 Crewmate A2C Experiment Sweep.")
    parser.add_argument("--preset", choices=tuple(SWEEP_PRESETS), default="standard")
    parser.add_argument("--output-dir", default="results/e1_e4_sweep")
    parser.add_argument("--n-episodes", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    res = run_tier_sweep(
        preset=args.preset,
        n_episodes=args.n_episodes,
        eval_episodes=args.eval_episodes,
        output_dir=args.output_dir,
        resume=not args.no_resume,
    )
    print("\n=== Tier E1..E4 Summary ===")
    for row in res["tier_summary"]:
        print(row)


if __name__ == "__main__":
    main()
