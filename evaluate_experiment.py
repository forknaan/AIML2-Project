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
from pathlib import Path
from typing import Any

import numpy as np
import torch

from a2c import A2CConfig, ActorCriticNet, evaluate_policy, load_checkpoint, train_a2c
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
        f"episodes={ep_budget} | seeds={seed_list} | eval_episodes={eval_budget} | out={out_dir}"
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
                        f"(win={cached_eval['win_rate']:.3f}, vote={cached_eval['voting_accuracy']})"
                    )

            if loaded_existing:
                continue

            print(f"\n>>> Training Crewmate A2C | Tier E{tier} | seed={seed}")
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
                train_res["net"], eval_env, n_episodes=eval_budget, seed=60000 + seed * 100 + tier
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
                f"vote_acc={ev['voting_accuracy']} | ret={ev['mean_return']:.2f}"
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
    done = False
    ep_return = 0.0
    steps = 0
    while not done and steps < 1200:
        action, _, _, _ = net.act(obs, info["action_mask"], greedy=greedy)
        obs, rew, done, info = env.step(action)
        ep_return += float(rew)
        steps += 1
        frames.append(_capture_frame(ACTION_NAMES[action]))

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
