"""From-scratch single-process Advantage Actor-Critic (A2C) for Mini-Among Us 2D.

Implements Module 3 of ARCHITECTURE_PLAN.md (Post-Fall-Break RL technique)
using PyTorch + NumPy + `env.py` (zero external RL libraries):
- Shared `LayerNorm(112) -> Linear(128) -> ReLU -> Linear(128) -> ReLU` trunk
  with separate Actor (`15` logits) and Critic (`1` scalar value) heads.
- Exact Invalid Action Masking (`-1e9` masked logits + zeroed masked probabilities
  + safe masked entropy with zero `NaN`s).
- Standard n-step bootstrapped returns ($R_k = r_k + \\gamma R_{k+1}$) and advantages
  ($A_k = R_k - V_\\phi(o_k)$) with Adam optimization, gradient norm clipping, and
  linear entropy decay.
- Per-episode telemetry logging (`metrics_log.csv`), checkpoint save/load, and
  held-out policy evaluation.

References:
- Mnih, V., et al. (2016), "Asynchronous Methods for Deep Reinforcement Learning",
  ICML 2016 (A2C/A3C policy + value + entropy formulation).
- Sutton, R. S., & Barto, A. G. (2018), *Reinforcement Learning: An Introduction*
  (2nd ed.), MIT Press.
- Huang, S., & Ontanon, S. (2022), "A Closer Look at Invalid Action Masking in Policy
  Gradient Algorithms", FLAIRS-35.
- Paszke, A., et al. (2019), *PyTorch*, NeurIPS 32; Harris, C. R., et al. (2020),
  *NumPy*, Nature 585; CMU 07-380 Lec 14; see REFERENCES.md.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env import NUM_ACTIONS, OBS_DIM, MiniAmongUsEnv


@dataclass(frozen=True)
class A2CConfig:
    """Hyperparameters for single-process n-step A2C (ARCHITECTURE_PLAN.md Module 3)."""

    obs_dim: int = OBS_DIM
    num_actions: int = NUM_ACTIONS
    hidden_dim: int = 128
    gamma: float = 0.99
    lr: float = 1e-3
    rollout_steps: int = 20
    value_coef: float = 0.5
    entropy_coef_start: float = 0.02
    entropy_coef_end: float = 0.005
    max_grad_norm: float = 40.0
    device: str = "cpu"


def _resolve_device(device_spec: str) -> torch.device:
    spec = device_spec.lower().strip()
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def _ortho_init(layer: nn.Linear, gain: float) -> None:
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, 0.0)


class ActorCriticNet(nn.Module):
    """Shared-trunk Actor-Critic network with exact invalid action masking."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        num_actions: int = NUM_ACTIONS,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.num_actions = int(num_actions)
        self.hidden_dim = int(hidden_dim)

        self.norm = nn.LayerNorm(self.obs_dim)
        self.fc1 = nn.Linear(self.obs_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.actor_head = nn.Linear(self.hidden_dim, self.num_actions)
        self.critic_head = nn.Linear(self.hidden_dim, 1)

        _ortho_init(self.fc1, math.sqrt(2.0))
        _ortho_init(self.fc2, math.sqrt(2.0))
        _ortho_init(self.actor_head, 0.01)
        _ortho_init(self.critic_head, 1.0)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(raw_logits, value)` for `[..., obs_dim]` float observations."""
        x = F.relu(self.fc1(self.norm(obs)))
        x = F.relu(self.fc2(x))
        logits = self.actor_head(x)
        value = self.critic_head(x).squeeze(-1)
        return logits, value

    def masked_policy(
        self, obs: torch.Tensor, action_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(probs, safe_log_probs, entropy, value)` with `-1e9` masking (Huang & Ontanon, 2022)."""
        logits, value = self.forward(obs)
        mask_bool = action_mask.to(dtype=torch.bool, device=logits.device)

        # Ensure at least action 0 stays valid defensively if an empty mask were ever passed
        any_valid = mask_bool.any(dim=-1, keepdim=True)
        if not bool(any_valid.all()):
            fallback = torch.zeros_like(mask_bool)
            fallback[..., 0] = True
            mask_bool = torch.where(any_valid, mask_bool, fallback)

        masked_logits = logits.masked_fill(~mask_bool, -1e9)
        log_probs = F.log_softmax(masked_logits, dim=-1)
        probs = torch.exp(log_probs) * mask_bool.to(dtype=logits.dtype)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        safe_log_probs = torch.where(mask_bool, log_probs, torch.zeros_like(log_probs))
        entropy = -(probs * safe_log_probs).sum(dim=-1)
        return probs, safe_log_probs, entropy, value

    def act(
        self,
        obs_np: np.ndarray,
        action_mask_np: np.ndarray,
        greedy: bool = False,
    ) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select legal discrete action on single `(obs_dim,)` input with policy/value tensors."""
        device = next(self.parameters()).device
        obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device).unsqueeze(0)
        mask_t = torch.as_tensor(action_mask_np, dtype=torch.bool, device=device).unsqueeze(0)
        probs, safe_log_probs, entropy, value = self.masked_policy(obs_t, mask_t)
        if greedy:
            action_t = probs.argmax(dim=-1)
        else:
            dist = torch.distributions.Categorical(probs=probs)
            action_t = dist.sample()
        log_prob = safe_log_probs.gather(-1, action_t.unsqueeze(-1)).squeeze(-1).squeeze(0)
        return int(action_t.item()), log_prob, entropy.squeeze(0), value.squeeze(0)


def compute_n_step_returns_and_advantages(
    rewards: list[float] | np.ndarray,
    values: torch.Tensor,
    bootstrap_value: float | torch.Tensor,
    gamma: float = 0.99,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact backward n-step returns `R_k = r_k + gamma * R_{k+1}` & `A_k = R_k - V(o_k)`."""
    n = len(rewards)
    if n == 0:
        raise ValueError("rewards must be non-empty")
    returns_list = [0.0] * n
    running_r = float(bootstrap_value.item() if isinstance(bootstrap_value, torch.Tensor) else bootstrap_value)
    for k in range(n - 1, -1, -1):
        running_r = float(rewards[k]) + float(gamma) * running_r
        returns_list[k] = running_r
    returns_t = torch.tensor(returns_list, dtype=values.dtype, device=values.device)
    advantages_t = returns_t - values
    return returns_t, advantages_t


def save_checkpoint(
    path: str | Path,
    net: ActorCriticNet,
    config: A2CConfig | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save ActorCriticNet weights, architecture dimensions, and metadata."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "obs_dim": net.obs_dim,
            "num_actions": net.num_actions,
            "hidden_dim": net.hidden_dim,
            "state_dict": net.state_dict(),
            "config": asdict(config) if config is not None else {},
            "metadata": dict(metadata or {}),
        },
        out,
    )


def load_checkpoint(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[ActorCriticNet, dict[str, Any]]:
    """Restore an `ActorCriticNet` checkpoint cleanly."""
    dev = _resolve_device(str(device))
    ckpt = torch.load(Path(path), map_location=dev, weights_only=True)
    net = ActorCriticNet(
        obs_dim=int(ckpt.get("obs_dim", OBS_DIM)),
        num_actions=int(ckpt.get("num_actions", NUM_ACTIONS)),
        hidden_dim=int(ckpt.get("hidden_dim", 128)),
    ).to(dev)
    net.load_state_dict(ckpt["state_dict"])
    return net, dict(ckpt.get("metadata", {}))


def _summarize_episode_meetings(info: dict[str, Any]) -> tuple[float, float]:
    meetings = info.get("meetings", [])
    votes = [m["voted_impostor"] for m in meetings if m.get("voted_impostor") is not None]
    top1s = [m["top1_correct"] for m in meetings if m.get("top1_correct") is not None]
    vote_acc = (sum(1 for x in votes if x) / len(votes)) if votes else float("nan")
    top1_acc = (sum(1 for x in top1s if x) / len(top1s)) if top1s else float("nan")
    return vote_acc, top1_acc


def train_a2c(
    env: MiniAmongUsEnv,
    n_episodes: int = 100,
    config: A2CConfig | None = None,
    seed: int = 42,
    metrics_csv_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    log_every: int = 25,
    log_interval_sec: float = 20.0,
) -> dict[str, Any]:
    """Train Crewmate `ActorCriticNet` via single-process n-step A2C (Mnih et al., 2016)."""
    if n_episodes <= 0:
        raise ValueError(f"n_episodes must be positive, got {n_episodes}")
    cfg = config or A2CConfig()
    dev = _resolve_device(cfg.device)
    torch.manual_seed(seed)
    np.random.seed(seed)

    net = ActorCriticNet(
        obs_dim=cfg.obs_dim, num_actions=cfg.num_actions, hidden_dim=cfg.hidden_dim
    ).to(dev)
    net.train()
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr)

    episode_logs: list[dict[str, Any]] = []
    global_steps = 0
    last_log_t = time.perf_counter()

    for ep in range(1, n_episodes + 1):
        obs, info = env.reset(seed=seed * 10000 + ep)
        done = False
        ep_return = 0.0
        ep_steps = 0
        ep_p_losses: list[float] = []
        ep_v_losses: list[float] = []
        ep_entropies: list[float] = []

        frac = (ep - 1) / max(1, n_episodes - 1)
        entropy_coef = cfg.entropy_coef_start + frac * (cfg.entropy_coef_end - cfg.entropy_coef_start)

        while not done and ep_steps < 600:
            log_probs_buf: list[torch.Tensor] = []
            entropies_buf: list[torch.Tensor] = []
            values_buf: list[torch.Tensor] = []
            rewards_buf: list[float] = []

            for _ in range(cfg.rollout_steps):
                action, log_p, ent, val = net.act(obs, info["action_mask"], greedy=False)
                next_obs, reward, step_done, next_info = env.step(action)

                log_probs_buf.append(log_p)
                entropies_buf.append(ent)
                values_buf.append(val)
                rewards_buf.append(float(reward))

                ep_return += float(reward)
                ep_steps += 1
                global_steps += 1
                obs = next_obs
                info = next_info
                if step_done or ep_steps >= 600:
                    done = bool(step_done)
                    break

            if done:
                bootstrap_val = 0.0
            else:
                with torch.no_grad():
                    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=dev).unsqueeze(0)
                    _, boot_t = net.forward(obs_t)
                    bootstrap_val = float(boot_t.squeeze(0).item())

            values_t = torch.stack(values_buf)
            log_probs_t = torch.stack(log_probs_buf)
            entropies_t = torch.stack(entropies_buf)

            returns_t, advantages_t = compute_n_step_returns_and_advantages(
                rewards_buf, values_t, bootstrap_val, gamma=cfg.gamma
            )

            adv_det = advantages_t.detach()
            if adv_det.numel() > 1:
                adv_det = (adv_det - adv_det.mean()) / (adv_det.std(unbiased=False) + 1e-8)
            policy_loss = -(log_probs_t * adv_det).mean()
            value_loss = 0.5 * cfg.value_coef * F.mse_loss(values_t, returns_t)
            entropy_loss = -entropy_coef * entropies_t.mean()
            total_loss = policy_loss + value_loss + entropy_loss

            optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
            optimizer.step()

            ep_p_losses.append(float(policy_loss.item()))
            ep_v_losses.append(float(value_loss.item()))
            ep_entropies.append(float(entropies_t.mean().item()))

        vote_acc, top1_acc = _summarize_episode_meetings(info)
        rec = {
            "global_steps": global_steps,
            "episode": ep,
            "bayes_tier": int(info["bayes_tier"]),
            "seed": int(seed),
            "episode_return": round(ep_return, 4),
            "crewmate_win": 1 if info.get("crewmate_win") else 0,
            "win_reason": str(info.get("win_reason") or "TIMEOUT"),
            "voting_accuracy": round(vote_acc, 4) if not math.isnan(vote_acc) else "",
            "top1_meeting_acc": round(top1_acc, 4) if not math.isnan(top1_acc) else "",
            "tasks_completed": int(info.get("tasks_completed_personal", 0)),
            "policy_loss": round(float(np.mean(ep_p_losses)), 5),
            "value_loss": round(float(np.mean(ep_v_losses)), 5),
            "entropy": round(float(np.mean(ep_entropies)), 5),
            "episode_steps": ep_steps,
        }
        episode_logs.append(rec)

        now_t = time.perf_counter()
        periodic_hit = log_every > 0 and (ep == 1 or ep % log_every == 0 or ep == n_episodes)
        timer_hit = log_interval_sec > 0 and (now_t - last_log_t) >= log_interval_sec
        if periodic_hit or timer_hit:
            recent = episode_logs[max(0, ep - 20) :]
            r_win = 100.0 * float(np.mean([r["crewmate_win"] for r in recent]))
            r_ret = float(np.mean([r["episode_return"] for r in recent]))
            print(
                f"  [E{env.bayes_tier} seed={seed}] ep {ep:3d}/{n_episodes} | "
                f"steps={global_steps:5d} | win(20)={r_win:5.1f}% | "
                f"ret(20)={r_ret:6.2f} | H={rec['entropy']:.3f}",
                flush=True,
            )
            last_log_t = now_t

    if metrics_csv_path is not None:
        csv_p = Path(metrics_csv_path)
        csv_p.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(episode_logs[0].keys())
        with csv_p.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(episode_logs)

    if checkpoint_path is not None:
        save_checkpoint(
            checkpoint_path,
            net,
            config=cfg,
            metadata={"bayes_tier": env.bayes_tier, "seed": seed, "episodes": n_episodes},
        )

    return {
        "net": net,
        "config": cfg,
        "episode_logs": episode_logs,
        "global_steps": global_steps,
    }


@torch.no_grad()
def evaluate_policy(
    net: ActorCriticNet,
    env: MiniAmongUsEnv,
    n_episodes: int = 30,
    seed: int = 10000,
    greedy: bool = False,
    log_interval_sec: float = 20.0,
) -> dict[str, Any]:
    """Evaluate a trained Crewmate A2C policy across `n_episodes` held-out games."""
    was_training = net.training
    net.eval()

    wins = 0
    wins_eject = 0
    wins_tasks = 0
    returns: list[float] = []
    tasks_list: list[int] = []
    steps_list: list[int] = []
    vote_hits = 0
    vote_total = 0
    top1_hits = 0
    top1_total = 0
    last_log_t = time.perf_counter()

    for ep in range(1, n_episodes + 1):
        obs, info = env.reset(seed=seed + ep)
        done = False
        ep_ret = 0.0
        ep_steps = 0
        while not done and ep_steps < 600:
            action, _, _, _ = net.act(obs, info["action_mask"], greedy=greedy)
            obs, reward, done, info = env.step(action)
            ep_ret += float(reward)
            ep_steps += 1

        returns.append(ep_ret)
        tasks_list.append(int(info.get("tasks_completed_personal", 0)))
        steps_list.append(ep_steps)
        if info.get("crewmate_win"):
            wins += 1
            if info.get("win_reason") == "IMPOSTOR_EJECTED":
                wins_eject += 1
            elif info.get("win_reason") == "TASKS_COMPLETED":
                wins_tasks += 1

        for m in info.get("meetings", []):
            if m.get("voted_impostor") is not None:
                vote_total += 1
                if m["voted_impostor"]:
                    vote_hits += 1
            if m.get("top1_correct") is not None:
                top1_total += 1
                if m["top1_correct"]:
                    top1_hits += 1

        now_t = time.perf_counter()
        if log_interval_sec > 0 and (now_t - last_log_t) >= log_interval_sec:
            print(
                f"  [EVAL progress E{env.bayes_tier}] ep {ep:3d}/{n_episodes} | "
                f"win={100.0 * wins / ep:5.1f}% | mean_ret={np.mean(returns):6.2f}",
                flush=True,
            )
            last_log_t = now_t

    if was_training:
        net.train()

    return {
        "n_episodes": n_episodes,
        "win_rate": round(wins / n_episodes, 4),
        "win_by_ejection_rate": round(wins_eject / n_episodes, 4),
        "win_by_tasks_rate": round(wins_tasks / n_episodes, 4),
        "voting_accuracy": round(vote_hits / vote_total, 4) if vote_total > 0 else float("nan"),
        "top1_meeting_acc": round(top1_hits / top1_total, 4) if top1_total > 0 else float("nan"),
        "mean_return": round(float(np.mean(returns)), 3),
        "mean_tasks_completed": round(float(np.mean(tasks_list)), 3),
        "mean_steps": round(float(np.mean(steps_list)), 2),
        "vote_total": vote_total,
    }
