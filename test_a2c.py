"""Fast verification suite for Module 3 (`a2c.py`: Crewmate Advantage Actor-Critic).

Covers all Section 6 Module 3 checklist requirements in ARCHITECTURE_PLAN.md:
1. Masked softmax gives exact 0.0 probability on illegal actions, finite log-probs,
   finite entropy, and clean gradients (including single-legal-action edge case).
2. Numerical unit test for backward n-step returns and advantages (`terminal` and
   `bootstrapped` cases).
3. Fast 3-episode Crewmate smoke training run logging finite losses, writing
   `metrics_log.csv`, verifying checkpoint save/load parity, and running `evaluate_policy`.
"""

from __future__ import annotations

import csv
from pathlib import Path
import tempfile

import numpy as np
import torch

from a2c import (
    A2CConfig,
    ActorCriticNet,
    compute_n_step_returns_and_advantages,
    evaluate_policy,
    load_checkpoint,
    train_a2c,
)
from env import NUM_ACTIONS, OBS_DIM, MiniAmongUsEnv


def test_masked_policy_zero_illegal_prob() -> None:
    """Verify masked softmax assigns exact 0.0 to illegal actions and clean finite gradients."""
    torch.manual_seed(0)
    net = ActorCriticNet(obs_dim=OBS_DIM, num_actions=NUM_ACTIONS, hidden_dim=64)
    obs = torch.randn(3, OBS_DIM, requires_grad=True)
    masks = torch.tensor(
        [
            [True] + [False] * (NUM_ACTIONS - 1),  # 1 legal action only (edge case)
            [True, False, True, False, True] + [False] * (NUM_ACTIONS - 5),
            [True] * NUM_ACTIONS,
        ],
        dtype=torch.bool,
    )

    probs, safe_log_probs, entropy, value = net.masked_policy(obs, masks)
    illegal = probs[~masks]
    assert float(illegal.abs().max().item()) == 0.0, f"Illegal prob nonzero: {illegal}"
    assert torch.allclose(probs.sum(dim=-1), torch.ones(3), atol=1e-6)
    assert torch.all(torch.isfinite(safe_log_probs))
    assert torch.all(torch.isfinite(entropy))
    assert float(entropy[0].item()) == 0.0, f"Single legal action entropy must be 0, got {entropy[0]}"

    loss = -(safe_log_probs[:, 0].mean()) + 0.5 * (value ** 2).mean() - 0.01 * entropy.mean()
    loss.backward()
    for name, param in net.named_parameters():
        assert param.grad is not None and torch.all(torch.isfinite(param.grad)), f"Bad grad in {name}"


def test_n_step_returns_and_advantages_numerical() -> None:
    """Verify backward n-step return and advantage calculation against exact math."""
    rewards = [1.0, -0.5, 2.0]
    values = torch.tensor([0.5, 1.0, 1.5], dtype=torch.float32)
    gamma = 0.9

    # Case 1: Terminal end (bootstrap = 0.0)
    # R2 = 2.0, R1 = -0.5 + 0.9*2.0 = 1.3, R0 = 1.0 + 0.9*1.3 = 2.17
    ret_term, adv_term = compute_n_step_returns_and_advantages(
        rewards, values, bootstrap_value=0.0, gamma=gamma
    )
    exp_term = torch.tensor([2.17, 1.3, 2.0], dtype=torch.float32)
    assert torch.allclose(ret_term, exp_term, atol=1e-5)
    assert torch.allclose(adv_term, exp_term - values, atol=1e-5)

    # Case 2: Non-terminal end (bootstrap = 2.5)
    # R2 = 2.0 + 0.9*2.5 = 4.25, R1 = -0.5 + 0.9*4.25 = 3.325, R0 = 1.0 + 0.9*3.325 = 3.9925
    ret_boot, adv_boot = compute_n_step_returns_and_advantages(
        rewards, values, bootstrap_value=2.5, gamma=gamma
    )
    exp_boot = torch.tensor([3.9925, 3.325, 4.25], dtype=torch.float32)
    assert torch.allclose(ret_boot, exp_boot, atol=1e-5)
    assert torch.allclose(adv_boot, exp_boot - values, atol=1e-5)


def test_crewmate_smoke_training_and_checkpoint() -> None:
    """Run a 3-episode smoke training run, check CSV logs, checkpoint parity, & eval."""
    env = MiniAmongUsEnv(
        role_mode="crewmate",
        bayes_tier=4,
        meeting_mode="bayes_net",
        bayes_model_path="models/human_bayes_net.json",
        bayes_n_samples=300,
        rrt_max_iter=100,
        seed=77,
    )
    cfg = A2CConfig(hidden_dim=64, rollout_steps=10, device="cpu")
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_p = Path(tmpdir) / "metrics_log.csv"
        ckpt_p = Path(tmpdir) / "ckpt.pt"
        res = train_a2c(
            env,
            n_episodes=3,
            config=cfg,
            seed=77,
            metrics_csv_path=csv_p,
            checkpoint_path=ckpt_p,
            log_every=0,
        )
        assert len(res["episode_logs"]) == 3
        assert csv_p.exists() and ckpt_p.exists()
        for row in res["episode_logs"]:
            assert np.isfinite(row["policy_loss"])
            assert np.isfinite(row["value_loss"])
            assert np.isfinite(row["entropy"])

        with csv_p.open("r", encoding="utf-8", newline="") as f:
            csv_rows = list(csv.DictReader(f))
        assert len(csv_rows) == 3

        loaded_net, meta = load_checkpoint(ckpt_p, device="cpu")
        assert meta["bayes_tier"] == 4 and meta["episodes"] == 3
        obs_test, info_test = env.reset(seed=99)
        p1, _, _, v1 = res["net"].masked_policy(
            torch.tensor(obs_test).unsqueeze(0), torch.tensor(info_test["action_mask"]).unsqueeze(0)
        )
        p2, _, _, v2 = loaded_net.masked_policy(
            torch.tensor(obs_test).unsqueeze(0), torch.tensor(info_test["action_mask"]).unsqueeze(0)
        )
        assert torch.allclose(p1, p2, atol=1e-6) and torch.allclose(v1, v2, atol=1e-6)

        ev = evaluate_policy(loaded_net, env, n_episodes=2, seed=500, greedy=False)
        assert ev["n_episodes"] == 2 and 0.0 <= ev["win_rate"] <= 1.0


def main() -> None:
    test_masked_policy_zero_illegal_prob()
    print("[PASS] Masked softmax zero illegal probabilities & finite gradients verified.")

    test_n_step_returns_and_advantages_numerical()
    print("[PASS] Numerical backward n-step returns & advantages verified.")

    test_crewmate_smoke_training_and_checkpoint()
    print("[PASS] Crewmate A2C smoke run, metrics CSV, checkpoint round-trip, & eval verified.")


if __name__ == "__main__":
    main()
