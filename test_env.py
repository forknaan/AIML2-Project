"""Verification suite for Module 2 (`env.py`: Partial-Observability RL Env).

Covers every Section 6 Module 2 checklist requirement in ARCHITECTURE_PLAN.md:
1. `OBS_DIM == 112`, contiguous `OBS_SPEC` slices, `float32` dtype, and finite bounds.
2. Zero partial-observability leakage (mutating off-vision players/bodies
   changes `obs` and `action_mask` by 0.0).
3. Exact `tactical_rrt` legal action masking across Crewmate and Impostor states
   plus `ValueError` enforcement on masked actions.
4. Option B Two-Pass Bayes-Guided Meeting integration inside `MiniAmongUsEnv`
   (Pass 1 delegates to `AmongUsBayesNet.choose_meeting_chat`, Pass 2 updates
   `obs[94:98]` suspicion slice to sum to 1.0, and logs voting accuracy telemetry).
5. Full episode completion across `bayes_tier` in {1, 2, 3, 4} using
   `models/human_bayes_net.json`, plus `"heuristic"` mode and `"impostor"` role_mode,
   with exact `sum(reward_terms.values()) == reward`.
6. Multi-episode headless throughput benchmark in `tactical_rrt` + `bayes_net` mode.
"""

from __future__ import annotations

import math
from pathlib import Path
import time

import numpy as np

from engine import PLAYERS, ROOM_CENTERS
from env import ACTION_NAMES, NUM_ACTIONS, OBS_DIM, OBS_SPEC, MiniAmongUsEnv
from social_bayes import AmongUsBayesNet


def test_obs_spec_shape_and_bounds() -> None:
    """Verify `OBS_DIM == 112`, contiguous `OBS_SPEC` slices, float32 dtype, and finite values."""
    assert OBS_DIM == 112
    assert len(ACTION_NAMES) == NUM_ACTIONS == 15
    pos = 0
    for name, lo, hi in OBS_SPEC:
        assert lo == pos, f"Non-contiguous OBS_SPEC at {name}: expected {pos}, got {lo}"
        assert hi > lo
        pos = hi
    assert pos == OBS_DIM

    env = MiniAmongUsEnv(role_mode="crewmate", bayes_tier=4, meeting_mode="heuristic", seed=1)
    obs, info = env.reset(seed=10)
    assert isinstance(obs, np.ndarray)
    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert info["action_mask"].shape == (NUM_ACTIONS,)
    assert info["action_mask"].dtype == np.bool_


def test_zero_partial_observability_leakage() -> None:
    """Mutating off-vision players and dead bodies produces 0.0 delta in `obs` & `action_mask`."""
    env = MiniAmongUsEnv(role_mode="crewmate", bayes_tier=4, meeting_mode="heuristic", seed=7)
    env.reset(seed=7)
    eng = env.engine
    crew_slot = next(p for p in PLAYERS if eng.roles[p] == "CREWMATE")
    other = next(p for p in PLAYERS if p != crew_slot and eng.roles[p] == "CREWMATE")
    env.reset(seed=7, agent_slot=crew_slot)
    eng = env.engine

    eng.positions[crew_slot] = ROOM_CENTERS["Cafeteria"]
    eng.positions[other] = (120.0, 560.0)  # Reactor (wall-occluded & >220px away)
    eng.velocities[other] = (10.0, -20.0)
    eng.is_doing_task[other] = False
    eng.bodies = [{"victim": "P4", "x": 1060.0, "y": 680.0, "zone": "Electrical", "t_killed": 5.0}]

    obs_raw_a = eng.get_observation(crew_slot)
    assert all(vp["player_id"] != other for vp in obs_raw_a["visible_players"])
    assert len(obs_raw_a["visible_bodies"]) == 0
    vec_a = env._build_obs(obs_raw_a)
    mask_a = env.get_action_mask(obs_raw_a)

    # Mutate hidden off-vision coordinates, velocities, task flag, and dead body coordinates
    eng.positions[other] = (1050.0, 140.0)  # Admin
    eng.velocities[other] = (-130.0, 95.0)
    eng.is_doing_task[other] = True
    eng.bodies[0]["x"] = 280.0
    eng.bodies[0]["y"] = 140.0

    obs_raw_b = eng.get_observation(crew_slot)
    vec_b = env._build_obs(obs_raw_b)
    mask_b = env.get_action_mask(obs_raw_b)

    # Ensure teammates_use_bayes=True also keeps 0.0 partial-obs leakage
    env_b = MiniAmongUsEnv(
        role_mode="crewmate",
        bayes_tier=4,
        meeting_mode="bayes_net",
        bayes_model_path="models/human_bayes_net.json",
        teammates_use_bayes=True,
        seed=7,
    )
    env_b.reset(seed=7, agent_slot=crew_slot)
    env_b.engine.positions[crew_slot] = ROOM_CENTERS["Cafeteria"]
    env_b.engine.positions[other] = (120.0, 560.0)
    vec_b1 = env_b._build_obs(env_b.engine.get_observation(crew_slot))
    env_b.engine.positions[other] = (1050.0, 140.0)
    vec_b2 = env_b._build_obs(env_b.engine.get_observation(crew_slot))
    assert float(np.max(np.abs(vec_b1 - vec_b2))) == 0.0, "teammates_use_bayes leaked into obs!"

    # Verify GO_NEAREST_TASK (action=1) walks to station, auto-interacts, & finishes a task
    env_t = MiniAmongUsEnv(role_mode="crewmate", bayes_tier=4, meeting_mode="heuristic", seed=17)
    _, info_t = env_t.reset(seed=17)
    for p in PLAYERS:
        if p != env_t.agent_id:
            env_t.engine.roles[p] = "CREWMATE"  # isolate navigation + task channeling test
    env_t.engine.kill_cooldown = 999.0
    done_t = False
    for _ in range(90):
        if done_t or info_t["tasks_completed_personal"] >= 1:
            break
        act_t = 1 if info_t["action_mask"][1] else 0
        _, _, done_t, info_t = env_t.step(act_t)
    assert info_t["tasks_completed_personal"] >= 1, (
        f"Expected GO_NEAREST_TASK to complete >=1 task, got {info_t['tasks_completed_personal']}"
    )

    max_diff = float(np.max(np.abs(vec_a - vec_b)))
    assert max_diff == 0.0, f"Partial observability leak detected: max diff = {max_diff}"
    assert np.array_equal(mask_a, mask_b), "Action mask leaked off-vision state!"


def test_action_masks_crewmate_and_impostor() -> None:
    """Verify Crewmate vs Impostor masks and ValueError guard on illegal masked actions."""
    env_c = MiniAmongUsEnv(role_mode="crewmate", bayes_tier=4, meeting_mode="heuristic", seed=11)
    _, info_c = env_c.reset(seed=11)
    m_c = info_c["action_mask"]
    assert m_c[0] and m_c[1] and np.all(m_c[5:10])
    assert not m_c[2]
    assert not m_c[12] and not m_c[13] and not m_c[14]

    env_c.engine.lights_out = True
    m_lights = env_c.get_action_mask()
    assert bool(m_lights[2])

    # While channeling a task, pointless room patrols & emergency button are masked off
    me_c = env_c.agent_id
    other_c = next(p for p in PLAYERS if p != me_c)
    env_c.engine.is_doing_task[me_c] = True
    env_c.engine.positions[other_c] = env_c.engine.positions[me_c]
    m_doing = env_c.get_action_mask()
    assert bool(m_doing[0]) and bool(m_doing[1]) and bool(m_doing[10])
    assert not bool(m_doing[4]) and not bool(np.any(m_doing[5:10]))
    env_c.engine.is_doing_task[me_c] = False
    m_lights = env_c.get_action_mask()

    illegal = int(np.where(~m_lights)[0][0])
    raised = False
    try:
        env_c.step(illegal)
    except ValueError:
        raised = True
    assert raised, "Expected ValueError when stepping masked-off illegal action"

    env_i = MiniAmongUsEnv(role_mode="impostor", bayes_tier=4, meeting_mode="heuristic", seed=19)
    env_i.reset(seed=19)
    imp = env_i.agent_id
    env_i.engine.kill_cooldown = 0.0
    env_i.engine.sabotage_cooldown = 0.0
    env_i.engine.vent_cooldown = 0.0
    victim = next(p for p in PLAYERS if p != imp)
    env_i.engine.positions[imp] = (135.0, 265.0)  # Near Vent_Medbay
    env_i.engine.positions[victim] = (165.0, 265.0)
    m_i = env_i.get_action_mask()
    assert m_i[12], "Impostor KILL should be unmasked within KILL_RANGE at 0s cooldown"
    assert m_i[13], "Impostor VENT should be unmasked near Vent_Medbay"
    assert m_i[14], "Impostor SABOTAGE_LIGHTS should be unmasked when lights are on & CD=0"


def test_option_b_two_pass_bayes_meeting_integration() -> None:
    """Verify Pass 1 delegates to choose_meeting_chat and Pass 2 updates obs[94:98] & votes."""
    model_path = Path("models/human_bayes_net.json")
    assert model_path.exists(), f"Expected saved Bayes model at {model_path}"
    net = AmongUsBayesNet.load(model_path)

    env = MiniAmongUsEnv(
        role_mode="crewmate",
        bayes_tier=4,
        meeting_mode="bayes_net",
        bayes_net=net,
        bayes_n_samples=600,
        seed=23,
    )
    env.reset(seed=23)
    me = env.agent_id
    suspect = env.engine.impostor_id

    env.engine.emergency_cooldown = 0.0
    env.engine.positions[me] = (600.0, 190.0)
    env._player_mem[suspect]["seen_ever"] = True
    env._player_mem[suspect]["last_x"] = 900.0
    env._player_mem[suspect]["last_y"] = 580.0
    env._player_mem[suspect]["last_room"] = "Electrical"
    env._player_mem[suspect]["last_seen_t"] = 4.0
    env._player_mem[suspect]["seen_ticks"] = 5
    env._player_mem[suspect]["alone_ticks"] = 4
    env._player_mem[suspect]["witness_ids"] = {me}
    env._player_mem[suspect]["task_bar_discrepancy"] = 1
    env.engine.round_sightings[me].append(
        {"t": 4.0, "time_str": "0:04", "kind": "SAW_VENT", "subject": suspect, "room": "Electrical"}
    )

    obs_after, _, _, info = env.step(11)  # INTERACT at Emergency Button -> triggers meeting
    assert len(info["meetings"]) == 1, "Expected 1 resolved meeting"
    m_rec = info["meetings"][0]
    assert m_rec["agent_chat"] == ("ACCUSE", {"target": suspect, "reason": "SAW_VENT"})
    assert m_rec["agent_chat_text"] == f"I accuse {suspect} (SAW_VENT)."
    assert m_rec["agent_vote"] in list(PLAYERS) + ["SKIP"]
    assert m_rec["voted_impostor"] is not None and m_rec["top1_correct"] is not None
    assert abs(sum(m_rec["pre_chat_posterior"].values()) - 1.0) <= 1e-9
    assert abs(sum(m_rec["post_chat_posterior"].values()) - 1.0) <= 1e-9

    # When P=suspect (the Impostor) is ejected, GAME_OVER ends with dead slots zeroed in obs[94:98],
    # while a continuing meeting normalizes alive obs[94:98] to sum == 1.0.
    susp_slice = obs_after[94:98]
    assert math.isfinite(float(susp_slice.sum()))
    if info["phase"] == "GAME_OVER":
        assert info["winner"] == "CREWMATES" and m_rec["ejected"] == suspect
        assert abs(sum(info["suspicion"].values()) - 1.0) <= 1e-9
        for i, p in enumerate(env.other_slots):
            expected = 0.0 if p in env.engine.get_observation(me)["dead_players"] else info["suspicion"][p]
            assert abs(float(susp_slice[i]) - expected) <= 1e-6
    else:
        assert abs(float(susp_slice.sum()) - 1.0) <= 1e-5, f"Suspicion slice should sum to 1: {susp_slice}"

    # Verify continuing-game obs[94:98] update after a non-terminal meeting
    env2 = MiniAmongUsEnv(
        role_mode="crewmate",
        bayes_tier=4,
        meeting_mode="bayes_net",
        bayes_net=net,
        bayes_n_samples=400,
        vote_threshold=0.99,
        chat_accuse_threshold=0.99,
        seed=29,
    )
    env2.reset(seed=29)
    env2.engine.emergency_cooldown = 0.0
    env2.engine.positions[env2.agent_id] = (600.0, 190.0)
    obs2, _, done2, info2 = env2.step(11)
    assert not done2 and info2["phase"] == "MAP"
    assert abs(float(obs2[94:98].sum()) - 1.0) <= 1e-5, f"Expected live obs[94:98] sum==1.0, got {obs2[94:98]}"


def _run_random_legal_episode(env: MiniAmongUsEnv, seed: int) -> tuple[dict, int]:
    rng = np.random.default_rng(seed)
    _, info = env.reset(seed=seed)
    done = False
    steps = 0
    while not done and steps < 500:
        legal = np.where(info["action_mask"])[0]
        if 11 in legal and env.engine.phase == "MAP":
            action = 11
        else:
            action = int(rng.choice(legal))
        _, rew, done, info = env.step(action)
        assert abs(sum(info["reward_terms"].values()) - rew) <= 1e-9
        steps += 1
    assert done, "Episode did not finish cleanly within 500 RL steps"
    assert info["winner"] in ("CREWMATES", "IMPOSTOR")
    return info, steps


def test_full_episodes_all_tiers_and_modes() -> None:
    """Run complete episodes across E1..E4 using saved human_bayes_net.json, heuristic, & impostor."""
    for tier in (1, 2, 3, 4):
        env = MiniAmongUsEnv(
            role_mode="crewmate",
            bayes_tier=tier,
            meeting_mode="bayes_net",
            bayes_model_path="models/human_bayes_net.json",
            bayes_n_samples=500,
            rrt_max_iter=150,
            seed=100 + tier,
        )
        info, _ = _run_random_legal_episode(env, seed=200 + tier)
        assert info["bayes_tier"] == tier

    env_h = MiniAmongUsEnv(
        role_mode="crewmate", meeting_mode="heuristic", rrt_max_iter=150, seed=300
    )
    _run_random_legal_episode(env_h, seed=301)

    env_imp = MiniAmongUsEnv(
        role_mode="impostor", meeting_mode="heuristic", rrt_max_iter=150, seed=400
    )
    info_i, _ = _run_random_legal_episode(env_imp, seed=401)
    assert info_i["role"] == "IMPOSTOR"

    # Regression check: repeating a patrol action once arrived at target never freezes map_time
    env_patrol = MiniAmongUsEnv(
        role_mode="crewmate", meeting_mode="heuristic", rrt_max_iter=150, seed=500
    )
    _, p_info = env_patrol.reset(seed=500)
    prev_t = float(env_patrol.engine.map_time)
    for _ in range(120):
        act = 6 if p_info["action_mask"][6] else 0
        _, _, p_done, p_info = env_patrol.step(act)
        assert env_patrol.engine.map_time > prev_t, (
            f"Time froze at t={prev_t} on repeated patrol action {act}"
        )
        prev_t = float(env_patrol.engine.map_time)
        if p_done:
            break


def test_throughput_benchmark() -> None:
    """Measure headless tactical_rrt + bayes_net throughput over 5 full episodes."""
    env = MiniAmongUsEnv(
        role_mode="crewmate",
        bayes_tier=4,
        meeting_mode="bayes_net",
        bayes_model_path="models/human_bayes_net.json",
        bayes_n_samples=1000,
        rrt_max_iter=200,
        seed=900,
    )
    total_steps = 0
    t0 = time.perf_counter()
    for ep in range(5):
        _, steps = _run_random_legal_episode(env, seed=910 + ep)
        total_steps += steps
    elapsed = time.perf_counter() - t0
    ms_per_ep = (elapsed / 5.0) * 1000.0
    steps_per_sec = total_steps / max(1e-6, elapsed)
    print(
        f"[BENCHMARK] 5 tactical_rrt + bayes_net episodes ({total_steps} RL steps) "
        f"in {elapsed:.3f}s ({ms_per_ep:.1f} ms/ep, {steps_per_sec:.1f} RL steps/sec)"
    )
    assert ms_per_ep < 2000.0, f"Throughput too slow: {ms_per_ep:.1f} ms/episode"


def main() -> None:
    test_obs_spec_shape_and_bounds()
    print("[PASS] OBS_DIM=112, OBS_SPEC contiguity, float32 dtype, & finite values verified.")

    test_zero_partial_observability_leakage()
    print("[PASS] Zero partial-observability leakage across off-vision players & bodies verified.")

    test_action_masks_crewmate_and_impostor()
    print("[PASS] Exact legal action masking for Crewmate & Impostor (plus ValueError guard) verified.")

    test_option_b_two_pass_bayes_meeting_integration()
    print("[PASS] Option B Two-Pass Bayes Discussion (choose_meeting_chat) & Voting verified.")

    test_full_episodes_all_tiers_and_modes()
    print("[PASS] Full episodes across E1..E4, heuristic mode, & impostor role completed cleanly.")

    test_throughput_benchmark()
    print("[PASS] Headless tactical_rrt + bayes_net throughput benchmark passed.")


if __name__ == "__main__":
    main()
