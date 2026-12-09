"""Verification & benchmark suite for `motion_planner.py` (RRT* + PathFollower)."""

from __future__ import annotations

import asyncio
import math
import random
import statistics
import time

import httpx

from engine import (
    CREWMATE_VISION,
    DEFAULT_DT,
    MiniAmongUsEngine,
    PLAYER_RADIUS,
    PLAYERS,
    ROOM_CENTERS,
    ROOMS,
    TASK_STATIONS,
    has_line_of_sight,
    is_walkable,
)
from motion_planner import PathFollower, RRTStarPlanner, _segment_circle_overlap_len
import server


def _assert_path_collision_free(
    path: list[tuple[float, float]], radius: float = PLAYER_RADIUS
) -> None:
    assert len(path) >= 2
    for i in range(len(path) - 1):
        ax, ay = path[i]
        bx, by = path[i + 1]
        dist = math.hypot(bx - ax, by - ay)
        steps = max(1, int(math.ceil(dist / 4.0)))
        for k in range(steps + 1):
            t = k / steps
            px = ax + (bx - ax) * t
            py = ay + (by - ay) * t
            assert is_walkable(px, py, radius), (
                f"Collision along segment {(ax, ay)}->{(bx, by)} at ({px:.1f}, {py:.1f})"
            )


def test_all_room_pairs_and_latency() -> None:
    """Verify 100% collision-free connectivity across all 30 room pairs + random stations."""
    planner = RRTStarPlanner()
    latencies: list[float] = []

    pair_idx = 0
    for r1 in ROOMS:
        for r2 in ROOMS:
            if r1 == r2:
                continue
            start = ROOM_CENTERS[r1]
            goal = ROOM_CENTERS[r2]
            res = planner.plan_with_tree(start, goal, max_iter=400, seed=100 + pair_idx)
            assert res.connected, f"Failed to connect {r1} -> {r2}"
            assert math.hypot(res.path[0][0] - start[0], res.path[0][1] - start[1]) < 1.0
            assert math.hypot(res.path[-1][0] - goal[0], res.path[-1][1] - goal[1]) < 1.0
            _assert_path_collision_free(res.path, PLAYER_RADIUS)
            latencies.append(res.elapsed_ms)
            pair_idx += 1

    # Random task station pairs (with force_tree=True so full tree runs inside every room too)
    rng = random.Random(77)
    for idx in range(10):
        s1, s2 = rng.sample(TASK_STATIONS, 2)
        res = planner.plan_with_tree(
            (s1["x"], s1["y"]),
            (s2["x"], s2["y"]),
            max_iter=400,
            seed=900 + idx,
            force_tree=True,
        )
        assert res.connected, f"Failed station pair {s1['station_id']} -> {s2['station_id']}"
        _assert_path_collision_free(res.path, PLAYER_RADIUS)

    avg_ms = statistics.mean(latencies)
    max_ms = max(latencies)
    print(
        f"[BENCHMARK] 30/30 room pairs connected collision-free | "
        f"avg plan time: {avg_ms:.2f} ms (max {max_ms:.2f} ms)"
    )


def test_rrt_star_optimality_over_rrt() -> None:
    """Verify RRT* (rewiring ON) beats plain RRT (rewiring OFF) in mean cross-map path cost."""
    rrt_star = RRTStarPlanner(rewire=True)
    rrt_plain = RRTStarPlanner(rewire=False)
    start = ROOM_CENTERS["Medbay"]
    goal = ROOM_CENTERS["Electrical"]

    star_costs: list[float] = []
    plain_costs: list[float] = []
    for i in range(8):
        seed = 2000 + i
        res_star = rrt_star.plan_with_tree(start, goal, max_iter=450, seed=seed)
        res_plain = rrt_plain.plan_with_tree(start, goal, max_iter=450, seed=seed)
        assert res_star.connected and res_plain.connected
        star_costs.append(res_star.cost)
        plain_costs.append(res_plain.cost)

    mean_star = statistics.mean(star_costs)
    mean_plain = statistics.mean(plain_costs)
    assert mean_star < mean_plain, (
        f"Expected RRT* ({mean_star:.1f}) < RRT ({mean_plain:.1f})"
    )
    print(
        f"[PASS] Optimality verified (Medbay->Electrical, 8 seeds): "
        f"RRT* mean cost {mean_star:.1f} vs RRT {mean_plain:.1f}"
    )


def test_threat_avoidance_detour() -> None:
    """Verify threat-weighted RRT* detours cleanly around a hazard blocking center Cafeteria."""
    planner = RRTStarPlanner(rewire=True)
    start = (470.0, 190.0)
    goal = (730.0, 190.0)
    threat = (600.0, 190.0, 75.0, 16.0)

    res_direct = planner.plan_with_tree(start, goal, threats=None, max_iter=400, seed=42)
    res_detour = planner.plan_with_tree(
        start, goal, threats=[threat], max_iter=450, seed=42, force_tree=True
    )
    assert res_direct.connected and res_detour.connected
    _assert_path_collision_free(res_detour.path, PLAYER_RADIUS)

    def _overlap(path: list[tuple[float, float]]) -> float:
        return sum(
            _segment_circle_overlap_len(
                path[k][0], path[k][1], path[k + 1][0], path[k + 1][1],
                threat[0], threat[1], threat[2],
            )
            for k in range(len(path) - 1)
        )

    ov_direct = _overlap(res_direct.path)
    ov_detour = _overlap(res_detour.path)
    assert ov_detour < ov_direct * 0.35, (
        f"Expected detour overlap ({ov_detour:.1f}) << direct overlap ({ov_direct:.1f})"
    )


def test_engine_path_follower_three_scenarios() -> None:
    """Exercise Single-Bot, Multi-Bot Simultaneous, and Mid-Path Intersect Replan in engine.py."""
    planner = RRTStarPlanner()

    # Scenario 1: Single bot navigates Cafeteria -> Reactor_Core via engine.step()
    eng = MiniAmongUsEngine(seed=11)
    target_st = next(st for st in TASK_STATIONS if st["station_id"] == "Reactor_Core")
    goal = (target_st["x"], target_st["y"])
    follower = PathFollower(planner=planner, max_iter=400)
    follower.set_goal(eng.positions["P0"], goal, seed=101)

    for _ in range(250):
        pos = eng.positions["P0"]
        if follower.is_arrived(pos, tol=20.0):
            break
        keys = follower.step_keys(pos)
        eng.step({"P0": keys}, dt=DEFAULT_DT)
        assert is_walkable(eng.positions["P0"][0], eng.positions["P0"][1], PLAYER_RADIUS)

    assert follower.is_arrived(eng.positions["P0"], tol=20.0), (
        f"Single bot failed to reach Reactor_Core; ended at {eng.positions['P0']}"
    )

    # Scenario 2: 5 bots simultaneously plan & navigate to 5 distinct task stations
    eng2 = MiniAmongUsEngine(seed=22)
    goals2 = {
        "P0": (135.0, 120.0),   # Medbay_Scan
        "P1": (1065.0, 120.0),  # Admin_Upload
        "P2": (515.0, 695.0),   # Storage_Fuel
        "P3": (135.0, 680.0),   # Reactor_Core
        "P4": (1065.0, 680.0),  # Electrical_Calibrate
    }
    followers2 = {p: PathFollower(planner=planner, max_iter=400) for p in PLAYERS}
    for i, p in enumerate(PLAYERS):
        followers2[p].set_goal(eng2.positions[p], goals2[p], seed=200 + i)

    for _ in range(260):
        if all(followers2[p].is_arrived(eng2.positions[p], tol=24.0) for p in PLAYERS):
            break
        step_inputs = {p: followers2[p].step_keys(eng2.positions[p]) for p in PLAYERS}
        eng2.step(step_inputs, dt=DEFAULT_DT)
        for p in PLAYERS:
            assert is_walkable(eng2.positions[p][0], eng2.positions[p][1], PLAYER_RADIUS)

    for p in PLAYERS:
        assert followers2[p].is_arrived(eng2.positions[p], tol=24.0), (
            f"Multi-bot {p} did not reach {goals2[p]}; ended at {eng2.positions[p]}"
        )

    # Scenario 3: Crossing bots detect proximity midway and dynamically replan around each other
    eng3 = MiniAmongUsEngine(seed=33)
    eng3.positions["P0"] = (210.0, 190.0)   # Medbay -> Admin
    eng3.positions["P1"] = (990.0, 190.0)   # Admin -> Medbay
    g0, g1 = (990.0, 190.0), (210.0, 190.0)
    f0 = PathFollower(planner=planner, max_iter=400)
    f1 = PathFollower(planner=planner, max_iter=400)
    f0.set_goal(eng3.positions["P0"], g0, seed=301)
    f1.set_goal(eng3.positions["P1"], g1, seed=302)

    replanned = False
    for tick in range(280):
        p0, p1 = eng3.positions["P0"], eng3.positions["P1"]
        if f0.is_arrived(p0, tol=24.0) and f1.is_arrived(p1, tol=24.0):
            break
        if (not replanned) and math.hypot(p0[0] - p1[0], p0[1] - p1[1]) <= 135.0:
            # Bots intersect near Cafeteria: replan both midway using dynamic threat avoidance
            f0.set_goal(p0, g0, threats=[(p1[0], p1[1], 80.0, 14.0)], seed=401)
            f1.set_goal(p1, g1, threats=[(p0[0], p0[1], 80.0, 14.0)], seed=402)
            replanned = True
        eng3.step({"P0": f0.step_keys(p0), "P1": f1.step_keys(p1)}, dt=DEFAULT_DT)

    assert replanned, "Expected crossing bots to intersect and trigger mid-path replan"
    assert f0.is_arrived(eng3.positions["P0"], tol=24.0)
    assert f1.is_arrived(eng3.positions["P1"], tol=24.0)


def test_buddy_pair_vs_suspected_impostor() -> None:
    """Verify Test 4: separate private tasks + blind buddy following + turn swap + Suspect evade."""
    planner = RRTStarPlanner(rewire=True)
    eng = MiniAmongUsEngine(seed=44)
    eng.positions["P1"] = (180.0, 190.0)   # Initial Leader (Medbay)
    eng.positions["P2"] = (220.0, 200.0)   # Initial Blind Follower (Medbay)
    eng.positions["P0"] = (600.0, 190.0)   # Suspected Impostor blocking Cafeteria center

    p1_own_task = (915.0, 120.0)   # Admin_Swipe (P1's private task)
    p2_own_task = (1065.0, 540.0)  # Electrical_Wires (P2's separate private task)
    suspect_threat = [(600.0, 190.0, 80.0, 16.0)]

    f1 = PathFollower(planner=planner, max_iter=450)
    f2 = PathFollower(planner=planner, max_iter=450)

    # Phase A: P1 heads to Admin_Swipe; P2 does NOT know p1_own_task and blindly tracks P1's live pos
    f1.set_goal(eng.positions["P1"], p1_own_task, threats=suspect_threat, seed=707)
    f2.set_goal(eng.positions["P2"], eng.positions["P1"], threats=suspect_threat, seed=708)

    pair_dists_a: list[float] = []
    min_d_p1_suspect = float("inf")
    min_d_p2_suspect = float("inf")

    for tick in range(300):
        pos1, pos2, pos0 = eng.positions["P1"], eng.positions["P2"], eng.positions["P0"]
        d12 = math.hypot(pos1[0] - pos2[0], pos1[1] - pos2[1])
        pair_dists_a.append(d12)
        min_d_p1_suspect = min(min_d_p1_suspect, math.hypot(pos1[0] - pos0[0], pos1[1] - pos0[1]))
        min_d_p2_suspect = min(min_d_p2_suspect, math.hypot(pos2[0] - pos0[0], pos2[1] - pos0[1]))

        if f1.is_arrived(pos1, tol=24.0):
            break
        # Replan blind follower P2 toward P1's live position whenever P1 moves ahead
        if tick > 0 and tick % 5 == 0 and (
            f2.goal is None or math.hypot(pos1[0] - f2.goal[0], pos1[1] - f2.goal[1]) > 45.0
        ):
            f2.set_goal(pos2, pos1, threats=suspect_threat, seed=710 + tick)

        k2 = f2.step_keys(pos2) if d12 > 34.0 else {"w": False, "a": False, "s": False, "d": False}
        eng.step({"P1": f1.step_keys(pos1), "P2": k2}, dt=DEFAULT_DT)
        assert is_walkable(eng.positions["P1"][0], eng.positions["P1"][1], PLAYER_RADIUS)
        assert is_walkable(eng.positions["P2"][0], eng.positions["P2"][1], PLAYER_RADIUS)

    assert f1.is_arrived(eng.positions["P1"], tol=24.0), f"P1 failed to reach Admin_Swipe: {eng.positions['P1']}"
    mean_a = statistics.mean(pair_dists_a)
    assert mean_a < 120.0, f"Phase A blind follower separated too far (mean {mean_a:.1f}px)"
    assert min_d_p1_suspect > 45.0 and min_d_p2_suspect > 45.0, (
        f"Phase A clipped Suspect core (min_d1={min_d_p1_suspect:.1f}, min_d2={min_d_p2_suspect:.1f})"
    )

    # Phase B: Leadership swaps — P2 now leads toward its own Electrical_Wires task; P1 blindly follows P2
    f2.set_goal(eng.positions["P2"], p2_own_task, threats=suspect_threat, seed=750)
    f1.set_goal(eng.positions["P1"], eng.positions["P2"], threats=suspect_threat, seed=751)
    pair_dists_b: list[float] = []

    for tick in range(260):
        pos1, pos2 = eng.positions["P1"], eng.positions["P2"]
        d12 = math.hypot(pos1[0] - pos2[0], pos1[1] - pos2[1])
        pair_dists_b.append(d12)
        if f2.is_arrived(pos2, tol=24.0):
            break
        if tick > 0 and tick % 5 == 0 and (
            f1.goal is None or math.hypot(pos2[0] - f1.goal[0], pos2[1] - f1.goal[1]) > 45.0
        ):
            f1.set_goal(pos1, pos2, threats=suspect_threat, seed=760 + tick)

        k1 = f1.step_keys(pos1) if d12 > 34.0 else {"w": False, "a": False, "s": False, "d": False}
        eng.step({"P1": k1, "P2": f2.step_keys(pos2)}, dt=DEFAULT_DT)

    assert f2.is_arrived(eng.positions["P2"], tol=24.0), f"P2 failed to reach Electrical_Wires: {eng.positions['P2']}"
    mean_b = statistics.mean(pair_dists_b)
    assert mean_b < 120.0, f"Phase B blind follower separated too far (mean {mean_b:.1f}px)"
    print(
        f"[PASS] Test 4 Partial-Obs Buddy Pair vs Suspect: Phase A mean {mean_a:.1f}px | "
        f"Phase B mean {mean_b:.1f}px | min Suspect clearance {min(min_d_p1_suspect, min_d_p2_suspect):.1f}px"
    )

    # Intercept-and-evade regression: Suspect P0 closes right next to pair in Cafeteria ->
    # pair pivots away to safe escape room together instead of converging on top of P0
    eng_ev = MiniAmongUsEngine(seed=45)
    eng_ev.positions["P1"] = (560.0, 190.0)
    eng_ev.positions["P2"] = (560.0, 220.0)
    eng_ev.positions["P0"] = (640.0, 190.0)  # Blocking east exit, 80px away
    esc_threats = [(640.0, 190.0, 115.0, 22.0)]
    ef1 = PathFollower(planner=planner, max_iter=450)
    ef2 = PathFollower(planner=planner, max_iter=450)
    ef1.set_goal(eng_ev.positions["P1"], (210.0, 190.0), threats=esc_threats, seed=808)
    ef2.set_goal(eng_ev.positions["P2"], (210.0, 215.0), threats=esc_threats, seed=808)
    for _ in range(45):
        eng_ev.step(
            {"P1": ef1.step_keys(eng_ev.positions["P1"]), "P2": ef2.step_keys(eng_ev.positions["P2"])},
            dt=DEFAULT_DT,
        )
    ep1, ep2 = eng_ev.positions["P1"], eng_ev.positions["P2"]
    assert math.hypot(ep1[0] - 640.0, ep1[1] - 190.0) > 300.0
    assert math.hypot(ep2[0] - 640.0, ep2[1] - 190.0) > 300.0
    assert math.hypot(ep1[0] - ep2[0], ep1[1] - ep2[1]) < 90.0

    # Strict 220px wall-occluded LOS gating: separated bots cannot see each other,
    # so P2 goes solo to its own Electrical_Wires task instead of tracking Medbay.
    eng_sep = MiniAmongUsEngine(seed=46)
    p1_sep = (180.0, 190.0)  # Medbay
    p2_sep = (600.0, 610.0)  # Storage
    eng_sep.positions["P1"] = p1_sep
    eng_sep.positions["P2"] = p2_sep
    dist_sep = math.hypot(p2_sep[0] - p1_sep[0], p2_sep[1] - p1_sep[1])
    can_see = (dist_sep <= CREWMATE_VISION) and has_line_of_sight(p1_sep[0], p1_sep[1], p2_sep[0], p2_sep[1])
    assert not can_see, f"Expected Medbay & Storage to lack 220px LOS (dist={dist_sep:.1f})"

    sf2 = PathFollower(planner=planner, max_iter=500)
    solo_goal = p2_own_task if not can_see else p1_sep
    sf2.set_goal(eng_sep.positions["P2"], solo_goal, seed=909)
    assert sf2.goal == p2_own_task
    assert sf2.path and math.hypot(sf2.path[-1][0] - p2_own_task[0], sf2.path[-1][1] - p2_own_task[1]) <= 24.0
    for _ in range(140):
        pos2 = eng_sep.positions["P2"]
        if sf2.is_arrived(pos2, tol=24.0):
            break
        eng_sep.step({"P2": sf2.step_keys(pos2)}, dt=DEFAULT_DT)
    assert sf2.is_arrived(eng_sep.positions["P2"], tol=24.0), (
        f"Separated P2 failed to reach solo task Electrical_Wires: {eng_sep.positions['P2']}"
    )


async def _check_planner_endpoints_async() -> None:
    """Verify `/planner-test`, `/api/planner/map`, and `/api/planner/plan` FastAPI routes."""
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=server.app),
        base_url="http://test",
    ) as client:
        r_html = await client.get("/planner-test")
        assert r_html.status_code == 200
        assert "RRT* Motion Planner" in r_html.text
        assert "Test 4: Buddy Pair vs. Suspect" in r_html.text

        r_lobby = await client.get("/")
        assert r_lobby.status_code == 200
        assert "/planner-test" in r_lobby.text

        r_map = await client.get("/api/planner/map")
        assert r_map.status_code == 200
        map_data = r_map.json()
        assert len(map_data["task_stations"]) == 10

        r_plan = await client.post(
            "/api/planner/plan",
            json={
                "start": [600.0, 190.0],
                "goal": [1065.0, 680.0],
                "max_iter": 350,
                "rewire": True,
                "force_tree": True,
                "seed": 12,
            },
        )
        assert r_plan.status_code == 200
        pdata = r_plan.json()
        assert pdata["connected"] is True
        assert len(pdata["tree_edges"]) > 2
        assert len(pdata["path"]) >= 2

        r_batch = await client.post(
            "/api/planner/plan",
            json={
                "batch": [
                    {"id": "P0", "start": [600, 132], "goal": [135, 120], "max_iter": 300, "seed": 1},
                    {"id": "P1", "start": [655, 172], "goal": [1065, 680], "max_iter": 300, "seed": 2},
                ]
            },
        )
        assert r_batch.status_code == 200
        assert len(r_batch.json()["results"]) == 2


def main() -> None:
    t0 = time.perf_counter()
    test_all_room_pairs_and_latency()
    print("[PASS] 100% collision-free paths across all 30 room pairs & random stations.")

    test_rrt_star_optimality_over_rrt()

    test_threat_avoidance_detour()
    print("[PASS] Threat-weighted RRT* detour avoids hazard circles cleanly.")

    test_engine_path_follower_three_scenarios()
    print("[PASS] PathFollower verified in engine.py (Single-Bot, 5-Bot Simultaneous, Mid-Path Replan).")

    test_buddy_pair_vs_suspected_impostor()

    asyncio.run(_check_planner_endpoints_async())
    print("[PASS] FastAPI /planner-test, /api/planner/map, and /api/planner/plan verified.")
    print(f"[DONE] All motion planner checks passed in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
