"""Partial-observability Gym-style RL wrapper (`MiniAmongUsEnv`) for Mini-Among Us 2D.

Implements Module 2 of ARCHITECTURE_PLAN.md (M2 + M2b):
- Strict partial-observability 112-dim float32 observation vector (`OBS_SPEC`),
  built exclusively from `engine.get_observation(agent_id)` and the agent's
  short-term memory (zero hidden-role or off-vision coordinate leakage).
- 15-action `tactical_rrt` space with exact boolean invalid action masking
  (`get_action_mask`), driving `RRTStarPlanner` + `PathFollower` (`motion_planner.py`).
  Tactical objective actions (`GO_NEAREST_TASK`, `GO_LIGHTS_PANEL`, `GO_VISIBLE_BODY`)
  automatically interact and hold stationary to finish tasks/lights/reports once
  within range, while patrol/flee actions cancel channeling naturally.
- Approved Option B Two-Pass Bayes-Guided Meeting Flow (`meeting_mode="bayes_net"`):
  1. Discussion pass: delegates to `AmongUsBayesNet.choose_meeting_chat(...)` on active
     tier `bayes_tier` (1..4) using map-phase clues collected so far to choose
     structured Quick Chat (`ACCUSE` witnessed crimes/suspects, `VOUCH` trusted buddies,
     honest `CLAIM_LOC`, or `PASS`).
  2. Voting pass: incorporates all speakers' chat, witness contradictions, vouches,
     and accusations via `AmongUsBayesNet.predict_meeting_posterior(...)`, updates the
     4-dim suspicion slice for the next round, and votes `argmax` above threshold or `SKIP`.
- Documented `teammates_use_bayes: bool = True` option (consistent across `E1`..`E4`):
  when enabled in `"bayes_net"` mode, alive Crewmate teammates each track their own
  isolated partial-observability round buffer and run the same active-tier Bayesian
  discussion + voting pipeline (isolated from `obs(112)`) so Crewmates cooperate at
  meetings rather than letting legacy 65%-skip heuristic bots block ejections.
- Supports `"crewmate"` (MVP), `"impostor"`, and `"both"` role modes plus `"heuristic"`
  map-only meeting control, with decomposed `reward_terms` logging.

References:
- Game physics & rules inspired by Innersloth LLC (2018), *Among Us*.
- Towers, M., et al. (2024), *Gymnasium* / Brockman, G., et al. (2016), *OpenAI Gym*.
- Karaman & Frazzoli (2011) & Coulter (1992) via `motion_planner.py`.
- Pearl (1988) & Koller & Friedman (2009) via `social_bayes.py`.
- Huang & Ontanon (2022), "A Closer Look at Invalid Action Masking in Policy Gradient
  Algorithms", FLAIRS-35.
- Harris et al. (2020), "Array programming with NumPy", Nature 585; see REFERENCES.md.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import random
from typing import Any

import numpy as np

from engine import (
    CORRIDOR_AABBS,
    CORRIDOR_LINKS,
    DEFAULT_DT,
    DOORWAY_PORTALS,
    EMERGENCY_BUTTON_POS,
    EMERGENCY_COOLDOWN_START,
    IMPOSTOR_VISION,
    LIGHTS_PANEL_POS,
    MAX_MAP_TIME,
    PLAYER_SPEED,
    PLAYERS,
    POST_KILL_COOLDOWN,
    ROOM_AABBS,
    ROOM_CENTERS,
    ROOMS,
    SABOTAGE_COOLDOWN,
    SPAWN_POINTS,
    TASK_ROOMS,
    TASKS_PER_CREWMATE,
    TASKS_WIN_THRESHOLD,
    VENT_COOLDOWN,
    VENTS,
    WORLD_HEIGHT,
    WORLD_WIDTH,
    _ROOM_NEXT_HOP,
    _resolve_dest_room,
    choose_bot_chat,
    choose_bot_step_input,
    choose_bot_vote,
    get_zone,
    has_line_of_sight,
    min_walk_dist_to_room,
    MiniAmongUsEngine,
    parse_time_window,
)
from motion_planner import PathFollower, RRTStarPlanner, ThreatCircle
from social_bayes import (
    AmongUsBayesNet,
    _parse_binary,
    format_quick_chat,
    load_meeting_csv,
)

OBS_DIM: int = 112
OBS_SPEC: tuple[tuple[str, int, int], ...] = (
    ("self_and_global", 0, 15),
    ("zone_one_hot", 15, 28),
    ("cooldowns_and_affordances", 28, 40),
    ("objective_vectors", 40, 58),
    ("other_players_memory", 58, 94),
    ("bayes_suspicion", 94, 98),
    ("nearest_visible_body", 98, 102),
    ("meeting_context", 102, 112),
)

ALL_ZONES: tuple[str, ...] = ROOMS + tuple(CORRIDOR_AABBS.keys())
ZONE_TO_IDX: dict[str, int] = {z: i for i, z in enumerate(ALL_ZONES)}
PATROL_ROOMS: tuple[str, ...] = TASK_ROOMS  # Medbay, Admin, Storage, Reactor, Electrical

ACTION_NAMES: tuple[str, ...] = (
    "HOLD_IDLE",
    "GO_NEAREST_TASK",
    "GO_LIGHTS_PANEL",
    "GO_VISIBLE_BODY",
    "GO_EMERGENCY_BUTTON",
    "PATROL_MEDBAY",
    "PATROL_ADMIN",
    "PATROL_STORAGE",
    "PATROL_REACTOR",
    "PATROL_ELECTRICAL",
    "STALK_OR_FLEE_PLAYER",
    "INTERACT",
    "KILL",
    "VENT",
    "SABOTAGE_LIGHTS",
)
NUM_ACTIONS: int = len(ACTION_NAMES)

WORLD_DIAG: float = math.hypot(WORLD_WIDTH, WORLD_HEIGHT)
CORRIDOR_CENTERS: dict[str, tuple[float, float]] = {
    c: ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
    for c, (x1, y1, x2, y2) in CORRIDOR_AABBS.items()
}


@dataclass(frozen=True)
class RewardConfig:
    """Dense reward weights aligned with ARCHITECTURE_PLAN.md Module 2."""

    win: float = 10.0
    loss: float = -10.0
    task_complete: float = 2.0
    task_progress_tick: float = 0.02
    fix_lights: float = 1.0
    report_body: float = 0.5
    correct_vote: float = 2.0
    misvote: float = -1.0
    died: float = -2.0
    crew_step: float = -0.005
    imp_kill: float = 3.0
    imp_witnessed_kill: float = -1.0
    imp_sabotage: float = 0.2
    imp_survive_meeting: float = 0.5
    imp_ejected: float = -3.0
    imp_step: float = -0.003


def _zone_center(zone: str) -> tuple[float, float] | None:
    if zone in ROOM_CENTERS:
        return ROOM_CENTERS[zone]
    return CORRIDOR_CENTERS.get(zone)


def _wall_aware_unit_dir(
    px: float,
    py: float,
    dest_zone: str,
    tx: float,
    ty: float,
) -> tuple[float, float]:
    """Fast O(1) wall-aware heading unit vector via BFS room portals (no RRT* inside obs)."""
    dx = tx - px
    dy = ty - py
    dist = math.hypot(dx, dy)
    if dist <= 1e-6:
        return (0.0, 0.0)
    if has_line_of_sight(px, py, tx, ty):
        return (dx / dist, dy / dist)

    cur_zone = get_zone(px, py)
    wx, wy = tx, ty
    dest_room = _resolve_dest_room(cur_zone, dest_zone, tx, ty)
    if cur_zone in ROOM_AABBS and cur_zone != dest_room:
        next_room = _ROOM_NEXT_HOP[dest_room].get(cur_zone)
        if next_room is not None:
            p_out = DOORWAY_PORTALS[(cur_zone, next_room)]
            p_in = DOORWAY_PORTALS[(next_room, cur_zone)]
            if abs(p_out[0] - p_in[0]) > abs(p_out[1] - p_in[1]):
                if abs(py - p_out[1]) > 18.0:
                    wx, wy = p_out
                else:
                    wx, wy = 0.35 * p_out[0] + 0.65 * p_in[0], 0.35 * p_out[1] + 0.65 * p_in[1]
            else:
                if abs(px - p_out[0]) > 18.0:
                    wx, wy = p_out
                else:
                    wx, wy = 0.35 * p_out[0] + 0.65 * p_in[0], 0.35 * p_out[1] + 0.65 * p_in[1]
    elif cur_zone in CORRIDOR_LINKS:
        r1, r2 = CORRIDOR_LINKS[cur_zone]

        def _hops(start_r: str) -> int:
            cur = start_r
            steps = 0
            while cur != dest_room and steps < 10:
                nxt = _ROOM_NEXT_HOP[dest_room].get(cur)
                if nxt is None:
                    return 99
                cur = nxt
                steps += 1
            return steps

        exit_room = r1 if _hops(r1) <= _hops(r2) else r2
        wx, wy = ROOM_CENTERS[exit_room]

    wdx = wx - px
    wdy = wy - py
    wdist = math.hypot(wdx, wdy)
    if wdist <= 1e-6:
        return (dx / dist, dy / dist)
    return (wdx / wdist, wdy / wdist)


def _default_bayes_net() -> AmongUsBayesNet:
    """Load saved `models/human_bayes_net.json` or fit once on meeting CSV / prior fallback."""
    model_json = Path("models/human_bayes_net.json")
    if model_json.exists():
        return AmongUsBayesNet.load(model_json)
    live_csv = Path("data/meeting_features.csv")
    if live_csv.exists():
        rows = load_meeting_csv(live_csv, human_only=False)
        if rows:
            weights = [
                5.0 if _parse_binary(r.get("is_human")) == "1" else 1.0 for r in rows
            ]
            return AmongUsBayesNet(strict_partial_obs=True).fit(
                rows, default_alpha=1.0, sample_weights=weights
            )
    fallback_rows = [
        {
            "is_impostor": 0,
            "body_proximity": 450.0,
            "reported_body": 0,
            "task_bar_discrepancy": 0,
            "saw_vent": 0,
            "chat_type": "VOUCH",
            "logic_impossible_travel": 0,
            "time_alone_ratio": 0.2,
            "unique_witnesses_count": 3,
            "logic_witness_contradiction": 0,
            "vouches_received": 1,
            "accusations_received": 0,
        },
        {
            "is_impostor": 1,
            "body_proximity": 90.0,
            "reported_body": 0,
            "task_bar_discrepancy": 1,
            "saw_vent": 1,
            "chat_type": "CLAIM_LOC",
            "logic_impossible_travel": 1,
            "time_alone_ratio": 0.75,
            "unique_witnesses_count": 1,
            "logic_witness_contradiction": 1,
            "vouches_received": 0,
            "accusations_received": 2,
        },
    ]
    return AmongUsBayesNet(strict_partial_obs=True).fit(fallback_rows, default_alpha=1.0)


class _PlayerObsTracker:
    """Isolated per-player strict partial-observability round memory & Bayes feature builder."""

    def __init__(self, player_id: str) -> None:
        self.player_id: str = player_id
        self.other_slots: tuple[str, ...] = tuple(p for p in PLAYERS if p != player_id)
        self.round_start_t: float = 0.0
        self.prev_task_bar: int = 0
        self.known_body_pos: tuple[float, float] | None = None
        self.last_any_seen_t: float = -1.0
        self.self_room_visits: list[tuple[float, str]] = []
        self.mem: dict[str, dict[str, Any]] = {}

    def reset_round(self, obs: dict[str, Any]) -> None:
        self.round_start_t = float(obs["map_time"])
        self.prev_task_bar = int(obs["tasks_completed_total"])
        self.known_body_pos = None
        self.last_any_seen_t = -1.0
        self.self_room_visits = []
        if obs["zone"] in ROOMS:
            self.self_room_visits.append((float(obs["map_time"]), str(obs["zone"])))
        self.mem = {
            p: {
                "seen_ever": False,
                "last_x": 0.0,
                "last_y": 0.0,
                "last_vx": 0.0,
                "last_vy": 0.0,
                "last_room": None,
                "last_seen_t": -1.0,
                "is_doing_task": False,
                "saw_crime": False,
                "saw_vent": False,
                "saw_kill": False,
                "anchors": [],
                "seen_ticks": 0,
                "alone_ticks": 0,
                "witness_ids": set(),
                "ch_active": False,
                "ch_start_t": 0.0,
                "ch_bar_start": self.prev_task_bar,
                "task_bar_discrepancy": 0,
            }
            for p in self.other_slots
        }

    def update(self, obs: dict[str, Any]) -> None:
        """Update strict partial-obs memory exclusively from `engine.get_observation(player_id)`."""
        t_now = float(obs["map_time"])
        bar_now = int(obs["tasks_completed_total"])
        alive_set = set(obs["alive_players"])

        if obs["zone"] in ROOMS:
            self.self_room_visits.append((t_now, str(obs["zone"])))

        if obs["visible_bodies"]:
            px, py = float(obs["x"]), float(obs["y"])
            nearest_b = min(
                obs["visible_bodies"],
                key=lambda b: (b["x"] - px) ** 2 + (b["y"] - py) ** 2,
            )
            self.known_body_pos = (float(nearest_b["x"]), float(nearest_b["y"]))

        vis_map: dict[str, dict[str, Any]] = {
            vp["player_id"]: vp for vp in obs["visible_players"]
        }
        if vis_map:
            self.last_any_seen_t = t_now

        saw_kill_pids = {
            sg["subject"]
            for sg in obs["my_recent_sightings"]
            if sg.get("kind") == "SAW_KILL" and sg.get("subject") in self.mem
        }
        saw_vent_pids = {
            sg["subject"]
            for sg in obs["my_recent_sightings"]
            if sg.get("kind") == "SAW_VENT" and sg.get("subject") in self.mem
        }

        for p in self.other_slots:
            pm = self.mem[p]
            pm["saw_kill"] = p in saw_kill_pids
            pm["saw_vent"] = p in saw_vent_pids
            pm["saw_crime"] = pm["saw_kill"] or pm["saw_vent"]

            if p not in alive_set:
                pm["last_vx"] = 0.0
                pm["last_vy"] = 0.0
                pm["is_doing_task"] = False
                pm["ch_active"] = False
                continue

            if p in vis_map:
                vp = vis_map[p]
                vx_p, vy_p = float(vp["x"]), float(vp["y"])
                vzone = get_zone(vx_p, vy_p)
                pm["seen_ever"] = True
                pm["last_x"] = vx_p
                pm["last_y"] = vy_p
                pm["last_vx"] = float(vp["vx"])
                pm["last_vy"] = float(vp["vy"])
                pm["last_room"] = vzone if vzone in ROOMS else pm["last_room"]
                pm["last_seen_t"] = t_now
                pm["seen_ticks"] += 1
                pm["anchors"].append((t_now, vx_p, vy_p))

                co_witnesses = {self.player_id}
                for q_id, q_vp in vis_map.items():
                    if q_id != p and math.hypot(q_vp["x"] - vx_p, q_vp["y"] - vy_p) <= 220.0:
                        co_witnesses.add(q_id)
                pm["witness_ids"].update(co_witnesses)
                if len(co_witnesses) <= 1:
                    pm["alone_ticks"] += 1

                doing = bool(vp["is_doing_task"])
                pm["is_doing_task"] = doing
                if doing:
                    if not pm["ch_active"]:
                        pm["ch_active"] = True
                        pm["ch_start_t"] = t_now
                        pm["ch_bar_start"] = self.prev_task_bar
                elif pm["ch_active"]:
                    if (
                        (t_now - pm["ch_start_t"]) >= 1.5
                        and (bar_now - pm["ch_bar_start"]) <= 0
                        and not obs["visible_bodies"]
                    ):
                        pm["task_bar_discrepancy"] = 1
                    pm["ch_active"] = False
            else:
                pm["last_vx"] = 0.0
                pm["last_vy"] = 0.0
                pm["is_doing_task"] = False
                # Leaving line of sight cancels observation without penalizing unfinished tasks
                pm["ch_active"] = False

        self.prev_task_bar = bar_now

    def check_logic_flags(
        self,
        pid: str,
        chat_entry: dict[str, Any],
        meeting: dict[str, Any],
    ) -> tuple[int, int]:
        """Strict partial-obs travel feasibility & self-witness contradiction check."""
        ctype = chat_entry["type"]
        if ctype not in ("CLAIM_LOC", "VOUCH"):
            return (0, 0)

        args = chat_entry.get("args", {})
        claimed_room = str(args.get("room", ""))
        if claimed_room not in ROOM_AABBS:
            return (1, 0)

        r_start = self.round_start_t
        t_called = float(meeting["t_called"])
        if ctype == "CLAIM_LOC":
            win = parse_time_window(str(args.get("time_window", "")))
            if win is None:
                return (1, 0)
            w_start, w_end = win
        else:
            w_start, w_end = r_start, t_called

        pm = self.mem.get(pid)
        anchors: list[tuple[float, float, float]] = [(r_start, *SPAWN_POINTS[pid])]
        if pm is not None:
            anchors.extend(pm["anchors"])
        if meeting["caller"] == pid:
            if meeting["trigger"] == "BODY_REPORT" and self.known_body_pos is not None:
                anchors.append((t_called, self.known_body_pos[0], self.known_body_pos[1]))
            elif meeting["trigger"] == "EMERGENCY":
                anchors.append((t_called, EMERGENCY_BUTTON_POS[0], EMERGENCY_BUTTON_POS[1]))

        candidates: list[float] = [w_start, w_end]
        cur = w_start + 0.5
        while cur < w_end:
            candidates.append(cur)
            cur += 0.5
        anchor_dists = [
            (t_anc, min_walk_dist_to_room(ax, ay, claimed_room)) for t_anc, ax, ay in anchors
        ]
        can_reach = any(
            all(dist <= PLAYER_SPEED * (abs(tau - t_anc) + 0.25) for t_anc, dist in anchor_dists)
            for tau in candidates
        )
        impossible_travel = 0 if can_reach else 1

        self_in_room = any(
            rm == claimed_room and (w_start - 0.1 <= t <= w_end + 0.1)
            for t, rm in self.self_room_visits
        )
        target_id = str(args.get("target", "")) if ctype == "VOUCH" else pid
        tgt_pm = self.mem.get(target_id)
        tgt_seen_in_window = False
        if tgt_pm is not None:
            tgt_seen_in_window = any(
                (w_start - 0.1 <= t_anc <= w_end + 0.1) and get_zone(ax, ay) == claimed_room
                for t_anc, ax, ay in tgt_pm["anchors"]
            )
        witness_contradiction = 1 if (self_in_room and not tgt_seen_in_window) else 0
        return (impossible_travel, witness_contradiction)

    def build_evidence_rows(
        self,
        obs: dict[str, Any],
        quick_chat_items: list[dict[str, Any]],
        include_social_counts: bool,
    ) -> list[dict[str, Any]]:
        """Build 1 evidence row per alive candidate using ONLY this tracker's `obs` memory."""
        meeting = obs["meeting"]
        assert meeting is not None
        alive_at_meeting = list(meeting["alive_at_meeting"])
        is_body_report = meeting["trigger"] == "BODY_REPORT"
        body_ref = self.known_body_pos
        if is_body_report and body_ref is None and meeting.get("body_zone"):
            body_ref = _zone_center(str(meeting["body_zone"]))

        chat_by_player = {c["player"]: c for c in quick_chat_items}
        rows: list[dict[str, Any]] = []

        for pid in alive_at_meeting:
            if pid == self.player_id:
                rows.append({"player_id": pid})
                continue

            pm = self.mem[pid]
            reported = 1 if meeting["caller"] == pid else 0
            if not is_body_report or body_ref is None:
                body_prox: float | None = -1.0
            elif reported == 1:
                body_prox = 0.0
            elif pm["seen_ever"]:
                body_prox = round(
                    math.hypot(pm["last_x"] - body_ref[0], pm["last_y"] - body_ref[1]), 1
                )
            else:
                body_prox = -1.0

            saw_vent_chat = any(
                c["type"] == "ACCUSE"
                and c.get("args", {}).get("target") == pid
                and c.get("args", {}).get("reason") == "SAW_VENT"
                for c in quick_chat_items
            )
            saw_vent = 1 if (pm["saw_vent"] or saw_vent_chat) else 0

            chat_entry = chat_by_player.get(pid)
            imp_travel: int | None
            wit_contra: int | None
            if chat_entry is not None:
                chat_type: str | None = str(chat_entry["type"])
                imp_travel, wit_contra = self.check_logic_flags(pid, chat_entry, meeting)
            else:
                chat_type = None
                imp_travel = None
                wit_contra = None

            if pm["seen_ticks"] > 0:
                time_alone: float | None = round(pm["alone_ticks"] / pm["seen_ticks"], 6)
                wit_count: int | None = len(pm["witness_ids"])
            else:
                time_alone = None
                wit_count = None

            if include_social_counts:
                vouches = sum(
                    1
                    for c in quick_chat_items
                    if c["player"] != pid
                    and c["type"] == "VOUCH"
                    and c.get("args", {}).get("target") == pid
                )
                accusations = sum(
                    1
                    for c in quick_chat_items
                    if c["player"] != pid
                    and c["type"] == "ACCUSE"
                    and c.get("args", {}).get("target") == pid
                )
            else:
                vouches = None
                accusations = None

            rows.append(
                {
                    "player_id": pid,
                    "body_proximity": body_prox,
                    "reported_body": reported,
                    "task_bar_discrepancy": pm["task_bar_discrepancy"],
                    "saw_vent": saw_vent,
                    "chat_type": chat_type,
                    "logic_impossible_travel": imp_travel,
                    "time_alone_ratio": time_alone,
                    "unique_witnesses_count": wit_count,
                    "logic_witness_contradiction": wit_contra,
                    "vouches_received": vouches,
                    "accusations_received": accusations,
                }
            )
        return rows

    def chat_context(self, meeting: dict[str, Any]) -> tuple[dict[str, str], str | None, str | None]:
        seen_rooms = {
            p: str(self.mem[p]["last_room"])
            for p in self.other_slots
            if self.mem[p]["seen_ever"] and self.mem[p]["last_room"] in ROOMS
        }
        windows = meeting["time_windows"]
        self_room: str | None = None
        matched_win: str | None = None
        if windows and self.self_room_visits:
            visit_t, visit_rm = self.self_room_visits[-1]
            if visit_rm in ROOMS:
                self_room = visit_rm
                matched_win = windows[-1]
                for w_str in windows:
                    bounds = parse_time_window(w_str)
                    if bounds and bounds[0] <= visit_t <= bounds[1]:
                        matched_win = w_str
                        break
        return seen_rooms, self_room, matched_win


class MiniAmongUsEnv:
    """Partial-observability Mini-Among Us RL environment with RRT* navigation & Bayes meetings."""

    def __init__(
        self,
        role_mode: str = "crewmate",
        bayes_tier: int = 4,
        meeting_mode: str = "bayes_net",
        bayes_net: AmongUsBayesNet | None = None,
        bayes_model_path: str | Path | None = None,
        bayes_method: str = "lws",
        bayes_n_samples: int = 2000,
        frame_skip: int = 5,
        rrt_max_iter: int = 200,
        vote_threshold: float = 0.35,
        chat_accuse_threshold: float = 0.45,
        chat_vouch_threshold: float = 0.18,
        teammates_use_bayes: bool = True,
        reward_config: RewardConfig | None = None,
        seed: int | None = None,
    ) -> None:
        if role_mode not in ("crewmate", "impostor", "both"):
            raise ValueError(f"role_mode must be 'crewmate'|'impostor'|'both', got {role_mode}")
        if bayes_tier not in (1, 2, 3, 4):
            raise ValueError(f"bayes_tier must be in {{1,2,3,4}}, got {bayes_tier}")
        if meeting_mode not in ("bayes_net", "heuristic"):
            raise ValueError(f"meeting_mode must be 'bayes_net'|'heuristic', got {meeting_mode}")
        if frame_skip <= 0:
            raise ValueError(f"frame_skip must be positive, got {frame_skip}")

        self.role_mode: str = role_mode
        self.bayes_tier: int = int(bayes_tier)
        self.meeting_mode: str = meeting_mode
        self.bayes_method: str = bayes_method
        self.bayes_n_samples: int = int(bayes_n_samples)
        self.frame_skip: int = int(frame_skip)
        self.rrt_max_iter: int = int(rrt_max_iter)
        self.vote_threshold: float = float(vote_threshold)
        self.chat_accuse_threshold: float = float(chat_accuse_threshold)
        self.chat_vouch_threshold: float = float(chat_vouch_threshold)
        self.teammates_use_bayes: bool = bool(teammates_use_bayes)
        self.reward_cfg: RewardConfig = reward_config or RewardConfig()

        self._env_rng = random.Random(seed)
        self._bot_rng = random.Random(self._env_rng.randint(0, 2**31 - 1))

        if bayes_net is not None:
            self.bayes_net: AmongUsBayesNet | None = bayes_net
        elif bayes_model_path is not None:
            self.bayes_net = AmongUsBayesNet.load(bayes_model_path)
        elif self.meeting_mode == "bayes_net":
            self.bayes_net = _default_bayes_net()
        else:
            self.bayes_net = None

        self.planner = RRTStarPlanner()
        self.follower = PathFollower(planner=self.planner, max_iter=self.rrt_max_iter)

        self.engine: MiniAmongUsEngine = MiniAmongUsEngine(
            seed=self._env_rng.randint(0, 2**31 - 1), record_ticks=False
        )
        self.agent_id: str = "P0"
        self.other_slots: tuple[str, ...] = ("P1", "P2", "P3", "P4")
        self._bot_mems: dict[str, dict[str, Any]] = {p: {} for p in PLAYERS}
        self._tracker: _PlayerObsTracker = _PlayerObsTracker("P0")
        self._teammate_trackers: dict[str, _PlayerObsTracker] = {}
        self._player_mem: dict[str, dict[str, Any]] = {}
        self.suspicion: dict[str, float] = {}
        self._meetings_held: int = 0
        self._meeting_history: list[dict[str, Any]] = []
        self._vote_hits: int = 0
        self._vote_total: int = 0
        self._tasks_completed_personal: int = 0
        self._episode_steps: int = 0
        self._done: bool = False

        self._active_nav_action: int | None = None
        self._active_nav_goal: tuple[float, float] | None = None
        self._active_nav_replan_tick: int = 0
        self._nav_tick_counter: int = 0

    def _init_round_buffers(self, obs: dict[str, Any]) -> None:
        self._tracker.reset_round(obs)
        self._player_mem = self._tracker.mem
        for p, tr in self._teammate_trackers.items():
            if p in self.engine.alive_set:
                tr.reset_round(self.engine.get_observation(p))
        self._active_nav_action = None
        self._active_nav_goal = None
        self._active_nav_replan_tick = 0
        self._nav_tick_counter = 0

    def _reset_uniform_suspicion(self, obs: dict[str, Any]) -> None:
        alive_set = set(obs["alive_players"])
        alive_others = [p for p in self.other_slots if p in alive_set]
        if not alive_others:
            self.suspicion = {p: 0.0 for p in self.other_slots}
            return
        u = 1.0 / len(alive_others)
        self.suspicion = {p: (u if p in alive_set else 0.0) for p in self.other_slots}

    def reset(
        self,
        seed: int | None = None,
        agent_slot: str | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset episode and return `(obs_float32_112, info)` using strict partial obs."""
        if seed is not None:
            self._env_rng = random.Random(seed)
            self._bot_rng = random.Random(self._env_rng.randint(0, 2**31 - 1))

        eng_seed = self._env_rng.randint(0, 2**31 - 1)
        self.engine = MiniAmongUsEngine(seed=eng_seed, record_ticks=False)
        self._bot_mems = {p: {} for p in PLAYERS}

        if agent_slot is not None:
            if agent_slot not in PLAYERS:
                raise ValueError(f"Unknown agent_slot: {agent_slot}")
            self.agent_id = agent_slot
        elif self.role_mode == "crewmate":
            crew = [p for p in PLAYERS if p != self.engine.impostor_id]
            self.agent_id = self._env_rng.choice(crew)
        elif self.role_mode == "impostor":
            self.agent_id = self.engine.impostor_id
        else:
            self.agent_id = self._env_rng.choice(PLAYERS)

        self.other_slots = tuple(p for p in PLAYERS if p != self.agent_id)
        self._tracker = _PlayerObsTracker(self.agent_id)
        self._teammate_trackers = (
            {
                p: _PlayerObsTracker(p)
                for p in self.other_slots
                if self.engine.roles[p] == "CREWMATE"
            }
            if self.teammates_use_bayes and self.meeting_mode == "bayes_net"
            else {}
        )
        self.follower = PathFollower(planner=self.planner, max_iter=self.rrt_max_iter)
        self._meetings_held = 0
        self._meeting_history = []
        self._vote_hits = 0
        self._vote_total = 0
        self._tasks_completed_personal = 0
        self._episode_steps = 0
        self._done = False

        obs = self.engine.get_observation(self.agent_id)
        self._init_round_buffers(obs)
        self._reset_uniform_suspicion(obs)
        self._update_all_trackers(obs)

        vec = self._build_obs(obs)
        info = self._build_info(obs, reward_terms={})
        return vec, info

    def _update_all_trackers(self, agent_obs: dict[str, Any]) -> None:
        self._tracker.update(agent_obs)
        for p, tr in self._teammate_trackers.items():
            if p in self.engine.alive_set:
                tr.update(self.engine.get_observation(p))

    def _nearest_objective_target(
        self, obs: dict[str, Any]
    ) -> tuple[tuple[float, float] | None, str]:
        px, py = float(obs["x"]), float(obs["y"])
        if obs["my_role"] == "CREWMATE":
            inc = set(obs["incomplete_tasks"])
            candidates = [st for st in obs["assigned_tasks"] if st["station_id"] in inc]
            if not candidates:
                return (None, "")
            best = min(candidates, key=lambda st: (st["x"] - px) ** 2 + (st["y"] - py) ** 2)
            return ((float(best["x"]), float(best["y"])), str(best["room"]))

        vents = obs["map_geometry"].get("vents", VENTS)
        if not vents:
            return (None, "")
        best_v = min(vents, key=lambda v: (v["x"] - px) ** 2 + (v["y"] - py) ** 2)
        return ((float(best_v["x"]), float(best_v["y"])), str(best_v["room"]))

    def _build_obs(self, obs: dict[str, Any]) -> np.ndarray:
        """Assemble exact 112-dim float32 observation vector strictly from `obs` and self tracker."""
        vec = np.zeros(OBS_DIM, dtype=np.float32)
        px, py = float(obs["x"]), float(obs["y"])
        vx, vy = float(obs["vx"]), float(obs["vy"])
        is_imp = obs["my_role"] == "IMPOSTOR"
        alive_set = set(obs["alive_players"])

        # 1. Self & global state (0:15)
        vec[0] = px / WORLD_WIDTH
        vec[1] = py / WORLD_HEIGHT
        vec[2] = max(-1.5, min(1.5, vx / PLAYER_SPEED))
        vec[3] = max(-1.5, min(1.5, vy / PLAYER_SPEED))
        vec[4] = 1.0 if is_imp else 0.0
        vec[5] = 1.0 if obs["is_alive"] else 0.0
        vec[6] = 1.0 if obs["is_doing_task"] else 0.0
        vec[7] = float(obs["task_progress_ratio"])
        vec[8] = float(obs["vision_radius"]) / IMPOSTOR_VISION
        vec[9] = 1.0 if obs["lights_out"] else 0.0
        vec[10] = float(obs["tasks_completed_total"]) / float(TASKS_WIN_THRESHOLD)
        vec[11] = len(obs["alive_players"]) / float(len(PLAYERS))
        vec[12] = float(obs["map_time"]) / MAX_MAP_TIME
        vec[13] = float(obs["round_time"]) / MAX_MAP_TIME
        vec[14] = min(1.0, float(obs["round"]) / 5.0)

        # 2. Zone one-hot (15:28)
        z_idx = ZONE_TO_IDX.get(str(obs["zone"]))
        if z_idx is not None:
            vec[15 + z_idx] = 1.0

        # 3. Cooldowns & affordances (28:40)
        vec[28] = min(1.0, float(obs["emergency_cooldown"]) / EMERGENCY_COOLDOWN_START)
        vec[29] = min(1.0, float(obs["meetings_called_by_me"]))
        vec[30] = 1.0 if obs["can_report"] else 0.0
        vec[31] = 1.0 if obs["can_call_meeting"] else 0.0
        vec[32] = 1.0 if obs["can_start_task"] else 0.0
        vec[33] = 1.0 if obs["near_lights_panel"] else 0.0
        if is_imp:
            vec[34] = min(1.0, float(obs.get("kill_cooldown", 0.0)) / POST_KILL_COOLDOWN)
            vec[35] = min(1.0, float(obs.get("vent_cooldown", 0.0)) / VENT_COOLDOWN)
            vec[36] = min(1.0, float(obs.get("sabotage_cooldown", 0.0)) / SABOTAGE_COOLDOWN)
            vec[37] = 1.0 if obs.get("can_kill_target") is not None else 0.0
            vec[38] = 1.0 if obs.get("can_vent", False) else 0.0
            vec[39] = 1.0 if obs.get("can_sabotage", False) else 0.0

        # 4. Objective vectors (40:58)
        task_pt, task_room = self._nearest_objective_target(obs)
        targets = (
            (task_pt, task_room),
            (LIGHTS_PANEL_POS, "Electrical"),
            (EMERGENCY_BUTTON_POS, "Cafeteria"),
        )
        for idx_t, (pt, z_name) in enumerate(targets):
            base = 40 + idx_t * 5
            if pt is None:
                continue
            dx = pt[0] - px
            dy = pt[1] - py
            dist = math.hypot(dx, dy)
            ux, uy = _wall_aware_unit_dir(px, py, z_name, pt[0], pt[1])
            vec[base + 0] = dx / WORLD_WIDTH
            vec[base + 1] = dy / WORLD_HEIGHT
            vec[base + 2] = min(1.0, dist / WORLD_DIAG)
            vec[base + 3] = ux
            vec[base + 4] = uy

        n_inc = len(obs["incomplete_tasks"])
        vec[55] = float(n_inc) / float(TASKS_PER_CREWMATE)
        vec[56] = 1.0 if n_inc > 0 else 0.0
        vec[57] = 1.0 if (obs["lights_out"] and not is_imp) else 0.0

        # 5. Other 4 players spatial memory (58:94, 4 x 9)
        vis_ids = {vp["player_id"] for vp in obs["visible_players"]}
        t_now = float(obs["map_time"])
        for slot_i, p in enumerate(self.other_slots):
            base = 58 + slot_i * 9
            pm = self._tracker.mem[p]
            p_alive = p in alive_set
            p_vis = p in vis_ids
            vec[base + 0] = 1.0 if p_alive else 0.0
            vec[base + 1] = 1.0 if p_vis else 0.0
            if p_alive and pm["seen_ever"]:
                vec[base + 2] = (pm["last_x"] - px) / WORLD_WIDTH
                vec[base + 3] = (pm["last_y"] - py) / WORLD_HEIGHT
                if p_vis:
                    vec[base + 4] = max(-1.5, min(1.5, pm["last_vx"] / PLAYER_SPEED))
                    vec[base + 5] = max(-1.5, min(1.5, pm["last_vy"] / PLAYER_SPEED))
                    vec[base + 6] = 1.0 if pm["is_doing_task"] else 0.0
                age = max(0.0, t_now - float(pm["last_seen_t"]))
                vec[base + 7] = min(1.0, age / 30.0)
            else:
                vec[base + 7] = 1.0
            vec[base + 8] = 1.0 if (p_alive and pm["saw_crime"]) else 0.0

        # 6. Bayes suspicion posterior (94:98)
        for slot_i, p in enumerate(self.other_slots):
            vec[94 + slot_i] = float(self.suspicion.get(p, 0.0)) if p in alive_set else 0.0

        # 7. Nearest visible body (98:102)
        if obs["visible_bodies"]:
            nb = min(
                obs["visible_bodies"],
                key=lambda b: (b["x"] - px) ** 2 + (b["y"] - py) ** 2,
            )
            bdx = float(nb["x"]) - px
            bdy = float(nb["y"]) - py
            vec[98] = 1.0
            vec[99] = bdx / WORLD_WIDTH
            vec[100] = bdy / WORLD_HEIGHT
            vec[101] = min(1.0, math.hypot(bdx, bdy) / WORLD_DIAG)

        # 8. Meeting & Bayesian social context (102:112)
        summary = obs["last_meeting_summary"]
        alive_other_probs = [
            max(1e-9, float(self.suspicion.get(p, 0.0)))
            for p in self.other_slots
            if p in alive_set
        ]
        max_susp = max(alive_other_probs) if alive_other_probs else 0.0
        if len(alive_other_probs) > 1:
            z_sum = sum(alive_other_probs)
            norm_p = [val / z_sum for val in alive_other_probs]
            ent = -sum(val * math.log(val) for val in norm_p if val > 0.0)
            ent_norm = min(1.0, ent / math.log(len(norm_p)))
        else:
            ent_norm = 0.0

        any_crime = any(
            (p in alive_set) and self._tracker.mem[p]["saw_crime"] for p in self.other_slots
        )
        any_task_disc = (
            self.bayes_tier >= 2
            and any(
                (p in alive_set) and self._tracker.mem[p]["task_bar_discrepancy"] == 1
                for p in self.other_slots
            )
        )
        vec[102] = min(1.0, float(self._meetings_held) / 5.0)
        vec[103] = 1.0 if (summary and summary.get("ejected") is not None) else 0.0
        vec[104] = 1.0 if (summary and summary.get("trigger") == "BODY_REPORT") else 0.0
        vec[105] = max_susp
        vec[106] = ent_norm
        vec[107] = float(self.bayes_tier) / 4.0
        vec[108] = 1.0 if any_crime else 0.0
        vec[109] = 1.0 if any_task_disc else 0.0
        vec[110] = min(1.0, len(obs["visible_players"]) / 4.0)
        if self._tracker.last_any_seen_t >= 0.0:
            vec[111] = min(1.0, max(0.0, t_now - self._tracker.last_any_seen_t) / 30.0)
        else:
            vec[111] = 1.0

        return vec

    def get_action_mask(self, obs: dict[str, Any] | None = None) -> np.ndarray:
        """Return exact boolean mask over the 15 `tactical_rrt` discrete actions."""
        if obs is None:
            obs = self.engine.get_observation(self.agent_id)
        mask = np.zeros(NUM_ACTIONS, dtype=np.bool_)
        if not obs["is_alive"] or obs["phase"] != "MAP":
            mask[0] = True
            return mask

        is_imp = obs["my_role"] == "IMPOSTOR"
        if not is_imp and obs["is_doing_task"]:
            # Focus during active 5s task channeling: keep finishing or abort for real threats
            mask[0] = True
            mask[1] = True
            mask[2] = bool(obs["lights_out"])
            mask[3] = bool(obs["visible_bodies"])
            mask[10] = len(obs["visible_players"]) > 0
            mask[11] = bool(obs["can_report"])
            return mask

        mask[0] = True  # HOLD_IDLE
        mask[1] = bool(is_imp or len(obs["incomplete_tasks"]) > 0)
        mask[2] = bool(obs["lights_out"])
        mask[3] = bool(obs["visible_bodies"])
        mask[4] = int(obs["meetings_called_by_me"]) < 1
        mask[5:10] = True  # PATROL_MEDBAY..ELECTRICAL

        alive_set = set(obs["alive_players"])
        max_susp = max(
            (float(self.suspicion.get(p, 0.0)) for p in self.other_slots if p in alive_set),
            default=0.0,
        )
        if is_imp:
            mask[10] = len(obs["visible_players"]) > 0
        else:
            mask[10] = len(obs["visible_players"]) > 0 or max_susp >= 0.35

        mask[11] = bool(
            obs["can_report"]
            or obs["can_call_meeting"]
            or obs["can_start_task"]
            or obs["near_lights_panel"]
        )
        if is_imp:
            mask[12] = obs.get("can_kill_target") is not None
            mask[13] = bool(obs.get("can_vent", False))
            mask[14] = bool(obs.get("can_sabotage", False))

        return mask

    def _resolve_action_goal(
        self, action: int, obs: dict[str, Any]
    ) -> tuple[tuple[float, float] | None, list[ThreatCircle]]:
        px, py = float(obs["x"]), float(obs["y"])
        is_imp = obs["my_role"] == "IMPOSTOR"

        if action == 1:
            pt, _ = self._nearest_objective_target(obs)
            return (pt, [])
        if action == 2:
            return (LIGHTS_PANEL_POS, [])
        if action == 3 and obs["visible_bodies"]:
            nb = min(
                obs["visible_bodies"],
                key=lambda b: (b["x"] - px) ** 2 + (b["y"] - py) ** 2,
            )
            return ((float(nb["x"]), float(nb["y"])), [])
        if action == 4:
            return (EMERGENCY_BUTTON_POS, [])
        if 5 <= action <= 9:
            return (ROOM_CENTERS[PATROL_ROOMS[action - 5]], [])
        if action == 10:
            if is_imp and obs["visible_players"]:
                nv = min(
                    obs["visible_players"],
                    key=lambda v: (v["x"] - px) ** 2 + (v["y"] - py) ** 2,
                )
                return ((float(nv["x"]), float(nv["y"])), [])

            threats: list[ThreatCircle] = []
            vis_map = {vp["player_id"]: vp for vp in obs["visible_players"]}
            alive_set = set(obs["alive_players"])
            for p in self.other_slots:
                if p not in alive_set:
                    continue
                susp = float(self.suspicion.get(p, 0.0))
                pm = self._tracker.mem[p]
                if p in vis_map:
                    vp = vis_map[p]
                    w = 18.0 + 30.0 * susp + (25.0 if pm["saw_crime"] else 0.0)
                    threats.append((float(vp["x"]), float(vp["y"]), 115.0, w))
                elif pm["seen_ever"] and susp >= 0.35:
                    threats.append((float(pm["last_x"]), float(pm["last_y"]), 105.0, 20.0 * susp))

            best_room = "Cafeteria"
            best_score = -1e9
            for rname, (rx, ry) in ROOM_CENTERS.items():
                min_td = min(
                    (math.hypot(rx - tx, ry - ty) for tx, ty, _, _ in threats),
                    default=500.0,
                )
                travel_pen = 0.20 * math.hypot(rx - px, ry - py)
                sc = min_td - travel_pen
                if sc > best_score:
                    best_score = sc
                    best_room = rname
            return (ROOM_CENTERS[best_room], threats)

        return (None, [])

    def _plan_or_reuse_navigation(self, action: int, obs: dict[str, Any]) -> None:
        goal, threats = self._resolve_action_goal(action, obs)
        if goal is None:
            self._active_nav_action = None
            self._active_nav_goal = None
            self.follower.goal = None
            self.follower.path = []
            return

        need_replan = (
            self._active_nav_action != action
            or self._active_nav_goal is None
            or math.hypot(
                goal[0] - self._active_nav_goal[0], goal[1] - self._active_nav_goal[1]
            )
            > 25.0
            or (action == 10 and (self._nav_tick_counter - self._active_nav_replan_tick) >= 10)
            or not self.follower.path
        )
        if need_replan:
            seed = self._env_rng.randint(0, 2**31 - 1)
            self.follower.set_goal(
                (float(obs["x"]), float(obs["y"])),
                goal,
                threats=threats,
                seed=seed,
            )
            self._active_nav_action = action
            self._active_nav_goal = goal
            self._active_nav_replan_tick = self._nav_tick_counter

    def _run_bayes_chat_for_player(
        self, player_id: str, tracker: _PlayerObsTracker, sp_obs: dict[str, Any]
    ) -> dict[str, Any]:
        assert self.bayes_net is not None
        assert sp_obs["meeting"] is not None
        ev_pre = tracker.build_evidence_rows(
            sp_obs,
            list(sp_obs["meeting"]["quick_chat"]),
            include_social_counts=False,
        )
        seen_rooms, self_room, matched_win = tracker.chat_context(sp_obs["meeting"])
        return self.bayes_net.choose_meeting_chat(
            ev_pre,
            self_player=player_id,
            tier=self.bayes_tier,
            method=self.bayes_method,
            n_samples=self.bayes_n_samples,
            seed=self._env_rng.randint(0, 2**31 - 1),
            sightings=sp_obs["my_recent_sightings"],
            seen_rooms=seen_rooms,
            self_room=self_room,
            time_window=matched_win,
            accuse_threshold=self.chat_accuse_threshold,
            vouch_threshold=self.chat_vouch_threshold,
        )

    def _run_bayes_vote_for_player(
        self, player_id: str, tracker: _PlayerObsTracker, vote_obs: dict[str, Any]
    ) -> tuple[str, dict[str, float]]:
        assert self.bayes_net is not None
        assert vote_obs["meeting"] is not None
        ev_post = tracker.build_evidence_rows(
            vote_obs,
            list(vote_obs["meeting"]["quick_chat"]),
            include_social_counts=True,
        )
        post = self.bayes_net.predict_meeting_posterior(
            ev_post,
            self_player=player_id,
            tier=self.bayes_tier,
            method=self.bayes_method,
            n_samples=self.bayes_n_samples,
            seed=self._env_rng.randint(0, 2**31 - 1),
        )
        if not post:
            return ("SKIP", post)
        best_p = max(post, key=post.get)
        choice = best_p if post[best_p] >= self.vote_threshold else "SKIP"
        return (choice, post)

    def _resolve_meeting(self, reward_terms: dict[str, float]) -> dict[str, Any]:
        """Resolve `MEETING_CHAT` + `MEETING_VOTE` via Option B two-pass Bayes inference."""
        assert self.engine.phase == "MEETING_CHAT" and self.engine.current_meeting is not None
        self._meetings_held += 1
        agent_chat: tuple[str, dict[str, Any]] | None = None
        agent_chat_text: str = ""
        pre_post: dict[str, float] = {}
        post_post: dict[str, float] = {}

        # Phase A (Pass 1): Quick Chat Discussion
        while self.engine.phase == "MEETING_CHAT":
            speaker = self.engine.current_speaker()
            assert speaker is not None
            sp_obs = self.engine.get_observation(speaker)
            use_agent_bayes = (
                speaker == self.agent_id
                and self.meeting_mode == "bayes_net"
                and sp_obs["my_role"] == "CREWMATE"
            )
            teammate_tr = self._teammate_trackers.get(speaker)
            if use_agent_bayes or (teammate_tr is not None and sp_obs["my_role"] == "CREWMATE"):
                tr = self._tracker if use_agent_bayes else teammate_tr
                assert tr is not None
                chat_res = self._run_bayes_chat_for_player(speaker, tr, sp_obs)
                ctype = str(chat_res["chat_type"])
                cargs = dict(chat_res["args"])
                if speaker == self.agent_id:
                    pre_post = chat_res["pre_chat_posterior"]
                    agent_chat = (ctype, cargs)
                    agent_chat_text = str(chat_res["text"])
            else:
                ctype, cargs = choose_bot_chat(sp_obs, self._bot_rng)
                if speaker == self.agent_id:
                    agent_chat = (ctype, dict(cargs))
                    agent_chat_text = format_quick_chat(ctype, cargs)
            self.engine.submit_chat(speaker, ctype, cargs)

        # Phase B (Pass 2): Re-score complete meeting chat & vote
        assert self.engine.phase == "MEETING_VOTE" and self.engine.current_meeting is not None
        vote_obs = self.engine.get_observation(self.agent_id)
        alive_at_meeting = list(vote_obs["meeting"]["alive_at_meeting"])
        is_imp = vote_obs["my_role"] == "IMPOSTOR"

        if self.meeting_mode == "bayes_net":
            if is_imp:
                agent_vote = choose_bot_vote(vote_obs, self._bot_rng)
                post_post = {}
            else:
                agent_vote, post_post = self._run_bayes_vote_for_player(
                    self.agent_id, self._tracker, vote_obs
                )
                for p in self.other_slots:
                    self.suspicion[p] = float(post_post.get(p, 0.0))
        else:
            agent_vote = choose_bot_vote(vote_obs, self._bot_rng)
            post_post = {
                p: float(self.suspicion.get(p, 0.0))
                for p in alive_at_meeting
                if p != self.agent_id
            }

        votes: dict[str, str] = {}
        for p in alive_at_meeting:
            if p == self.agent_id:
                votes[p] = agent_vote
            else:
                teammate_tr = self._teammate_trackers.get(p)
                if teammate_tr is not None and self.engine.roles[p] == "CREWMATE":
                    tm_vote, _ = self._run_bayes_vote_for_player(
                        p, teammate_tr, self.engine.get_observation(p)
                    )
                    votes[p] = tm_vote
                else:
                    votes[p] = choose_bot_vote(self.engine.get_observation(p), self._bot_rng)
        self.engine.step_votes(votes)

        last_m = self.engine.meetings_log[-1]
        ejected = last_m["ejected"]
        ejected_role = last_m["ejected_role"]
        true_imp = self.engine.impostor_id

        voted_impostor: bool | None = None
        top1_correct: bool | None = None
        if not is_imp:
            voted_impostor = agent_vote == true_imp
            self._vote_total += 1
            if voted_impostor:
                self._vote_hits += 1
                reward_terms["correct_vote"] = (
                    reward_terms.get("correct_vote", 0.0) + self.reward_cfg.correct_vote
                )
            elif agent_vote != "SKIP" or (ejected is not None and ejected_role == "CREWMATE"):
                reward_terms["misvote"] = (
                    reward_terms.get("misvote", 0.0) + self.reward_cfg.misvote
                )
            if post_post:
                top1_correct = max(post_post, key=post_post.get) == true_imp
        else:
            if ejected == self.agent_id:
                reward_terms["imp_ejected"] = (
                    reward_terms.get("imp_ejected", 0.0) + self.reward_cfg.imp_ejected
                )
            else:
                reward_terms["imp_survive_meeting"] = (
                    reward_terms.get("imp_survive_meeting", 0.0)
                    + self.reward_cfg.imp_survive_meeting
                )

        if not is_imp and ejected == self.agent_id:
            reward_terms["died"] = reward_terms.get("died", 0.0) + self.reward_cfg.died

        if self.engine.phase == "MAP":
            self._init_round_buffers(self.engine.get_observation(self.agent_id))
            alive_now = set(self.engine.alive_players())
            total_s = sum(self.suspicion.get(p, 0.0) for p in self.other_slots if p in alive_now)
            if total_s > 0.0:
                self.suspicion = {
                    p: (self.suspicion.get(p, 0.0) / total_s if p in alive_now else 0.0)
                    for p in self.other_slots
                }
            else:
                self._reset_uniform_suspicion(self.engine.get_observation(self.agent_id))

        record = {
            "meeting_id": int(last_m["meeting_id"]),
            "trigger": last_m["trigger"],
            "agent_chat": agent_chat,
            "agent_chat_text": agent_chat_text,
            "agent_vote": agent_vote,
            "ejected": ejected,
            "ejected_role": ejected_role,
            "voted_impostor": voted_impostor,
            "top1_correct": top1_correct,
            "pre_chat_posterior": pre_post,
            "post_chat_posterior": post_post,
        }
        self._meeting_history.append(record)
        return record

    def _fast_forward_to_game_over(self) -> None:
        """Advance remaining bots after agent elimination/ejection until `GAME_OVER`."""
        safety = 0
        while self.engine.phase != "GAME_OVER" and safety < 4000:
            safety += 1
            if self.engine.phase == "MAP":
                inputs = {
                    p: choose_bot_step_input(
                        self.engine.get_observation(p), self._bot_mems[p], self._bot_rng
                    )
                    for p in self.engine.alive_players()
                }
                self.engine.step(inputs, dt=DEFAULT_DT)
            elif self.engine.phase == "MEETING_CHAT":
                sp = self.engine.current_speaker()
                assert sp is not None
                ctype, cargs = choose_bot_chat(self.engine.get_observation(sp), self._bot_rng)
                self.engine.submit_chat(sp, ctype, cargs)
            elif self.engine.phase == "MEETING_VOTE":
                assert self.engine.current_meeting is not None
                votes = {
                    p: choose_bot_vote(self.engine.get_observation(p), self._bot_rng)
                    for p in self.engine.current_meeting["alive_at_meeting"]
                }
                self.engine.step_votes(votes)

    def _build_info(self, obs: dict[str, Any], reward_terms: dict[str, float]) -> dict[str, Any]:
        go = obs["game_over"]
        winner = go["winner"] if go else None
        win_reason = go["win_reason"] if go else None
        crewmate_win = (winner == "CREWMATES") if winner is not None else None
        vote_acc = (
            round(self._vote_hits / self._vote_total, 4) if self._vote_total > 0 else float("nan")
        )
        return {
            "agent_id": self.agent_id,
            "role": obs["my_role"],
            "phase": obs["phase"],
            "round": obs["round"],
            "map_time": obs["map_time"],
            "bayes_tier": self.bayes_tier,
            "meeting_mode": self.meeting_mode,
            "teammates_use_bayes": self.teammates_use_bayes,
            "action_mask": self.get_action_mask(obs),
            "reward_terms": dict(reward_terms),
            "meetings": list(self._meeting_history),
            "winner": winner,
            "win_reason": win_reason,
            "crewmate_win": crewmate_win,
            "tasks_completed_personal": self._tasks_completed_personal,
            "voting_accuracy": vote_acc,
            "vote_hits": self._vote_hits,
            "vote_total": self._vote_total,
            "suspicion": dict(self.suspicion),
        }

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        """Execute one masked tactical action across up to `frame_skip` 10 Hz engine ticks."""
        if self._done:
            raise RuntimeError("Episode has ended; call reset() before step()")
        a_idx = int(action)
        if not (0 <= a_idx < NUM_ACTIONS):
            raise ValueError(f"Action {a_idx} out of range [0, {NUM_ACTIONS})")

        obs_start = self.engine.get_observation(self.agent_id)
        mask = self.get_action_mask(obs_start)
        if not bool(mask[a_idx]):
            raise ValueError(
                f"Illegal action {a_idx} ({ACTION_NAMES[a_idx]}) is masked off in current state"
            )

        self._episode_steps += 1
        is_imp = obs_start["my_role"] == "IMPOSTOR"
        reward_terms: dict[str, float] = {}
        reward_terms["step"] = self.reward_cfg.imp_step if is_imp else self.reward_cfg.crew_step

        if 1 <= a_idx <= 10:
            self._plan_or_reuse_navigation(a_idx, obs_start)
        else:
            self._active_nav_action = None
            self._active_nav_goal = None

        started_arrived = (
            1 <= a_idx <= 10
            and self.follower.is_arrived((float(obs_start["x"]), float(obs_start["y"])), tol=18.0)
        )
        prev_obs = obs_start
        for sub_i in range(self.frame_skip):
            if self.engine.phase != "MAP" or not prev_obs["is_alive"]:
                break
            self._nav_tick_counter += 1

            agent_inp = {
                "w": False,
                "a": False,
                "s": False,
                "d": False,
                "interact": False,
                "kill": False,
                "vent": False,
                "sabotage": False,
            }
            if a_idx == 1 and not is_imp and (prev_obs["is_doing_task"] or prev_obs["can_start_task"]):
                # Automatically start & hold stationary channeling once inside task station range
                if not prev_obs["is_doing_task"]:
                    agent_inp["interact"] = True
            elif a_idx == 2 and not is_imp and prev_obs["near_lights_panel"]:
                # Automatically start & hold stationary breaker repair once inside panel range
                if sub_i == 0:
                    agent_inp["interact"] = True
            elif a_idx == 3 and prev_obs["can_report"]:
                agent_inp["interact"] = True
            elif 1 <= a_idx <= 10:
                if self.follower.is_arrived((float(prev_obs["x"]), float(prev_obs["y"])), tol=18.0):
                    if sub_i > 0 and not started_arrived:
                        break
                else:
                    keys = self.follower.step_keys((float(prev_obs["x"]), float(prev_obs["y"])))
                    agent_inp.update(keys)
            elif sub_i == 0:
                if a_idx == 11:
                    agent_inp["interact"] = True
                elif a_idx == 12:
                    agent_inp["kill"] = True
                elif a_idx == 13:
                    agent_inp["vent"] = True
                elif a_idx == 14:
                    agent_inp["sabotage"] = True

            prev_inc = len(prev_obs["incomplete_tasks"])
            prev_prog = float(prev_obs["task_progress_ratio"])
            prev_lights = bool(prev_obs["lights_out"])
            prev_dead = len(prev_obs["dead_players"])
            prev_vis_count = len(prev_obs["visible_players"])

            inputs: dict[str, dict[str, bool]] = {}
            for p in self.engine.alive_players():
                if p == self.agent_id:
                    inputs[p] = agent_inp
                else:
                    inputs[p] = choose_bot_step_input(
                        self.engine.get_observation(p), self._bot_mems[p], self._bot_rng
                    )

            self.engine.step(inputs, dt=DEFAULT_DT)
            now_obs = self.engine.get_observation(self.agent_id)

            if self.engine.phase == "MAP":
                self._update_all_trackers(now_obs)

            if not is_imp:
                done_delta = prev_inc - len(now_obs["incomplete_tasks"])
                if done_delta > 0:
                    self._tasks_completed_personal += done_delta
                    reward_terms["task_complete"] = (
                        reward_terms.get("task_complete", 0.0)
                        + self.reward_cfg.task_complete * done_delta
                    )
                elif now_obs["is_doing_task"] and float(now_obs["task_progress_ratio"]) > prev_prog:
                    reward_terms["task_progress_tick"] = (
                        reward_terms.get("task_progress_tick", 0.0)
                        + self.reward_cfg.task_progress_tick
                    )

                if prev_lights and not now_obs["lights_out"]:
                    t_now = float(now_obs["map_time"])
                    fixed_by_me = any(
                        sg.get("kind") == "FIX_LIGHTS"
                        and abs(float(sg.get("t", -9.0)) - t_now) <= 0.15
                        for sg in now_obs["my_recent_sightings"]
                    )
                    if fixed_by_me:
                        reward_terms["fix_lights"] = (
                            reward_terms.get("fix_lights", 0.0) + self.reward_cfg.fix_lights
                        )
            else:
                if len(now_obs["dead_players"]) > prev_dead and agent_inp["kill"]:
                    reward_terms["imp_kill"] = (
                        reward_terms.get("imp_kill", 0.0) + self.reward_cfg.imp_kill
                    )
                    if prev_vis_count > 0:
                        reward_terms["imp_witnessed_kill"] = (
                            reward_terms.get("imp_witnessed_kill", 0.0)
                            + self.reward_cfg.imp_witnessed_kill
                        )
                if not prev_lights and now_obs["lights_out"] and agent_inp["sabotage"]:
                    reward_terms["imp_sabotage"] = (
                        reward_terms.get("imp_sabotage", 0.0) + self.reward_cfg.imp_sabotage
                    )

            prev_obs = now_obs
            if (
                self.engine.phase != "MAP"
                or not now_obs["is_alive"]
                or (not is_imp and len(now_obs["incomplete_tasks"]) < prev_inc)
                or (prev_lights and not now_obs["lights_out"])
            ):
                break

        if self.engine.phase == "MEETING_CHAT" and self.engine.current_meeting is not None:
            cm = self.engine.current_meeting
            if cm["trigger"] == "BODY_REPORT" and cm["caller"] == self.agent_id and not is_imp:
                reward_terms["report_body"] = (
                    reward_terms.get("report_body", 0.0) + self.reward_cfg.report_body
                )
            self._resolve_meeting(reward_terms)

        final_obs = self.engine.get_observation(self.agent_id)
        if not final_obs["is_alive"] and self.engine.phase != "GAME_OVER":
            if "imp_ejected" not in reward_terms and "died" not in reward_terms:
                reward_terms["died"] = reward_terms.get("died", 0.0) + self.reward_cfg.died
            self._fast_forward_to_game_over()
            final_obs = self.engine.get_observation(self.agent_id)
        elif not final_obs["is_alive"] and self.engine.phase == "GAME_OVER":
            if not is_imp and "imp_ejected" not in reward_terms and "died" not in reward_terms:
                reward_terms["died"] = reward_terms.get("died", 0.0) + self.reward_cfg.died

        done = self.engine.phase == "GAME_OVER" or not final_obs["is_alive"]
        if self.engine.phase == "GAME_OVER":
            go = final_obs["game_over"]
            assert go is not None
            won = (go["winner"] == "IMPOSTOR") if is_imp else (go["winner"] == "CREWMATES")
            if won:
                reward_terms["terminal"] = reward_terms.get("terminal", 0.0) + self.reward_cfg.win
            else:
                reward_terms["terminal"] = reward_terms.get("terminal", 0.0) + self.reward_cfg.loss

        self._done = bool(done)
        total_reward = float(sum(reward_terms.values()))
        vec = self._build_obs(final_obs)
        info = self._build_info(final_obs, reward_terms=reward_terms)
        return vec, total_reward, self._done, info
