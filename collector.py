"""Fast-Forward Meeting Collector backend for rapid human social-deduction data gathering.

Simulates the real-time 10 Hz 2D Map Phase headless using `engine.py` until a meeting
is triggered, presents one alive player's strictly partial-observability briefing, records
genuine human Quick Chat + Vote decisions (with reaction times), and appends completed
meeting logs to `data/fast_forward_games_log.jsonl` without touching `data/games_log.jsonl`.

References:
- Game rules inspired by Innersloth LLC (2018), *Among Us*; see REFERENCES.md.
"""

from __future__ import annotations

from collections import OrderedDict
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
from typing import Any
import uuid

from engine import (
    DEFAULT_DT,
    MiniAmongUsEngine,
    PLAYERS,
    ROOMS,
    choose_bot_chat,
    choose_bot_step_input,
    choose_bot_vote,
    get_zone,
)
from export_features import MEETING_FEATURE_COLUMNS, extract_meeting_rows

MAX_ACTIVE_SESSIONS = 128
MAX_SIM_ATTEMPTS = 40
FAST_FORWARD_LOG_NAME = "fast_forward_games_log.jsonl"
FAST_FORWARD_CSV_NAME = "fast_forward_meeting_features.csv"
COMBINED_HUMAN_CSV_NAME = "human_meeting_features_combined.csv"


@dataclass
class CollectorSession:
    session_id: str
    engine: MiniAmongUsEngine
    human_pid: str
    tag: str
    role_pref: str
    scenario_bias: str
    briefing: dict[str, Any]
    logged: bool = False


_sessions: OrderedDict[str, CollectorSession] = OrderedDict()


def clear_sessions() -> None:
    """Clear in-memory fast-forward sessions (used on server reset/tests)."""
    _sessions.clear()


def _store_session(session: CollectorSession) -> None:
    _sessions[session.session_id] = session
    while len(_sessions) > MAX_ACTIVE_SESSIONS:
        _sessions.popitem(last=False)


def _get_session(session_id: str) -> CollectorSession:
    sess = _sessions.get(session_id)
    if sess is None:
        raise KeyError(f"Unknown or expired collector session: {session_id}")
    return sess


def _collector_bot_input(
    obs: dict[str, Any],
    mem: dict[str, Any],
    rng: random.Random,
    scenario_bias: str,
) -> dict[str, bool]:
    """Run baseline bot step with optional balanced vent surfacing for richer E3 cues."""
    inp = choose_bot_step_input(obs, mem, rng)
    if (
        scenario_bias == "balanced"
        and obs.get("my_role") == "IMPOSTOR"
        and obs.get("can_vent")
        and not inp.get("kill")
        and not inp.get("sabotage")
        and rng.random() < 0.25
    ):
        inp = {k: False for k in inp}
        inp["vent"] = True
    return inp


def _score_crewmate_seat(eng: MiniAmongUsEngine, pid: str) -> tuple[int, str]:
    """Score alive Crewmate seats so humans get rich, non-trivial meeting observations."""
    sightings = eng.round_sightings.get(pid, [])
    saw_crime = sum(1 for s in sightings if s.get("kind") in ("SAW_KILL", "SAW_VENT"))
    saw_players = sum(1 for s in sightings if s.get("kind") == "SAW_PLAYER")
    is_caller = 1 if eng.current_meeting and eng.current_meeting["caller"] == pid else 0

    saw_task_count = 0
    for tick in eng.ticks_log:
        pmap = tick.get("players", {})
        me = pmap.get(pid)
        if not me:
            continue
        for other in me.get("visible_players", []):
            odata = pmap.get(other)
            if odata and odata.get("is_doing_task"):
                saw_task_count += 1
                break

    score = saw_crime * 10 + is_caller * 4 + min(saw_task_count, 4) * 2 + min(saw_players, 5)
    return (score, pid)


def build_briefing(eng: MiniAmongUsEngine, human_pid: str) -> dict[str, Any]:
    """Build a strictly partial-observability briefing for `human_pid` at meeting start."""
    if eng.current_meeting is None:
        raise ValueError("Cannot build briefing outside an active meeting")

    obs = eng.get_observation(human_pid)
    cm = eng.current_meeting
    round_num = int(cm["round"])
    t_called = float(cm["t_called"])
    round_ticks = [tk for tk in eng.ticks_log if int(tk["round"]) == round_num]

    my_trail: list[dict[str, Any]] = []
    rooms_visited: list[str] = []
    rooms_seen_set: set[str] = set()
    last_seen_players: dict[str, dict[str, Any]] = {}
    saw_body_victim = False

    # Active visible task observation windows keyed by observed player ID
    active_task_obs: dict[str, dict[str, Any]] = {}
    task_bar_observations: list[dict[str, Any]] = []

    def _finalize_task_obs(other: str, end_t: float, bar_now: int, finished_clean: bool) -> None:
        rec = active_task_obs.pop(other, None)
        if rec is None:
            return
        dur = round(max(0.1, end_t - rec["t_start"]), 1)
        delta = int(bar_now - rec["bar_start"])
        if finished_clean:
            mismatch = delta <= 0 and dur >= 1.5
            status = (
                f"Task bar stayed at {bar_now} (+0) after {dur:.1f}s!"
                if mismatch
                else f"Task bar rose (+{max(1, delta)}) after {dur:.1f}s"
            )
            task_bar_observations.append(
                {
                    "player": other,
                    "zone": rec["zone"],
                    "t_start": round(rec["t_start"], 1),
                    "t_end": round(end_t, 1),
                    "duration_sec": dur,
                    "task_bar_delta": delta,
                    "mismatch": mismatch,
                    "status": status,
                }
            )
        elif dur >= 0.5:
            task_bar_observations.append(
                {
                    "player": other,
                    "zone": rec["zone"],
                    "t_start": round(rec["t_start"], 1),
                    "t_end": round(end_t, 1),
                    "duration_sec": dur,
                    "task_bar_delta": delta,
                    "mismatch": False,
                    "status": (
                        f"Saw standing at task in {rec['zone']} ({dur:.1f}s; walked out of view)"
                        if delta == 0
                        else f"Task bar moved (+{delta}) while nearby"
                    ),
                }
            )

    prev_bar = 0
    for idx, tick in enumerate(round_ticks):
        t_val = float(tick["t"])
        bar_now = int(tick["tasks_completed_total"])
        if idx == 0:
            prev_bar = bar_now
        p_map = tick.get("players", {})
        me_data = p_map.get(human_pid)
        if me_data is None:
            continue

        zone = str(me_data["zone"])
        if zone in ROOMS and zone not in rooms_seen_set:
            rooms_seen_set.add(zone)
            rooms_visited.append(zone)

        if idx == 0 or idx == len(round_ticks) - 1 or idx % 5 == 0:
            my_trail.append(
                {
                    "x": float(me_data["x"]),
                    "y": float(me_data["y"]),
                    "t": round(t_val, 1),
                    "zone": zone,
                }
            )

        vis_set = set(me_data.get("visible_players", []))
        if cm.get("victim") and cm["victim"] in me_data.get("visible_bodies", []):
            saw_body_victim = True

        # Update last-seen locations and E2 task-bar observations strictly for visible players
        for other in vis_set:
            odata = p_map.get(other)
            if odata is None:
                continue
            ozone = str(odata["zone"])
            last_seen_players[other] = {
                "x": float(odata["x"]),
                "y": float(odata["y"]),
                "zone": ozone,
                "t": round(t_val, 1),
                "age_sec": round(max(0.0, t_called - t_val), 1),
            }
            doing_task = bool(odata.get("is_doing_task", False))
            if doing_task:
                if other not in active_task_obs:
                    active_task_obs[other] = {
                        "zone": ozone,
                        "t_start": t_val,
                        "bar_start": prev_bar,
                    }
            elif other in active_task_obs:
                _finalize_task_obs(other, t_val, bar_now, finished_clean=True)

        # Close observations for players who exited human_pid's line of sight
        for other in list(active_task_obs.keys()):
            if other not in vis_set:
                _finalize_task_obs(other, t_val, bar_now, finished_clean=False)

        prev_bar = bar_now

    # Close any remaining task observation at meeting call time
    for other in list(active_task_obs.keys()):
        _finalize_task_obs(other, t_called, prev_bar, finished_clean=False)

    # Sort task observations so mismatches appear first
    task_bar_observations.sort(key=lambda item: (not item["mismatch"], -item["t_end"]))

    # E1 body info: position shown only if human reported or visually saw the body
    body_pos: dict[str, float] | None = None
    if (
        (cm["caller"] == human_pid or saw_body_victim)
        and cm.get("body_x") is not None
        and cm.get("body_y") is not None
    ):
        body_pos = {"x": float(cm["body_x"]), "y": float(cm["body_y"])}

    crime_sightings = [
        dict(sg)
        for sg in eng.round_sightings.get(human_pid, [])
        if sg.get("kind") in ("SAW_KILL", "SAW_VENT")
    ]

    briefing: dict[str, Any] = {
        "round": round_num,
        "t_called": round(t_called, 1),
        "round_duration_sec": round(max(0.0, t_called - float(cm["round_start_t"])), 1),
        "rooms_visited": rooms_visited,
        "my_trail": my_trail,
        "last_seen_players": last_seen_players,
        "body_info": {
            "trigger": cm["trigger"],
            "caller": cm["caller"],
            "victim": cm["victim"],
            "body_zone": cm["body_zone"],
            "body_pos": body_pos,
            "saw_body_personally": bool(saw_body_victim or cm["caller"] == human_pid),
        },
        "task_bar_observations": task_bar_observations[:8],
        "crime_sightings": crime_sightings,
        "my_sightings": list(obs["my_recent_sightings"]),
        "lights_out_during_meeting": bool(obs.get("lights_out", False)),
    }

    # Only include Impostor self-actions when the human player IS the Impostor
    if eng.roles[human_pid] == "IMPOSTOR":
        own_events = [
            dict(ev)
            for ev in eng.events_log
            if int(ev["round"]) == round_num
            and ev.get("player") == human_pid
            and ev.get("type") in ("KILL", "VENT", "SABOTAGE_LIGHTS")
        ]
        briefing["impostor_brief"] = {
            "actions_this_round": own_events,
            "kill_cooldown_at_call": round(eng.kill_cooldown, 1),
        }

    return briefing


def create_session(
    role_pref: str = "auto",
    scenario_bias: str = "balanced",
    tag: str = "",
    seed: int | None = None,
) -> dict[str, Any]:
    """Fast-forward a bot game into Meeting 1 and assign 1 alive slot to the human."""
    role_pref_norm = role_pref.lower().strip()
    if role_pref_norm not in ("auto", "crewmate", "impostor"):
        role_pref_norm = "auto"

    bias_norm = scenario_bias.lower().strip()
    if bias_norm not in ("balanced", "standard"):
        bias_norm = "balanced"

    base_rng = random.Random(seed) if seed is not None else random.SystemRandom()
    if role_pref_norm == "auto":
        target_role = "IMPOSTOR" if base_rng.random() < 0.35 else "CREWMATE"
    else:
        target_role = "IMPOSTOR" if role_pref_norm == "impostor" else "CREWMATE"

    chosen_eng: MiniAmongUsEngine | None = None
    chosen_pid: str | None = None

    for attempt in range(MAX_SIM_ATTEMPTS):
        sim_seed = (seed + attempt) if seed is not None else base_rng.randint(1, 50_000_000)
        eng = MiniAmongUsEngine(
            seed=sim_seed,
            is_human={p: False for p in PLAYERS},
            record_ticks=True,
        )
        mems: dict[str, dict[str, Any]] = {p: {} for p in PLAYERS}
        while eng.phase == "MAP":
            inputs = {
                p: _collector_bot_input(
                    eng.get_observation(p), mems[p], eng.rng, bias_norm
                )
                for p in eng.alive_players()
            }
            eng.step(inputs, dt=DEFAULT_DT)

        if eng.phase != "MEETING_CHAT" or eng.current_meeting is None:
            continue

        alive_at_meeting = eng.current_meeting["alive_at_meeting"]
        if target_role == "IMPOSTOR":
            if eng.impostor_id not in alive_at_meeting:
                continue
            human_pid = eng.impostor_id
        else:
            crew_candidates = [p for p in alive_at_meeting if eng.roles[p] == "CREWMATE"]
            if not crew_candidates:
                continue
            crew_candidates.sort(key=lambda p: _score_crewmate_seat(eng, p), reverse=True)
            human_pid = crew_candidates[0]

        chosen_eng = eng
        chosen_pid = human_pid
        break

    if chosen_eng is None or chosen_pid is None:
        raise RuntimeError("Failed to generate a fast-forward meeting scenario")

    chosen_eng.is_human[chosen_pid] = True
    briefing = build_briefing(chosen_eng, chosen_pid)

    # Auto-play bots who speak before the human seat in speaking_order
    while chosen_eng.phase == "MEETING_CHAT":
        speaker = chosen_eng.current_speaker()
        if speaker is None or speaker == chosen_pid:
            break
        ctype, cargs = choose_bot_chat(chosen_eng.get_observation(speaker), chosen_eng.rng)
        chosen_eng.submit_chat(speaker, ctype, args=cargs, rt_ms=0)

    session_id = uuid.uuid4().hex[:12]
    sess = CollectorSession(
        session_id=session_id,
        engine=chosen_eng,
        human_pid=chosen_pid,
        tag=tag.strip()[:30],
        role_pref=role_pref_norm,
        scenario_bias=bias_norm,
        briefing=briefing,
    )
    _store_session(sess)

    return {
        "session_id": session_id,
        "human_pid": chosen_pid,
        "obs": chosen_eng.get_observation(chosen_pid),
        "briefing": briefing,
    }


def submit_collector_chat(
    session_id: str,
    chat_type: str,
    args: dict[str, Any] | None = None,
    rt_ms: float | int = 0,
) -> dict[str, Any]:
    """Submit the human speaker's Quick Chat and advance trailing bot speakers to voting."""
    sess = _get_session(session_id)
    eng = sess.engine
    if eng.phase != "MEETING_CHAT":
        raise ValueError(f"Expected MEETING_CHAT phase, got {eng.phase}")

    eng.submit_chat(sess.human_pid, chat_type, args=args or {}, rt_ms=rt_ms)

    while eng.phase == "MEETING_CHAT":
        speaker = eng.current_speaker()
        if speaker is None:
            break
        ctype, cargs = choose_bot_chat(eng.get_observation(speaker), eng.rng)
        eng.submit_chat(speaker, ctype, args=cargs, rt_ms=0)

    return {
        "ok": True,
        "session_id": session_id,
        "phase": eng.phase,
        "obs": eng.get_observation(sess.human_pid),
    }


def _append_collector_log(sess: CollectorSession, data_dir: Path) -> None:
    if sess.logged:
        return
    data_dir.mkdir(parents=True, exist_ok=True)
    record = sess.engine.to_game_log()
    record["collection_mode"] = "fast_forward_meeting"
    record["collector_player"] = sess.human_pid
    record["collector_tag"] = sess.tag

    log_path = data_dir / FAST_FORWARD_LOG_NAME
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, separators=(",", ":")) + "\n")
        f.flush()
        os.fsync(f.fileno())
    sess.logged = True


def submit_collector_vote(
    session_id: str,
    target: str,
    rt_ms: float | int = 0,
    data_dir: Path | str = "data",
) -> dict[str, Any]:
    """Submit the human vote, resolve remaining bot votes, log JSONL, and reveal ground truth."""
    sess = _get_session(session_id)
    eng = sess.engine
    if eng.phase != "MEETING_VOTE":
        raise ValueError(f"Expected MEETING_VOTE phase, got {eng.phase}")

    eng.submit_vote(sess.human_pid, target, rt_ms=rt_ms)
    while eng.phase == "MEETING_VOTE" and eng.current_meeting is not None:
        progressed = False
        for p in eng.current_meeting["alive_at_meeting"]:
            if not eng.is_human[p] and p not in eng.pending_votes:
                v_target = choose_bot_vote(eng.get_observation(p), eng.rng)
                resolved = eng.submit_vote(p, v_target, rt_ms=0)
                progressed = True
                if resolved or eng.phase != "MEETING_VOTE":
                    break
        if not progressed:
            break

    if eng.phase != "GAME_OVER":
        eng._finish_game("UNDECIDED", "COLLECTOR_SNAPSHOT")

    d_path = Path(data_dir)
    _append_collector_log(sess, d_path)
    _sessions.pop(session_id, None)

    summary = dict(eng.last_meeting_summary or {})
    my_role = eng.roles[sess.human_pid]
    voted_for_impostor = target == eng.impostor_id

    return {
        "ok": True,
        "session_id": session_id,
        "human_pid": sess.human_pid,
        "my_role": my_role,
        "actual_impostor": eng.impostor_id,
        "voted_target": target,
        "voted_for_impostor": voted_for_impostor,
        "ejected": summary.get("ejected"),
        "ejected_role": summary.get("ejected_role"),
        "vote_counts": summary.get("vote_counts", {}),
        "meeting": eng.meetings_log[-1] if eng.meetings_log else None,
        "stats": get_collector_stats(d_path),
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    games: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                games.append(json.loads(s))
    return games


def get_collector_stats(data_dir: Path | str = "data") -> dict[str, Any]:
    """Return counts and crewmate voting accuracy across fast-forward and full human games."""
    d_path = Path(data_dir)
    ff_games = _read_jsonl(d_path / FAST_FORWARD_LOG_NAME)
    full_games = _read_jsonl(d_path / "games_log.jsonl")

    ff_crew_meetings = 0
    ff_imp_meetings = 0
    ff_crew_correct_votes = 0

    for g in ff_games:
        players_meta = g.get("players", {})
        imp_id = next((p for p, info in players_meta.items() if info["role"] == "IMPOSTOR"), None)
        for m in g.get("meetings", []):
            votes = m.get("votes", {})
            for pid in m.get("alive_at_meeting", []):
                meta = players_meta.get(pid, {})
                if not meta.get("is_human"):
                    continue
                if meta.get("role") == "IMPOSTOR":
                    ff_imp_meetings += 1
                else:
                    ff_crew_meetings += 1
                    v = votes.get(pid, {})
                    if v.get("target") == imp_id:
                        ff_crew_correct_votes += 1

    full_human_meetings = 0
    for g in full_games:
        players_meta = g.get("players", {})
        for m in g.get("meetings", []):
            for pid in m.get("alive_at_meeting", []):
                if players_meta.get(pid, {}).get("is_human"):
                    full_human_meetings += 1

    ff_total = ff_crew_meetings + ff_imp_meetings
    crew_acc = (
        round((ff_crew_correct_votes / ff_crew_meetings) * 100.0, 1)
        if ff_crew_meetings > 0
        else 0.0
    )
    return {
        "fast_forward_games": len(ff_games),
        "fast_forward_human_meetings": ff_total,
        "fast_forward_crew_meetings": ff_crew_meetings,
        "fast_forward_imp_meetings": ff_imp_meetings,
        "fast_forward_crew_vote_accuracy_pct": crew_acc,
        "full_game_human_meetings": full_human_meetings,
        "total_human_meetings": ff_total + full_human_meetings,
        "csv_ready": {
            "fast_forward": (d_path / FAST_FORWARD_CSV_NAME).exists(),
            "combined_human": (d_path / COMBINED_HUMAN_CSV_NAME).exists(),
        },
    }


def export_collector_csvs(data_dir: Path | str = "data") -> dict[str, Any]:
    """Export fast-forward meeting features and combined human meeting features (23-col schema)."""
    d_path = Path(data_dir)
    d_path.mkdir(parents=True, exist_ok=True)

    ff_games = _read_jsonl(d_path / FAST_FORWARD_LOG_NAME)
    full_games = _read_jsonl(d_path / "games_log.jsonl")

    ff_rows: list[dict[str, Any]] = []
    for g in ff_games:
        ff_rows.extend(extract_meeting_rows(g))

    ff_csv = d_path / FAST_FORWARD_CSV_NAME
    with ff_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MEETING_FEATURE_COLUMNS)
        writer.writeheader()
        writer.writerows(ff_rows)

    combined_human_rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, str]] = set()
    for g in full_games + ff_games:
        for row in extract_meeting_rows(g):
            if int(row["is_human"]) != 1:
                continue
            key = (str(row["game_id"]), int(row["meeting_id"]), str(row["player_id"]))
            if key not in seen_keys:
                seen_keys.add(key)
                combined_human_rows.append(row)

    combined_csv = d_path / COMBINED_HUMAN_CSV_NAME
    with combined_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MEETING_FEATURE_COLUMNS)
        writer.writeheader()
        writer.writerows(combined_human_rows)

    return {
        "ok": True,
        "fast_forward_games": len(ff_games),
        "fast_forward_meeting_rows": len(ff_rows),
        "combined_human_meeting_rows": len(combined_human_rows),
        "files": {
            "fast_forward_csv": FAST_FORWARD_CSV_NAME,
            "combined_human_csv": COMBINED_HUMAN_CSV_NAME,
        },
    }
