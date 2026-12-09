"""Fast, deterministic synthetic dataset generator for Mini-Among Us 2D.

Simulates headless all-bot 10 Hz games via `engine.simulate_game(seed=...)` and
exports exact 23-column tables via `export_features.py` into `data/synthetic/`
with compression (`.csv.gz` for 10 Hz trajectories) to stay well below
GitHub's 100 MB per-file limit.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import gzip
import io
from itertools import repeat
import json
import os
from pathlib import Path
import statistics
import time
from typing import Any

from engine import simulate_game
from export_features import (
    KEYSTROKE_TRAJECTORY_COLUMNS,
    MEETING_FEATURE_COLUMNS,
    extract_keystroke_rows,
    extract_meeting_rows,
)

GITHUB_MAX_BYTES = 100 * 1024 * 1024  # 100 MB

MOVEMENT_MAP: dict[tuple[int, int], str] = {
    (0, 0): "IDLE",
    (0, -1): "N",
    (0, 1): "S",
    (-1, 0): "W",
    (1, 0): "E",
    (-1, -1): "NW",
    (1, -1): "NE",
    (-1, 1): "SW",
    (1, 1): "SE",
}


@dataclass
class GameSimResult:
    """Picklable per-game extraction bundle returned by multiprocessing workers."""

    seed: int
    game_id: str
    winner: str
    win_reason: str
    total_time: float
    total_ticks: int
    kills: int
    meetings: int
    body_reports: int
    emergency_meetings: int
    sabotages: int
    lights_out_ticks: int
    traj_rows: list[dict[str, Any]]
    meet_rows: list[dict[str, Any]]
    jsonl_line: str | None


def _simulate_and_extract(seed: int, include_jsonl: bool = False) -> GameSimResult:
    """Simulate one deterministic all-bot game and extract 23-col feature rows."""
    game = simulate_game(seed=seed)
    game_id = f"syn_seed_{seed:05d}"
    game["game_id"] = game_id
    game["timestamp_utc"] = "2026-01-01T00:00:00Z"

    traj_rows = extract_keystroke_rows(game)
    meet_rows = extract_meeting_rows(game)

    events = game.get("events", [])
    meetings = game.get("meetings", [])
    ticks = game.get("ticks", [])

    kills = sum(1 for e in events if e.get("type") == "KILL")
    sabotages = sum(1 for e in events if e.get("type") == "SABOTAGE_LIGHTS")
    body_reports = sum(1 for m in meetings if m.get("trigger") == "BODY_REPORT")
    emergency_meetings = sum(1 for m in meetings if m.get("trigger") == "EMERGENCY")
    lights_out_ticks = sum(1 for t in ticks if t.get("lights_out", False))

    jsonl_line = json.dumps(game, separators=(",", ":")) if include_jsonl else None

    return GameSimResult(
        seed=seed,
        game_id=game_id,
        winner=str(game["winner"]),
        win_reason=str(game["win_reason"]),
        total_time=float(game["total_time"]),
        total_ticks=int(game["total_ticks"]),
        kills=kills,
        meetings=len(meetings),
        body_reports=body_reports,
        emergency_meetings=emergency_meetings,
        sabotages=sabotages,
        lights_out_ticks=lights_out_ticks,
        traj_rows=traj_rows,
        meet_rows=meet_rows,
        jsonl_line=jsonl_line,
    )


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    s = str(val).strip()
    return s == "" or s.lower() == "nan"


def _direction_label(row: dict[str, Any]) -> str:
    dx = int(row["key_d"]) - int(row["key_a"])
    dy = int(row["key_s"]) - int(row["key_w"])
    return MOVEMENT_MAP.get((dx, dy), "OTHER")


def _human_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} B"


def _load_real_csv_info(real_dir: Path) -> dict[str, Any]:
    """Read headers and game_ids from real human CSVs without modifying them."""
    info: dict[str, Any] = {
        "real_traj_header": None,
        "real_meet_header": None,
        "real_game_ids": set(),
    }
    traj_path = real_dir / "keystroke_trajectories.csv"
    meet_path = real_dir / "meeting_features.csv"
    if traj_path.exists():
        with traj_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header:
                info["real_traj_header"] = tuple(header)
                gid_idx = header.index("game_id") if "game_id" in header else 0
                for row in reader:
                    if row:
                        info["real_game_ids"].add(row[gid_idx])
    if meet_path.exists():
        with meet_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header:
                info["real_meet_header"] = tuple(header)
                gid_idx = header.index("game_id") if "game_id" in header else 0
                for row in reader:
                    if row:
                        info["real_game_ids"].add(row[gid_idx])
    return info


def generate_dataset(
    num_games: int = 1000,
    seed_start: int = 10000,
    out_dir: str | Path = "data/synthetic",
    workers: int | None = None,
    write_jsonl: bool = False,
    write_uncompressed_traj: bool = False,
    real_data_dir: str | Path = "data",
) -> dict[str, Any]:
    """Simulate `num_games` deterministic games, export CSVs, and run diagnostics."""
    if num_games <= 0:
        raise ValueError(f"num_games must be positive, got {num_games}")

    if workers is None:
        workers = min(8, os.cpu_count() or 1)
    workers = max(1, workers)

    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    real_dir = Path(real_data_dir)
    if dst.resolve() == real_dir.resolve():
        raise ValueError(
            "out_dir must not equal real data dir (`data/`) to avoid overwriting human logs."
        )

    seeds = list(range(seed_start, seed_start + num_games))
    t0 = time.perf_counter()

    if workers > 1 and num_games > 1:
        chunk = max(1, min(25, num_games // (workers * 2) or 1))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(
                pool.map(_simulate_and_extract, seeds, repeat(write_jsonl), chunksize=chunk)
            )
    else:
        results = [_simulate_and_extract(s, write_jsonl) for s in seeds]

    sim_elapsed = time.perf_counter() - t0

    # Aggregate rows in deterministic seed order and write outputs
    traj_gz_path = dst / "keystroke_trajectories.csv.gz"
    meet_csv_path = dst / "meeting_features.csv"
    traj_raw_path = dst / "keystroke_trajectories.csv"
    jsonl_path = dst / "games_log.jsonl"

    traj_count = 0
    meet_count = 0

    # Diagnostic counters
    win_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    durations: list[float] = []
    total_ticks = 0
    total_kills = 0
    total_meetings = 0
    games_with_meetings = 0
    total_body_reports = 0
    total_emergencies = 0
    total_sabotages = 0
    total_lights_out_ticks = 0
    syn_game_ids: set[str] = set()

    traj_nan_counts: Counter[str] = Counter()
    meet_nan_counts: Counter[str] = Counter()

    role_counts: Counter[str] = Counter()
    action_counts: Counter[str] = Counter()
    dir_counts: Counter[str] = Counter()
    imp_kill_cd_gt0 = 0
    crew_kill_cd_gt0 = 0

    imp_meet_rows = 0
    crew_meet_rows = 0
    chat_type_counts: Counter[str] = Counter()
    logic_imp_travel_by_role: Counter[int] = Counter()
    logic_wit_contra_by_role: Counter[int] = Counter()
    voted_for_imp_by_role: Counter[int] = Counter()

    with (
        traj_gz_path.open("wb") as raw_gz,
        gzip.GzipFile(filename="", mode="wb", mtime=0, fileobj=raw_gz) as gz_file,
        io.TextIOWrapper(gz_file, encoding="utf-8", newline="") as gz_txt,
        meet_csv_path.open("w", encoding="utf-8", newline="") as meet_f,
    ):
        traj_writer = csv.DictWriter(gz_txt, fieldnames=KEYSTROKE_TRAJECTORY_COLUMNS)
        traj_writer.writeheader()

        meet_writer = csv.DictWriter(meet_f, fieldnames=MEETING_FEATURE_COLUMNS)
        meet_writer.writeheader()

        raw_traj_f = (
            traj_raw_path.open("w", encoding="utf-8", newline="")
            if write_uncompressed_traj
            else None
        )
        raw_traj_writer = (
            csv.DictWriter(raw_traj_f, fieldnames=KEYSTROKE_TRAJECTORY_COLUMNS)
            if raw_traj_f is not None
            else None
        )
        if raw_traj_writer is not None:
            raw_traj_writer.writeheader()

        jsonl_f = jsonl_path.open("w", encoding="utf-8") if write_jsonl else None

        try:
            for res in results:
                syn_game_ids.add(res.game_id)
                win_counts[res.winner] += 1
                reason_counts[res.win_reason] += 1
                durations.append(res.total_time)
                total_ticks += res.total_ticks
                total_kills += res.kills
                total_meetings += res.meetings
                if res.meetings > 0:
                    games_with_meetings += 1
                total_body_reports += res.body_reports
                total_emergencies += res.emergency_meetings
                total_sabotages += res.sabotages
                total_lights_out_ticks += res.lights_out_ticks

                if res.traj_rows:
                    traj_writer.writerows(res.traj_rows)
                    if raw_traj_writer is not None:
                        raw_traj_writer.writerows(res.traj_rows)
                    traj_count += len(res.traj_rows)

                for row in res.traj_rows:
                    for col in KEYSTROKE_TRAJECTORY_COLUMNS:
                        if _is_missing(row.get(col)):
                            traj_nan_counts[col] += 1
                    role = str(row["role"])
                    role_counts[role] += 1
                    action_counts[str(row["action"])] += 1
                    dir_counts[_direction_label(row)] += 1
                    if float(row["kill_cooldown"]) > 0.0:
                        if role == "IMPOSTOR":
                            imp_kill_cd_gt0 += 1
                        else:
                            crew_kill_cd_gt0 += 1

                if res.meet_rows:
                    meet_writer.writerows(res.meet_rows)
                    meet_count += len(res.meet_rows)

                for row in res.meet_rows:
                    for col in MEETING_FEATURE_COLUMNS:
                        if _is_missing(row.get(col)):
                            meet_nan_counts[col] += 1
                    is_imp = int(row["is_impostor"])
                    if is_imp == 1:
                        imp_meet_rows += 1
                    else:
                        crew_meet_rows += 1
                    chat_type_counts[str(row["chat_type"])] += 1
                    logic_imp_travel_by_role[is_imp] += int(row["logic_impossible_travel"])
                    logic_wit_contra_by_role[is_imp] += int(row["logic_witness_contradiction"])
                    voted_for_imp_by_role[is_imp] += int(row["voted_for_impostor"])

                if jsonl_f is not None and res.jsonl_line is not None:
                    jsonl_f.write(res.jsonl_line + "\n")
        finally:
            if raw_traj_f is not None:
                raw_traj_f.close()
            if jsonl_f is not None:
                jsonl_f.close()

    total_elapsed = time.perf_counter() - t0

    # Schema & overlap verification
    with gzip.open(traj_gz_path, "rt", encoding="utf-8", newline="") as f:
        written_traj_header = tuple(next(csv.reader(f)))
    with meet_csv_path.open("r", encoding="utf-8", newline="") as f:
        written_meet_header = tuple(next(csv.reader(f)))

    assert written_traj_header == KEYSTROKE_TRAJECTORY_COLUMNS, (
        f"Trajectory header mismatch: {written_traj_header}"
    )
    assert written_meet_header == MEETING_FEATURE_COLUMNS, (
        f"Meeting header mismatch: {written_meet_header}"
    )

    real_info = _load_real_csv_info(real_dir)
    if real_info["real_traj_header"] is not None:
        assert written_traj_header == real_info["real_traj_header"], (
            "Synthetic trajectory CSV header differs from real human CSV header!"
        )
    if real_info["real_meet_header"] is not None:
        assert written_meet_header == real_info["real_meet_header"], (
            "Synthetic meeting CSV header differs from real human CSV header!"
        )
    overlap_ids = sorted(syn_game_ids & real_info["real_game_ids"])
    assert not overlap_ids, f"Game ID overlap with real data: {overlap_ids}"

    # File sizes & GitHub 100 MB limit check
    output_files: list[dict[str, Any]] = []
    for p in sorted(dst.iterdir()):
        if p.is_file() and p.name != "dataset_summary.json":
            sz = p.stat().st_size
            output_files.append(
                {
                    "name": p.name,
                    "bytes": sz,
                    "human_size": _human_size(sz),
                    "under_100mb": sz < GITHUB_MAX_BYTES,
                }
            )

    crew_wins = win_counts.get("CREWMATES", 0)
    imp_wins = win_counts.get("IMPOSTOR", 0)

    summary: dict[str, Any] = {
        "config": {
            "num_games": num_games,
            "seed_start": seed_start,
            "seed_end": seed_start + num_games - 1,
            "workers": workers,
            "out_dir": str(dst),
        },
        "throughput": {
            "sim_elapsed_sec": round(sim_elapsed, 3),
            "total_elapsed_sec": round(total_elapsed, 3),
            "games_per_sec": round(num_games / max(total_elapsed, 1e-9), 2),
        },
        "outcomes": {
            "crewmate_wins": crew_wins,
            "crewmate_win_rate": round(crew_wins / num_games, 4),
            "impostor_wins": imp_wins,
            "impostor_win_rate": round(imp_wins / num_games, 4),
            "win_reasons": dict(reason_counts),
        },
        "pacing": {
            "avg_duration_sec": round(statistics.mean(durations), 2),
            "median_duration_sec": round(statistics.median(durations), 2),
            "min_duration_sec": round(min(durations), 2),
            "max_duration_sec": round(max(durations), 2),
            "total_ticks": total_ticks,
            "total_kills": total_kills,
            "avg_kills_per_game": round(total_kills / num_games, 3),
            "total_meetings": total_meetings,
            "avg_meetings_per_game": round(total_meetings / num_games, 3),
            "games_with_meetings": games_with_meetings,
            "games_with_meetings_pct": round(100.0 * games_with_meetings / num_games, 2),
            "body_reports": total_body_reports,
            "emergency_meetings": total_emergencies,
            "sabotages": total_sabotages,
            "lights_out_tick_pct": round(
                100.0 * total_lights_out_ticks / max(total_ticks, 1), 2
            ),
        },
        "schemas_and_sizes": {
            "trajectory_rows": traj_count,
            "trajectory_cols": len(written_traj_header),
            "meeting_rows": meet_count,
            "meeting_cols": len(written_meet_header),
            "matches_real_csv_headers": (
                real_info["real_traj_header"] == written_traj_header
                and real_info["real_meet_header"] == written_meet_header
            ),
            "real_game_id_overlap": len(overlap_ids),
            "files": output_files,
        },
        "class_balance": {
            "meeting_impostor_rows": imp_meet_rows,
            "meeting_crewmate_rows": crew_meet_rows,
            "meeting_impostor_rate": round(imp_meet_rows / max(meet_count, 1), 4),
            "meeting_chat_types": dict(chat_type_counts),
            "logic_impossible_travel_rate_imp": round(
                logic_imp_travel_by_role[1] / max(imp_meet_rows, 1), 4
            ),
            "logic_impossible_travel_rate_crew": round(
                logic_imp_travel_by_role[0] / max(crew_meet_rows, 1), 4
            ),
            "logic_witness_contradiction_rate_imp": round(
                logic_wit_contra_by_role[1] / max(imp_meet_rows, 1), 4
            ),
            "logic_witness_contradiction_rate_crew": round(
                logic_wit_contra_by_role[0] / max(crew_meet_rows, 1), 4
            ),
            "traj_roles": dict(role_counts),
            "traj_actions": dict(action_counts),
            "traj_directions": dict(dir_counts),
        },
        "nan_and_leakage_checks": {
            "traj_nan_counts": {k: v for k, v in traj_nan_counts.items() if v > 0},
            "meet_nan_counts": {k: v for k, v in meet_nan_counts.items() if v > 0},
            "voted_for_impostor_rate_imp": round(
                voted_for_imp_by_role[1] / max(imp_meet_rows, 1), 4
            ),
            "voted_for_impostor_rate_crew": round(
                voted_for_imp_by_role[0] / max(crew_meet_rows, 1), 4
            ),
            "kill_cooldown_gt0_impostor_ticks": imp_kill_cd_gt0,
            "kill_cooldown_gt0_crewmate_ticks": crew_kill_cd_gt0,
        },
    }

    summary_path = dst / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    _print_diagnostics(summary)
    return summary


def _print_diagnostics(s: dict[str, Any]) -> None:
    cfg = s["config"]
    tp = s["throughput"]
    out = s["outcomes"]
    pac = s["pacing"]
    sc = s["schemas_and_sizes"]
    cb = s["class_balance"]
    nl = s["nan_and_leakage_checks"]

    print("=" * 72)
    print("  Mini-Among Us 2D — Synthetic Bot Dataset Diagnostics")
    print("=" * 72)
    print(
        f"Games simulated : {cfg['num_games']} (seeds {cfg['seed_start']}..{cfg['seed_end']}, "
        f"workers={cfg['workers']})"
    )
    print(
        f"Throughput      : {tp['total_elapsed_sec']:.2f}s total "
        f"({tp['games_per_sec']:.1f} games/s; sim={tp['sim_elapsed_sec']:.2f}s)"
    )
    print("-" * 72)
    print(
        f"Win Rates       : CREWMATES {out['crewmate_wins']} ({out['crewmate_win_rate']*100:.1f}%) | "
        f"IMPOSTOR {out['impostor_wins']} ({out['impostor_win_rate']*100:.1f}%)"
    )
    print(f"Win Reasons     : {out['win_reasons']}")
    print(
        f"Duration (sec)  : avg={pac['avg_duration_sec']:.2f}s | median={pac['median_duration_sec']:.2f}s | "
        f"min={pac['min_duration_sec']:.1f}s | max={pac['max_duration_sec']:.1f}s"
    )
    print(
        f"Kills & Sabotage: {pac['total_kills']} kills ({pac['avg_kills_per_game']:.2f}/game) | "
        f"{pac['sabotages']} Lights Out ({pac['lights_out_tick_pct']:.1f}% of ticks)"
    )
    print(
        f"Meetings        : {pac['total_meetings']} meetings ({pac['avg_meetings_per_game']:.2f}/game) | "
        f"{pac['games_with_meetings']}/{cfg['num_games']} games >=1 meeting ({pac['games_with_meetings_pct']:.1f}%) | "
        f"BODY_REPORT={pac['body_reports']}, EMERGENCY={pac['emergency_meetings']}"
    )
    print("-" * 72)
    print(
        f"Trajectory CSV  : {sc['trajectory_rows']:,} rows x {sc['trajectory_cols']} cols"
    )
    print(
        f"Meeting CSV     : {sc['meeting_rows']:,} rows x {sc['meeting_cols']} cols"
    )
    print(
        f"Schema Check    : matches_real_csv_headers={sc['matches_real_csv_headers']} | "
        f"real_game_id_overlap={sc['real_game_id_overlap']}"
    )
    print("Output Files    :")
    for f in sc["files"]:
        limit_tag = "OK (<100MB)" if f["under_100mb"] else "OVER 100MB!"
        print(f"  - {f['name']:32s} {f['human_size']:>10s} [{limit_tag}]")
    print("-" * 72)
    print(
        f"Meeting Balance : is_impostor=1: {cb['meeting_impostor_rows']} "
        f"({cb['meeting_impostor_rate']*100:.1f}%) | is_impostor=0: {cb['meeting_crewmate_rows']}"
    )
    print(f"Chat Types      : {cb['meeting_chat_types']}")
    print(
        f"Logic Flags     : impossible_travel (IMP={cb['logic_impossible_travel_rate_imp']*100:.1f}%, "
        f"CREW={cb['logic_impossible_travel_rate_crew']*100:.1f}%) | "
        f"witness_contradiction (IMP={cb['logic_witness_contradiction_rate_imp']*100:.1f}%, "
        f"CREW={cb['logic_witness_contradiction_rate_crew']*100:.1f}%)"
    )
    print(f"Traj Roles      : {cb['traj_roles']}")
    print(f"Traj Actions    : {cb['traj_actions']}")
    print(f"Traj Directions : {cb['traj_directions']}")
    print("-" * 72)
    print(f"Traj NaN Counts : {nl['traj_nan_counts'] or 'None (0 NaNs)'}")
    print(f"Meet NaN Counts : {nl['meet_nan_counts'] or 'None (0 NaNs)'}")
    print("Leakage Audit   :")
    print(
        f"  [ALERT] meeting.voted_for_impostor: rate=1 is {nl['voted_for_impostor_rate_imp']*100:.1f}% for IMP vs "
        f"{nl['voted_for_impostor_rate_crew']*100:.1f}% for CREW -> EXCLUDE from Impostor detection!"
    )
    print(
        f"  [NOTE]  traj.kill_cooldown > 0: IMP ticks={nl['kill_cooldown_gt0_impostor_ticks']:,}, "
        f"CREW ticks={nl['kill_cooldown_gt0_crewmate_ticks']} -> role-conditioned BC feature only."
    )
    print(
        "  [NOTE]  traj.dist_to_nearest_player & meeting movement stats -> omniscient (separate from partial-obs)."
    )
    print(
        "  [NOTE]  traj.(vx, vy) reflects same-tick keys -> causal BC must predict tick t+1 from tick t."
    )
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate headless bot games and export synthetic CSVs for Colab."
    )
    parser.add_argument("--num-games", type=int, default=1000, help="Number of games (default: 1000)")
    parser.add_argument("--seed-start", type=int, default=10000, help="First RNG seed (default: 10000)")
    parser.add_argument("--out-dir", default="data/synthetic", help="Output directory (default: data/synthetic)")
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Parallel worker processes (default: min(8, cpu_count))",
    )
    parser.add_argument(
        "--write-jsonl",
        action="store_true",
        help="Also write raw games_log.jsonl inside out-dir (gitignored)",
    )
    parser.add_argument(
        "--write-uncompressed-traj",
        action="store_true",
        help="Also write uncompressed keystroke_trajectories.csv inside out-dir (gitignored)",
    )
    args = parser.parse_args()

    generate_dataset(
        num_games=args.num_games,
        seed_start=args.seed_start,
        out_dir=args.out_dir,
        workers=args.workers,
        write_jsonl=args.write_jsonl,
        write_uncompressed_traj=args.write_uncompressed_traj,
    )


if __name__ == "__main__":
    main()
