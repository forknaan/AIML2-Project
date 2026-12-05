"""Verification suite for Fast-Forward Meeting Collector mode."""

from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path
import tempfile

import httpx

import collector
from export_features import MEETING_FEATURE_COLUMNS
import server


def test_role_generation_and_partial_observability() -> None:
    """Verify crewmate/impostor/auto generation and strict partial-observability isolation."""
    collector.clear_sessions()

    # Forced Crewmate checks across several seeds
    for idx in range(5):
        payload = collector.create_session(role_pref="crewmate", scenario_bias="balanced", seed=500 + idx * 17)
        sid = payload["session_id"]
        pid = payload["human_pid"]
        obs = payload["obs"]
        brief = payload["briefing"]

        assert obs["my_role"] == "CREWMATE"
        assert "vents" not in obs["map_geometry"]
        assert "impostor_brief" not in brief
        serialized = json.dumps({"obs": obs, "briefing": brief})
        assert "IMPOSTOR" not in serialized

        # Verify seen players & body position match strict engine visibility ticks
        sess = collector._get_session(sid)
        round_num = brief["round"]
        seen_by_human: set[str] = set()
        saw_body = False
        cm = sess.engine.current_meeting
        assert cm is not None
        victim = cm.get("victim")
        for tk in sess.engine.ticks_log:
            if tk["round"] != round_num:
                continue
            me = tk["players"].get(pid)
            if not me:
                continue
            seen_by_human.update(me.get("visible_players", []))
            if victim and victim in me.get("visible_bodies", []):
                saw_body = True

        for other in brief["last_seen_players"]:
            assert other in seen_by_human
        for t_obs in brief["task_bar_observations"]:
            assert t_obs["player"] in seen_by_human
        if cm["caller"] != pid and not saw_body:
            assert brief["body_info"]["body_pos"] is None

    # Forced Impostor checks
    imp_payload = collector.create_session(role_pref="impostor", scenario_bias="balanced", seed=900)
    assert imp_payload["obs"]["my_role"] == "IMPOSTOR"
    assert "vents" in imp_payload["obs"]["map_geometry"]
    assert "impostor_brief" in imp_payload["briefing"]

    # Auto mode check
    auto_payload = collector.create_session(role_pref="auto", scenario_bias="standard", seed=1200)
    assert auto_payload["obs"]["my_role"] in ("CREWMATE", "IMPOSTOR")
    collector.clear_sessions()


async def _check_collector_api_async() -> None:
    """Exercise the complete FastAPI collector flow and verify 23-column CSV outputs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        server.reset_server_state(custom_data_dir=tmp)

        # Confirm games_log.jsonl stays completely untouched
        sentinel_log = tmp / "games_log.jsonl"
        sentinel_log.write_text("", encoding="utf-8")

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.app),
            base_url="http://test",
        ) as client:
            r_page = await client.get("/collector")
            assert r_page.status_code == 200
            assert "Fast-Forward Meeting Collector" in r_page.text

            r_lobby = await client.get("/")
            assert r_lobby.status_code == 200
            assert "/collector" in r_lobby.text

            # Collect 2 scenarios (1 Crewmate, 1 Impostor)
            for idx, role_pref in enumerate(("crewmate", "impostor")):
                r_new = await client.post(
                    "/api/collector/new",
                    json={"role_pref": role_pref, "scenario_bias": "balanced", "tag": "pytest", "seed": 2000 + idx * 10},
                )
                assert r_new.status_code == 200
                new_data = r_new.json()
                sid = new_data["session_id"]
                human_pid = new_data["human_pid"]
                obs = new_data["obs"]
                assert obs["phase"] == "MEETING_CHAT"
                assert obs["meeting"]["current_speaker"] == human_pid

                # Human submits statement with measured chat_rt_ms
                windows = obs["meeting"]["time_windows"]
                r_chat = await client.post(
                    "/api/collector/chat",
                    json={
                        "session_id": sid,
                        "type": "CLAIM_LOC",
                        "args": {"room": "Cafeteria", "time_window": windows[-1]},
                        "rt_ms": 1420 + idx * 100,
                    },
                )
                assert r_chat.status_code == 200
                assert r_chat.json()["phase"] == "MEETING_VOTE"

                # Human submits vote with measured vote_rt_ms
                r_vote = await client.post(
                    "/api/collector/vote",
                    json={"session_id": sid, "target": "SKIP", "rt_ms": 980 + idx * 50},
                )
                assert r_vote.status_code == 200
                vote_data = r_vote.json()
                assert vote_data["ok"] is True
                assert vote_data["stats"]["fast_forward_games"] == idx + 1
                assert vote_data["stats"]["fast_forward_human_meetings"] == idx + 1

            # Export collector CSVs & verify download endpoint
            r_exp = await client.post("/api/collector/export")
            assert r_exp.status_code == 200
            exp_data = r_exp.json()
            assert exp_data["fast_forward_games"] == 2
            assert exp_data["combined_human_meeting_rows"] == 2

            r_dl = await client.get("/api/download/fast_forward_meeting_features.csv")
            assert r_dl.status_code == 200

            ff_rows = list(csv.DictReader(r_dl.text.splitlines()))
            assert tuple(ff_rows[0].keys()) == MEETING_FEATURE_COLUMNS
            human_rows = [r for r in ff_rows if int(r["is_human"]) == 1]
            bot_rows = [r for r in ff_rows if int(r["is_human"]) == 0]
            assert len(human_rows) == 2
            assert len(bot_rows) > 0
            assert all(float(r["chat_rt_ms"]) > 0 and float(r["vote_rt_ms"]) > 0 for r in human_rows)
            assert all(r["chat_rt_ms"] == "NaN" and r["vote_rt_ms"] == "NaN" for r in bot_rows)

            r_comb = await client.get("/api/download/human_meeting_features_combined.csv")
            assert r_comb.status_code == 200
            comb_rows = list(csv.DictReader(r_comb.text.splitlines()))
            assert tuple(comb_rows[0].keys()) == MEETING_FEATURE_COLUMNS
            assert len(comb_rows) == 2
            assert all(int(r["is_human"]) == 1 for r in comb_rows)

            # Real games_log.jsonl must remain untouched
            assert sentinel_log.read_text(encoding="utf-8") == ""

        server.reset_server_state(custom_data_dir=server.DEFAULT_DATA_DIR)


def main() -> None:
    test_role_generation_and_partial_observability()
    print("[PASS] Fast-forward collector generation & strict partial-observability verified.")
    asyncio.run(_check_collector_api_async())
    print("[PASS] Collector FastAPI flow, RT logging, and 23-col CSV exports verified.")


if __name__ == "__main__":
    main()
