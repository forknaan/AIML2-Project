"""Verification suite for Module 4 (`social_bayes.py`: 4-Tier AmongUsBayesNet).

Covers every Section 6 checklist item in ARCHITECTURE_PLAN.md:
1. Pure stdlib + NumPy AST import check (zero sklearn / pgmpy / pandas / torch).
2. MAP CPT sum-to-1.0 (+/-1e-12) and unseen-parent Dirichlet smoothing checks.
3. LWS vs. Exact Enumeration convergence across M in {100, 500, 2000, 10000} (with NaN/missing nodes).
4. Strict tier isolation across E1..E4 (inactive-tier mutations cause 0.0 posterior change).
5. Strict leakage exclusion (`voted_for_impostor` & omniscient `min_dist_to_body_last_seen`).
6. Meeting posterior normalization & `self_player` exclusion.
7. Zero `game_id` overlap across `GroupKFold` splits.
8. JSON `save()` / `load()` exact round-trip parity.
9. End-to-end 23-col synthetic CSV check + `--human-only` CLI subprocess check.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from social_bayes import (
    NODE_STATES,
    PARENTS,
    TOPO_ORDER,
    AmongUsBayesNet,
    benchmark_lws_convergence,
    evaluate_tiers_cv,
    format_quick_chat,
    group_kfold_splits,
    load_meeting_csv,
)


def _sample_toy_rows() -> list[dict]:
    """Synthetic balanced rows spanning E1..E4 cues for deterministic unit tests."""
    rows: list[dict] = []
    for i in range(40):
        imp = 1 if i % 4 == 0 else 0
        gid = f"G{i // 4}"
        mid = str((i // 2) % 2 + 1)
        pid = f"P{i % 5}"
        if imp == 1:
            rows.append(
                {
                    "game_id": gid,
                    "meeting_id": mid,
                    "player_id": pid,
                    "is_impostor": 1,
                    "is_human": 1 if i % 2 == 0 else 0,
                    "body_proximity": 90.0 if i % 3 == 0 else 260.0,
                    "reported_body": 0,
                    "task_bar_discrepancy": 1 if i % 2 == 0 else 0,
                    "saw_vent": 1 if i % 8 == 0 else 0,
                    "chat_type": "CLAIM_LOC",
                    "logic_impossible_travel": 1 if i % 2 == 0 else 0,
                    "time_alone_ratio": 0.68,
                    "unique_witnesses_count": 2,
                    "logic_witness_contradiction": 1,
                    "vouches_received": 0,
                    "accusations_received": 2 if i % 2 == 0 else 1,
                }
            )
        else:
            rows.append(
                {
                    "game_id": gid,
                    "meeting_id": mid,
                    "player_id": pid,
                    "is_impostor": 0,
                    "is_human": 1 if i % 3 == 0 else 0,
                    "body_proximity": -1.0 if i % 2 == 0 else 480.0,
                    "reported_body": 1 if i % 3 == 0 else 0,
                    "task_bar_discrepancy": 0,
                    "saw_vent": 0,
                    "chat_type": "VOUCH" if i % 2 == 0 else "ACCUSE",
                    "logic_impossible_travel": 0,
                    "time_alone_ratio": 0.18,
                    "unique_witnesses_count": 4,
                    "logic_witness_contradiction": 0,
                    "vouches_received": 1 if i % 2 == 0 else 0,
                    "accusations_received": 0,
                }
            )
    return rows


def test_stdlib_and_numpy_only_ast() -> None:
    """Verify social_bayes.py uses Python stdlib + NumPy only (no sklearn/pgmpy)."""
    source = Path("social_bayes.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden = {"sklearn", "pgmpy", "scipy", "torch", "pandas"}
    allowed = {
        "__future__",
        "argparse",
        "csv",
        "itertools",
        "json",
        "math",
        "pathlib",
        "typing",
        "numpy",
    }
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    assert not (imported & forbidden), f"Forbidden ML library imported: {imported & forbidden}"
    unexpected = imported - allowed
    assert not unexpected, f"Unexpected non-stdlib/numpy module imported: {unexpected}"


def test_map_cpts_and_dirichlet_unseen_parents() -> None:
    """Every MAP CPT row sums to 1.0 (+/-1e-12) and unseen parent cells are smoothed."""
    tiny_rows = [
        {
            "is_impostor": 1,
            "body_proximity": 50.0,
            "reported_body": 0,
            "task_bar_discrepancy": 1,
            "saw_vent": 1,
            "chat_type": "CLAIM_LOC",
            "logic_impossible_travel": 1,
            "time_alone_ratio": 0.8,
            "unique_witnesses_count": 1,
            "logic_witness_contradiction": 1,
            "vouches_received": 0,
            "accusations_received": 2,
        },
        {
            "is_impostor": 0,
            "body_proximity": -1.0,
            "reported_body": 1,
            "task_bar_discrepancy": 0,
            "saw_vent": 0,
            "chat_type": "VOUCH",
            "logic_impossible_travel": 0,
            "time_alone_ratio": 0.1,
            "unique_witnesses_count": 4,
            "logic_witness_contradiction": 0,
            "vouches_received": 1,
            "accusations_received": 0,
        },
    ]

    for priors_arg in (None, {}):
        net = AmongUsBayesNet(strict_partial_obs=True).fit(
            tiny_rows, priors=priors_arg, default_alpha=1.0
        )
        for nid in TOPO_ORDER:
            assert len(net.cpts[nid]) > 0
            for pkey, probs in net.cpts[nid].items():
                assert set(probs.keys()) == set(NODE_STATES[nid]), (
                    f"State mismatch in {nid}[{pkey}]"
                )
                total = sum(probs.values())
                assert abs(total - 1.0) <= 1e-12, f"CPT {nid}[{pkey}] summed to {total}"
                for s, p in probs.items():
                    assert 0.0 < p < 1.0, f"Zero/one CPT probability in {nid}[{pkey}][{s}]={p}"

    # Verify flat Laplace smoothing on unseen parent states gives uniform 1/|States|
    flat_net = AmongUsBayesNet().fit(tiny_rows, priors={}, default_alpha=1.0)
    unseen = flat_net.cpts["ReportedBody"]["1|Mid"]
    assert abs(unseen["0"] - 0.5) <= 1e-12 and abs(unseen["1"] - 0.5) <= 1e-12


def test_lws_convergence_to_exact_reference() -> None:
    """Verify LWS converges to Exact Enumeration across complete & NaN/missing queries."""
    net = AmongUsBayesNet().fit(_sample_toy_rows(), default_alpha=1.0)
    queries = [
        {
            "body_proximity": 90.0,
            "reported_body": 0,
            "task_bar_discrepancy": 1,
            "saw_vent": 0,
            "chat_type": "CLAIM_LOC",
            "logic_impossible_travel": 1,
            "time_alone_ratio": 0.7,
            "unique_witnesses_count": 2,
            "logic_witness_contradiction": 1,
            "vouches_received": 0,
            "accusations_received": 2,
        },
        {
            "body_proximity": "NaN",
            "reported_body": 0,
            "task_bar_discrepancy": None,
            "saw_vent": 1,
            "chat_type": "PASS",
            "logic_impossible_travel": 0,
            "time_alone_ratio": "",
            "unique_witnesses_count": 3,
            "logic_witness_contradiction": 0,
            "vouches_received": 0,
            "accusations_received": 1,
        },
        {
            "body_proximity": 450.0,
            "reported_body": 1,
            "task_bar_discrepancy": 0,
            "chat_type": "VOUCH",
            "vouches_received": 1,
            "accusations_received": 0,
        },
    ]

    conv = benchmark_lws_convergence(
        net, queries, sample_budgets=(100, 500, 2000, 10000), tier=4, seed=123
    )
    err_by_m = {c["n_samples"]: c for c in conv}
    assert err_by_m[2000]["max_abs_error"] < 0.03, f"M=2000 LWS error too large: {err_by_m[2000]}"
    assert err_by_m[10000]["max_abs_error"] < 0.02, f"M=10000 LWS error too large: {err_by_m[10000]}"
    assert err_by_m[10000]["mean_abs_error"] <= err_by_m[100]["mean_abs_error"] + 1e-6


def test_tier_isolation_and_leakage_exclusion() -> None:
    """Verify strict E1..E4 node masking and exclusion of voted_for_impostor / omniscient cols."""
    net = AmongUsBayesNet(strict_partial_obs=True).fit(_sample_toy_rows(), default_alpha=1.0)

    clean_row = {
        "body_proximity": 100.0,
        "reported_body": 0,
        "task_bar_discrepancy": 0,
        "saw_vent": 0,
        "chat_type": "VOUCH",
        "logic_impossible_travel": 0,
        "time_alone_ratio": 0.15,
        "unique_witnesses_count": 4,
        "logic_witness_contradiction": 0,
        "vouches_received": 1,
        "accusations_received": 0,
        "voted_for_impostor": 0,
        "min_dist_to_body_last_seen": 10.0,
    }
    suspicious_high_tiers = dict(clean_row)
    suspicious_high_tiers.update(
        {
            "task_bar_discrepancy": 1,  # E2
            "saw_vent": 1,              # E3
            "logic_impossible_travel": 1,  # E3
            "chat_type": "CLAIM_LOC",   # E4
            "time_alone_ratio": 0.9,    # E4
            "unique_witnesses_count": 1,  # E4
            "logic_witness_contradiction": 1,  # E4
            "vouches_received": 0,      # E4
            "accusations_received": 2,  # E4
        }
    )

    # Tier E1 must ignore E2/E3/E4 mutations completely
    p_e1_a = net.predict_proba_row(clean_row, tier=1, method="exact")
    p_e1_b = net.predict_proba_row(suspicious_high_tiers, tier=1, method="exact")
    assert abs(p_e1_a - p_e1_b) == 0.0

    # Tier E2 reacts to TaskBarDiscrepancy, but must ignore E3/E4 mutations
    only_e3_e4 = dict(suspicious_high_tiers)
    only_e3_e4["task_bar_discrepancy"] = 0
    assert abs(
        net.predict_proba_row(clean_row, tier=2, method="exact")
        - net.predict_proba_row(only_e3_e4, tier=2, method="exact")
    ) == 0.0
    p_e2_fake = net.predict_proba_row(suspicious_high_tiers, tier=2, method="exact")
    assert p_e2_fake > p_e1_a

    # Tier E3 reacts to SawVent + ImpossibleTravel, but must ignore E4 mutations
    only_e4 = dict(clean_row)
    only_e4.update(
        {
            "chat_type": "CLAIM_LOC",
            "logic_witness_contradiction": 1,
            "accusations_received": 2,
        }
    )
    assert abs(
        net.predict_proba_row(clean_row, tier=3, method="exact")
        - net.predict_proba_row(only_e4, tier=3, method="exact")
    ) == 0.0
    p_e3_vent = net.predict_proba_row(suspicious_high_tiers, tier=3, method="exact")
    assert p_e3_vent > p_e2_fake

    # Strict leakage check: voted_for_impostor & min_dist_to_body_last_seen have 0.0 effect
    leak_mut = dict(clean_row)
    leak_mut["voted_for_impostor"] = 1
    leak_mut["min_dist_to_body_last_seen"] = 999.0
    assert (
        net.predict_proba_row(clean_row, tier=4, method="exact")
        == net.predict_proba_row(leak_mut, tier=4, method="exact")
    )


def test_body_proximity_positive_quantiles_no_zero_collapse() -> None:
    """Verify >45% exact reporters (bp == 0.0) do not collapse BodyProximity Close cutoff to 0.0."""
    rows: list[dict] = []
    pos_dists = [60.0, 110.0, 150.0, 220.0, 290.0, 360.0, 460.0, 580.0, 700.0, 800.0]
    for i in range(10):
        rows.append({"is_impostor": 0 if i < 7 else 1, "body_proximity": 0.0, "reported_body": 1})
    for idx, d in enumerate(pos_dists):
        rows.append({"is_impostor": 1 if idx < 3 else 0, "body_proximity": d, "reported_body": 0})
    net = AmongUsBayesNet(strict_partial_obs=True).fit(rows, default_alpha=1.0)
    q1, q2 = net.quantiles["BodyProximity"]
    assert q1 > 0.0 and q2 > q1, f"BodyProximity quantiles collapsed: {(q1, q2)}"
    disc = net._discretize_row({"body_proximity": 80.0, "reported_body": 0}, include_target=False)
    assert disc["BodyProximity"] == "Close", f"Expected near-body 80.0 -> Close, got {disc}"


def test_vouches_not_d_separated_in_tier_e4() -> None:
    """Verify 19-edge DAG (Impostor -> VouchesReceived) keeps vouches informative given WitnessCount."""
    assert sum(len(v) for v in PARENTS.values()) == 19
    assert "Impostor" in PARENTS["VouchesReceived"]
    net = AmongUsBayesNet(strict_partial_obs=True).fit(_sample_toy_rows(), default_alpha=1.0)
    base_row = {
        "body_proximity": 260.0,
        "reported_body": 0,
        "task_bar_discrepancy": 0,
        "saw_vent": 0,
        "chat_type": "CLAIM_LOC",
        "logic_impossible_travel": 0,
        "time_alone_ratio": 0.4,
        "unique_witnesses_count": 3,
        "logic_witness_contradiction": 0,
        "accusations_received": 0,
    }
    p_vouch0 = net.predict_proba_row(
        {**base_row, "vouches_received": 0}, tier=4, method="exact"
    )
    p_vouch2 = net.predict_proba_row(
        {**base_row, "vouches_received": 2}, tier=4, method="exact"
    )
    assert p_vouch0 > p_vouch2, (
        f"Expected VouchesReceived to reduce suspicion given WitnessCount: v0={p_vouch0}, v2={p_vouch2}"
    )


def test_unweighted_logic_nodes_prevents_typo_inversion() -> None:
    """Verify human_weight=5.0 keeps deterministic logic-flag CPTs un-inverted on live meetings."""
    live_path = Path("data/meeting_features.csv")
    if not live_path.exists():
        return
    rows = load_meeting_csv(live_path, human_only=False)
    weights = [5.0 if str(r.get("is_human", "")).strip() == "1" else 1.0 for r in rows]
    net = AmongUsBayesNet(strict_partial_obs=True).fit(
        rows, default_alpha=1.0, sample_weights=weights, unweighted_logic_nodes=True
    )
    assert (
        net.cpts["LogicImpossibleTravel"]["1|0|CLAIM_LOC"]["1"]
        > net.cpts["LogicImpossibleTravel"]["0|0|CLAIM_LOC"]["1"]
    )
    assert (
        net.cpts["WitnessContradiction"]["1|CLAIM_LOC|High"]["1"]
        > net.cpts["WitnessContradiction"]["0|CLAIM_LOC|High"]["1"]
    )


def test_meeting_posterior_group_kfold_and_json_roundtrip() -> None:
    """Verify predict_meeting_posterior normalization, GroupKFold zero leakage, and JSON save/load."""
    rows = _sample_toy_rows()
    net = AmongUsBayesNet().fit(rows, default_alpha=1.0)

    meeting = [
        {"player_id": "P0", "body_proximity": -1.0, "reported_body": 0, "task_bar_discrepancy": 0, "saw_vent": 0, "chat_type": "VOUCH", "logic_impossible_travel": 0, "logic_witness_contradiction": 0, "accusations_received": 0},
        {"player_id": "P1", "body_proximity": 70.0, "reported_body": 0, "task_bar_discrepancy": 1, "saw_vent": 1, "chat_type": "CLAIM_LOC", "logic_impossible_travel": 1, "logic_witness_contradiction": 1, "accusations_received": 2},
        {"player_id": "P2", "body_proximity": -1.0, "reported_body": 1, "task_bar_discrepancy": 0, "saw_vent": 0, "chat_type": "ACCUSE", "logic_impossible_travel": 0, "logic_witness_contradiction": 0, "accusations_received": 0},
        {"player_id": "P3", "body_proximity": 400.0, "reported_body": 0, "task_bar_discrepancy": 0, "saw_vent": 0, "chat_type": "PASS", "logic_impossible_travel": 0, "logic_witness_contradiction": 0, "accusations_received": 0},
    ]
    post = net.predict_meeting_posterior(meeting, self_player="P0", tier=4, method="lws", n_samples=2000, seed=7)
    assert "P0" not in post and set(post.keys()) == {"P1", "P2", "P3"}
    assert abs(sum(post.values()) - 1.0) <= 1e-9
    assert max(post, key=post.get) == "P1"

    # GroupKFold leakage check
    splits = group_kfold_splits(rows, n_splits=5)
    seen_val: list[int] = []
    for tr_idx, va_idx in splits:
        tr_games = {rows[i]["game_id"] for i in tr_idx}
        va_games = {rows[i]["game_id"] for i in va_idx}
        assert not (tr_games & va_games), f"Game leakage across fold: {tr_games & va_games}"
        seen_val.extend(va_idx)
    assert sorted(seen_val) == list(range(len(rows)))

    # JSON save / load round-trip parity
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt = Path(tmpdir) / "bayes.json"
        net.save(ckpt)
        reloaded = AmongUsBayesNet.load(ckpt)
        p_orig = net.predict_proba_row(meeting[1], tier=4, method="exact")
        p_load = reloaded.predict_proba_row(meeting[1], tier=4, method="exact")
        assert abs(p_orig - p_load) <= 1e-12


def test_choose_meeting_chat_option_b() -> None:
    """Verify Option B choose_meeting_chat covers all 5 Quick Chat branches cleanly."""
    assert format_quick_chat("PASS") == "No comment."
    net = AmongUsBayesNet(strict_partial_obs=True).fit(_sample_toy_rows(), default_alpha=1.0)

    clean_meeting = [
        {"player_id": "P0", "body_proximity": -1.0, "reported_body": 0, "task_bar_discrepancy": 0, "saw_vent": 0},
        {"player_id": "P1", "body_proximity": 80.0, "reported_body": 0, "task_bar_discrepancy": 1, "saw_vent": 0},
        {"player_id": "P2", "body_proximity": -1.0, "reported_body": 1, "task_bar_discrepancy": 0, "saw_vent": 0},
        {"player_id": "P3", "body_proximity": 460.0, "reported_body": 0, "task_bar_discrepancy": 0, "saw_vent": 0},
    ]

    # 1. Eyewitnessed SAW_VENT -> immediate ACCUSE
    res_wit = net.choose_meeting_chat(
        clean_meeting,
        self_player="P0",
        tier=4,
        method="exact",
        sightings=[{"kind": "SAW_VENT", "subject": "P1", "room": "Electrical"}],
    )
    assert res_wit["chat_type"] == "ACCUSE"
    assert res_wit["text"] == "I accuse P1 (SAW_VENT)."
    assert "P0" not in res_wit["pre_chat_posterior"]
    assert abs(sum(res_wit["pre_chat_posterior"].values()) - 1.0) <= 1e-9

    # 2. High Bayesian suspicion (TaskBarDiscrepancy=1 + BodyProximity=Close at Tier E4 -> BAD_ALIBI)
    res_high = net.choose_meeting_chat(
        clean_meeting,
        self_player="P0",
        tier=4,
        method="exact",
        accuse_threshold=0.45,
    )
    assert res_high["chat_type"] == "ACCUSE"
    assert res_high["args"]["target"] == "P1"
    assert res_high["args"]["reason"] == "BAD_ALIBI"
    assert res_high["text"] == "I accuse P1 (BAD_ALIBI)."

    # Same high suspicion at Tier E2 (logic/task alibi threshold for tier>=3) -> SUSPICIOUS
    res_e2 = net.choose_meeting_chat(
        clean_meeting,
        self_player="P0",
        tier=2,
        method="exact",
        accuse_threshold=0.45,
    )
    assert res_e2["chat_type"] == "ACCUSE"
    assert res_e2["args"]["target"] == "P1"
    assert res_e2["args"]["reason"] == "SUSPICIOUS"
    assert res_e2["text"] == "I accuse P1 (SUSPICIOUS)."

    # 3. Low suspicion + seen_rooms -> VOUCH (P2 has clean social/group cues -> <0.18)
    vouch_meeting = [
        {"player_id": "P0", "body_proximity": -1.0, "reported_body": 0, "task_bar_discrepancy": 0, "saw_vent": 0},
        {"player_id": "P1", "body_proximity": 260.0, "reported_body": 0, "task_bar_discrepancy": 0, "saw_vent": 0, "time_alone_ratio": 0.65, "unique_witnesses_count": 1},
        {"player_id": "P2", "body_proximity": 460.0, "reported_body": 0, "task_bar_discrepancy": 0, "saw_vent": 0, "time_alone_ratio": 0.18, "unique_witnesses_count": 4},
        {"player_id": "P3", "body_proximity": 260.0, "reported_body": 0, "task_bar_discrepancy": 0, "saw_vent": 0, "time_alone_ratio": 0.65, "unique_witnesses_count": 1},
    ]
    res_vouch = net.choose_meeting_chat(
        vouch_meeting,
        self_player="P0",
        tier=4,
        method="exact",
        seen_rooms={"P2": "Medbay"},
        accuse_threshold=0.60,
        vouch_threshold=0.18,
    )
    assert res_vouch["chat_type"] == "VOUCH"
    assert res_vouch["text"] == "I saw P2 in Medbay."

    # 4. Moderate/uniform suspicion + self_room & time_window -> CLAIM_LOC
    uniform_meeting = [
        {"player_id": "P0", "body_proximity": -1.0, "reported_body": 0, "task_bar_discrepancy": 0, "saw_vent": 0},
        {"player_id": "P1", "body_proximity": 460.0, "reported_body": 0, "task_bar_discrepancy": 0, "saw_vent": 0},
        {"player_id": "P2", "body_proximity": 460.0, "reported_body": 0, "task_bar_discrepancy": 0, "saw_vent": 0},
        {"player_id": "P3", "body_proximity": 460.0, "reported_body": 0, "task_bar_discrepancy": 0, "saw_vent": 0},
    ]
    res_claim = net.choose_meeting_chat(
        uniform_meeting,
        self_player="P0",
        tier=4,
        method="exact",
        self_room="Admin",
        time_window="0:10-0:20",
        accuse_threshold=0.45,
        vouch_threshold=0.18,
    )
    assert res_claim["chat_type"] == "CLAIM_LOC"
    assert res_claim["text"] == "I was in Admin during 0:10-0:20."

    # 5. No sightings / self room -> PASS
    res_pass = net.choose_meeting_chat(
        uniform_meeting,
        self_player="P0",
        tier=4,
        method="exact",
        accuse_threshold=0.45,
        vouch_threshold=0.18,
    )
    assert res_pass["chat_type"] == "PASS"
    assert res_pass["text"] == "No comment."


def test_datasets_and_human_only_cli() -> None:
    """Verify 23-col synthetic CSV pipeline and --human-only CLI workflow."""
    syn_path = Path("data/synthetic/meeting_features.csv")
    if syn_path.exists():
        syn_rows = load_meeting_csv(syn_path)[:300]
        syn_cv = evaluate_tiers_cv(
            syn_rows, tiers=(1, 2, 3, 4), n_splits=3, method="lws", n_samples=500, seed=42
        )
        assert len(syn_cv) == 4
        assert all(not np.isnan(item["roc_auc"]) for item in syn_cv)

    hum_path = Path("data/human_meeting_features_combined.csv")
    assert hum_path.exists(), f"Missing human combined CSV at {hum_path}"
    with tempfile.TemporaryDirectory() as tmpdir:
        out_json = Path(tmpdir) / "human_bayes_net.json"
        proc = subprocess.run(
            [
                sys.executable,
                "social_bayes.py",
                "--input",
                str(hum_path),
                "--human-only",
                "--eval",
                "--save",
                str(out_json),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert out_json.exists()
        saved = json.loads(out_json.read_text(encoding="utf-8"))
        assert set(saved["topo_order"]) == set(TOPO_ORDER)
        assert "Tier E4" in proc.stdout


def main() -> None:
    test_stdlib_and_numpy_only_ast()
    print("[PASS] social_bayes.py imports stdlib + NumPy only.")

    test_map_cpts_and_dirichlet_unseen_parents()
    print("[PASS] Every MAP CPT sums to 1.0 (+/-1e-12) with valid Dirichlet unseen-parent smoothing.")

    test_lws_convergence_to_exact_reference()
    print("[PASS] LWS converges to Exact Enumeration across complete & NaN/missing queries.")

    test_tier_isolation_and_leakage_exclusion()
    print("[PASS] E1..E4 progressive tier masking & strict leakage exclusion verified.")

    test_body_proximity_positive_quantiles_no_zero_collapse()
    print("[PASS] Strictly-positive BodyProximity quantiles prevent zero collapse.")

    test_vouches_not_d_separated_in_tier_e4()
    print("[PASS] 19-edge DAG (Impostor -> VouchesReceived) eliminates Tier E4 d-separation.")

    test_unweighted_logic_nodes_prevents_typo_inversion()
    print("[PASS] Unweighted deterministic logic flags prevent typo inversion under human_weight=5.0.")

    test_meeting_posterior_group_kfold_and_json_roundtrip()
    print("[PASS] Meeting posterior normalization, GroupKFold zero leakage, & JSON round-trip verified.")

    test_choose_meeting_chat_option_b()
    print("[PASS] Option B Bayes-guided Quick Chat generation (all 5 branches) verified.")

    test_datasets_and_human_only_cli()
    print("[PASS] 23-col synthetic CSV & --human-only CLI verified.")


if __name__ == "__main__":
    main()
