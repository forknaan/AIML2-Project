"""4-Tier Bayesian Network for Mini-Among Us Social Deduction (`AmongUsBayesNet`).

Implements Module 4 of ARCHITECTURE_PLAN.md from scratch using Python stdlib + NumPy:
- Nested 12-node, 19-edge Causal DAG supporting evidence tiers E1..E4:
  - E1: {BodyProximity, ReportedBody}
  - E2: E1 U {TaskBarDiscrepancy}
  - E3: E2 U {SawVent, LogicImpossibleTravel}
  - E4: E3 U {ChatType, Isolation, WitnessCount, WitnessContradiction, VouchesReceived, AccusationsReceived}
- Training-fold quantile discretization over strictly positive BodyProximity distances (so exact
  reporters at 0.0 do not collapse the "Close" quantile cutoff; NaN/missing remain unobserved).
- MAP CPT parameter estimation with informative Dirichlet priors (Lec 8) and flat ReportedBody|None
  prior for Emergency Meeting callers.
- Pearl (1988) d-separation fix via Impostor -> VouchesReceived so WitnessCount does not block
  vouch evidence from updating Impostor in Tier E4.
- Vectorized Likelihood Weighted Sampling (LWS, Lec 11) + Exact Enumeration reference.
- Strict leakage exclusion (never reads `voted_for_impostor`; excludes `min_dist_to_body_last_seen`
  when `strict_partial_obs=True`) and `GroupKFold` evaluation across `game_id`.

Explicitly documented extensions beyond the minimal frozen class interface:
- Optional `sample_weights` and `unweighted_logic_nodes: bool = True` in `AmongUsBayesNet.fit()`
  plus `--human-weight` CLI flag: upweights `is_human == 1` rows on behavioral/social nodes while
  retaining unit (1.0) sample weights on deterministic physics/logic flags
  (`UNWEIGHTED_LOGIC_NODES`) so occasional human Quick Chat misclicks do not invert
  `LogicImpossibleTravel` or `WitnessContradiction` CPTs on mixed logs, while preserving
  transfer-safe `{0, 1, 2+}` count states for offline/online RL rollouts.
- Option B Bayes-guided Quick Chat generation: `format_quick_chat(...)` and
  `AmongUsBayesNet.choose_meeting_chat(...)` run Pass 1 inference over observed map clues to
  pick structured Quick Chat (`ACCUSE` witnessed crimes or high-suspicion suspects, `VOUCH`
  trusted teammates seen in a room, honest `CLAIM_LOC`, or `PASS`) before Pass 2 voting.
- Standalone `GroupKFold` evaluation (`--eval`), Markdown CPT printing (`--print-cpts`),
  and `--exclude-game` filtering on the CLI.

References:
- Pearl (1988), *Probabilistic Reasoning in Intelligent Systems*, Morgan Kaufmann.
- Koller & Friedman (2009), *Probabilistic Graphical Models*, MIT Press (MAP Ch. 17, LWS Ch. 12).
- Russell & Norvig (2020), *Artificial Intelligence: A Modern Approach* (4th ed.), Pearson.
- Fung & Chang (1990) & Shachter & Peot (1990), UAI 5 (Likelihood Weighting importance sampling).
- Brier (1950), Fawcett (2006), & Davis & Goadrich (2006) (calibration, ROC-AUC, PR-AUC).
- CMU 07-380 Course Lectures (Lec 8 & Lec 11); Harris et al. (2020) NumPy; see REFERENCES.md.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

FORBIDDEN_LEAKAGE_COLS: frozenset[str] = frozenset({"voted_for_impostor"})
OMNISCIENT_EXCLUDED_COLS: frozenset[str] = frozenset({"min_dist_to_body_last_seen"})
UNWEIGHTED_LOGIC_NODES: frozenset[str] = frozenset(
    {"LogicImpossibleTravel", "WitnessContradiction"}
)

TOPO_ORDER: tuple[str, ...] = (
    "Impostor",
    "BodyProximity",
    "TaskBarDiscrepancy",
    "SawVent",
    "ChatType",
    "Isolation",
    "ReportedBody",
    "LogicImpossibleTravel",
    "WitnessCount",
    "WitnessContradiction",
    "VouchesReceived",
    "AccusationsReceived",
)

PARENTS: dict[str, tuple[str, ...]] = {
    "Impostor": (),
    "BodyProximity": ("Impostor",),
    "ReportedBody": ("Impostor", "BodyProximity"),
    "TaskBarDiscrepancy": ("Impostor",),
    "SawVent": ("Impostor",),
    "LogicImpossibleTravel": ("Impostor", "SawVent", "ChatType"),
    "ChatType": ("Impostor",),
    "Isolation": ("Impostor",),
    "WitnessCount": ("Impostor", "Isolation"),
    "WitnessContradiction": ("Impostor", "ChatType", "WitnessCount"),
    # Fix d-separation Impostor _|_ VouchesReceived | WitnessCount (Pearl, 1988)
    "VouchesReceived": ("Impostor", "WitnessCount"),
    "AccusationsReceived": ("Impostor", "WitnessContradiction"),
}

NODE_TIER: dict[str, int] = {
    "Impostor": 0,
    "BodyProximity": 1,
    "ReportedBody": 1,
    "TaskBarDiscrepancy": 2,
    "SawVent": 3,
    "LogicImpossibleTravel": 3,
    "ChatType": 4,
    "Isolation": 4,
    "WitnessCount": 4,
    "WitnessContradiction": 4,
    "VouchesReceived": 4,
    "AccusationsReceived": 4,
}

NODE_STATES: dict[str, tuple[str, ...]] = {
    "Impostor": ("0", "1"),
    "BodyProximity": ("None", "Close", "Mid", "Far"),
    "ReportedBody": ("0", "1"),
    "TaskBarDiscrepancy": ("0", "1"),
    "SawVent": ("0", "1"),
    "ChatType": ("PASS", "CLAIM_LOC", "VOUCH", "ACCUSE"),
    "LogicImpossibleTravel": ("0", "1"),
    "Isolation": ("Low", "Med", "High"),
    "WitnessCount": ("Low", "Med", "High"),
    "WitnessContradiction": ("0", "1"),
    "VouchesReceived": ("0", "1", "2+"),
    "AccusationsReceived": ("0", "1", "2+"),
}


def _build_default_domain_priors() -> dict[str, dict[str, dict[str, float]]]:
    """Build mild domain-informed Dirichlet pseudocounts regularizing sparse CPT cells."""
    priors: dict[str, dict[str, dict[str, float]]] = {
        "Impostor": {"": {"0": 3.0, "1": 1.0}},
        "TaskBarDiscrepancy": {
            "0": {"0": 4.0, "1": 0.25},
            "1": {"0": 1.5, "1": 2.5},
        },
        "SawVent": {
            "0": {"0": 4.0, "1": 0.2},
            "1": {"0": 2.5, "1": 1.0},
        },
        "ReportedBody": {
            "0|Close": {"0": 0.6, "1": 1.8},
            "1|Close": {"0": 1.8, "1": 0.6},
        },
        "LogicImpossibleTravel": {},
        "WitnessContradiction": {},
        "VouchesReceived": {
            "0|Low": {"0": 2.2, "1": 0.6, "2+": 0.2},
            "0|Med": {"0": 1.8, "1": 0.9, "2+": 0.3},
            "0|High": {"0": 1.4, "1": 1.1, "2+": 0.5},
            "1|Low": {"0": 2.6, "1": 0.3, "2+": 0.1},
            "1|Med": {"0": 2.3, "1": 0.5, "2+": 0.2},
            "1|High": {"0": 2.0, "1": 0.7, "2+": 0.3},
        },
        "AccusationsReceived": {
            "0|0": {"0": 2.0, "1": 0.7, "2+": 0.3},
            "1|0": {"0": 1.2, "1": 1.0, "2+": 0.8},
            "0|1": {"0": 1.0, "1": 1.1, "2+": 0.9},
            "1|1": {"0": 0.5, "1": 1.0, "2+": 1.5},
        },
    }
    for imp in ("0", "1"):
        for sv in ("0", "1"):
            for ct in NODE_STATES["ChatType"]:
                pkey = f"{imp}|{sv}|{ct}"
                if ct in ("PASS", "ACCUSE"):
                    priors["LogicImpossibleTravel"][pkey] = {"0": 3.0, "1": 0.1}
                elif imp == "1":
                    p1 = 2.0 if sv == "1" else 1.2
                    priors["LogicImpossibleTravel"][pkey] = {"0": 2.5, "1": p1}
                else:
                    priors["LogicImpossibleTravel"][pkey] = {"0": 3.5, "1": 0.3}

        for ct in NODE_STATES["ChatType"]:
            for wc in NODE_STATES["WitnessCount"]:
                pkey = f"{imp}|{ct}|{wc}"
                if ct in ("PASS", "ACCUSE"):
                    priors["WitnessContradiction"][pkey] = {"0": 3.0, "1": 0.1}
                elif imp == "1":
                    boost = 1.6 if wc == "High" else (1.1 if wc == "Med" else 0.7)
                    priors["WitnessContradiction"][pkey] = {"0": 2.4, "1": boost}
                else:
                    priors["WitnessContradiction"][pkey] = {"0": 3.5, "1": 0.3}
    return priors


DEFAULT_DOMAIN_PRIORS: dict[str, dict[str, dict[str, float]]] = _build_default_domain_priors()


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    if isinstance(val, str):
        s = val.strip().lower()
        return s in ("", "nan", "none", "null")
    return False


def _parse_float(val: Any) -> float | None:
    if _is_missing(val):
        return None
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else x


def _parse_binary(val: Any) -> str | None:
    if isinstance(val, bool):
        return "1" if val else "0"
    x = _parse_float(val)
    if x is None:
        return None
    return "1" if x >= 0.5 else "0"


def _bin_count_012(val: Any) -> str | None:
    x = _parse_float(val)
    if x is None or x < 0:
        return None
    n = int(round(x))
    if n <= 0:
        return "0"
    if n == 1:
        return "1"
    return "2+"


def _parent_key(node: str, assigned: dict[str, str | None]) -> str | None:
    parents = PARENTS[node]
    if not parents:
        return ""
    vals: list[str] = []
    for p in parents:
        pv = assigned.get(p)
        if pv is None:
            return None
        vals.append(pv)
    return "|".join(vals)


def _iter_parent_configs(node: str) -> list[tuple[str, ...]]:
    parents = PARENTS[node]
    if not parents:
        return [()]
    return list(itertools.product(*(NODE_STATES[p] for p in parents)))


def format_quick_chat(chat_type: str, args: dict[str, Any] | None = None) -> str:
    """Render a structured Quick Chat speech act into the exact game text."""
    payload = args or {}
    if chat_type == "CLAIM_LOC":
        return f"I was in {payload['room']} during {payload['time_window']}."
    if chat_type == "VOUCH":
        return f"I saw {payload['target']} in {payload['room']}."
    if chat_type == "ACCUSE":
        return f"I accuse {payload['target']} ({payload['reason']})."
    if chat_type == "PASS":
        return "No comment."
    raise ValueError(f"Unknown chat_type: {chat_type}")


class AmongUsBayesNet:
    """4-Tier Causal Bayesian Network with MAP CPT estimation and LWS/Exact inference."""

    def __init__(self, strict_partial_obs: bool = True) -> None:
        self.strict_partial_obs: bool = bool(strict_partial_obs)
        self.default_alpha: float = 1.0
        self.quantiles: dict[str, tuple[float, float]] = {
            "BodyProximity": (180.0, 420.0),
            "Isolation": (0.25, 0.50),
            "WitnessCount": (1.5, 3.5),
        }
        self.cpts: dict[str, dict[str, dict[str, float]]] = {}
        self._compiled: dict[str, dict[str, Any]] = {}
        self._has_children: dict[str, bool] = {
            nid: any(nid in PARENTS[other] for other in TOPO_ORDER) for nid in TOPO_ORDER
        }
        self._is_fitted: bool = False

    def _fit_quantiles(self, rows: list[dict[str, Any]]) -> None:
        # 1. BodyProximity: strictly positive distances (> 0.0) so exact reporters (0.0)
        # do not collapse the Close quantile cutoff onto 0.0.
        bp_vals: list[float] = []
        iso_vals: list[float] = []
        wit_vals: list[float] = []
        for row in rows:
            bp = _parse_float(row.get("body_proximity"))
            if bp is None and not self.strict_partial_obs:
                bp = _parse_float(row.get("min_dist_to_body_last_seen"))
            if bp is not None and bp > 0.0:
                bp_vals.append(bp)

            iso = _parse_float(row.get("time_alone_ratio"))
            if iso is not None and iso >= 0.0:
                iso_vals.append(iso)

            wit = _parse_float(row.get("unique_witnesses_count"))
            if wit is not None and wit >= 0.0:
                wit_vals.append(wit)

        self.quantiles["BodyProximity"] = self._two_cut_quantiles(bp_vals, (180.0, 420.0))
        self.quantiles["Isolation"] = self._two_cut_quantiles(iso_vals, (0.25, 0.50))
        self.quantiles["WitnessCount"] = self._two_cut_quantiles(wit_vals, (1.5, 3.5))

    @staticmethod
    def _two_cut_quantiles(
        vals: list[float], fallback: tuple[float, float]
    ) -> tuple[float, float]:
        if len(vals) < 3:
            return fallback
        arr = np.asarray(vals, dtype=np.float64)
        q1, q2 = np.quantile(arr, [1.0 / 3.0, 2.0 / 3.0])
        if float(q2) <= float(q1) + 1e-9:
            vmin, vmax = float(arr.min()), float(arr.max())
            if vmax - vmin > 1e-9:
                return (
                    round(vmin + (vmax - vmin) / 3.0, 4),
                    round(vmin + 2.0 * (vmax - vmin) / 3.0, 4),
                )
            return fallback
        return (round(float(q1), 4), round(float(q2), 4))

    def _discretize_row(self, row: dict[str, Any], include_target: bool = True) -> dict[str, str | None]:
        """Extract strictly non-leaky discrete states from a raw feature row."""
        out: dict[str, str | None] = {nid: None for nid in TOPO_ORDER}

        if include_target:
            imp = _parse_binary(row.get("Impostor", row.get("is_impostor")))
            out["Impostor"] = imp

        # E1: BodyProximity (-1 -> "None", >=0 -> Close/Mid/Far via training quantiles)
        if "BodyProximity" in row and str(row["BodyProximity"]) in NODE_STATES["BodyProximity"]:
            out["BodyProximity"] = str(row["BodyProximity"])
        else:
            bp = _parse_float(row.get("body_proximity"))
            if bp is None and not self.strict_partial_obs:
                bp = _parse_float(row.get("min_dist_to_body_last_seen"))
            if bp is not None:
                if bp < 0.0:
                    out["BodyProximity"] = "None"
                else:
                    c1, c2 = self.quantiles["BodyProximity"]
                    if bp <= c1:
                        out["BodyProximity"] = "Close"
                    elif bp <= c2:
                        out["BodyProximity"] = "Mid"
                    else:
                        out["BodyProximity"] = "Far"

        out["ReportedBody"] = _parse_binary(row.get("ReportedBody", row.get("reported_body")))

        # E2: TaskBarDiscrepancy
        out["TaskBarDiscrepancy"] = _parse_binary(
            row.get("TaskBarDiscrepancy", row.get("task_bar_discrepancy"))
        )

        # E3: SawVent, LogicImpossibleTravel
        out["SawVent"] = _parse_binary(row.get("SawVent", row.get("saw_vent")))
        out["LogicImpossibleTravel"] = _parse_binary(
            row.get("LogicImpossibleTravel", row.get("logic_impossible_travel"))
        )

        # E4: ChatType, Isolation, WitnessCount, WitnessContradiction, VouchesReceived, AccusationsReceived
        ct_raw = row.get("ChatType", row.get("chat_type"))
        if not _is_missing(ct_raw):
            ct = str(ct_raw).strip().upper()
            if ct in NODE_STATES["ChatType"]:
                out["ChatType"] = ct

        if "Isolation" in row and str(row["Isolation"]) in NODE_STATES["Isolation"]:
            out["Isolation"] = str(row["Isolation"])
        else:
            iso = _parse_float(row.get("time_alone_ratio"))
            if iso is not None and iso >= 0.0:
                c1, c2 = self.quantiles["Isolation"]
                out["Isolation"] = "Low" if iso <= c1 else ("Med" if iso <= c2 else "High")

        if "WitnessCount" in row and str(row["WitnessCount"]) in NODE_STATES["WitnessCount"]:
            out["WitnessCount"] = str(row["WitnessCount"])
        else:
            wit = _parse_float(row.get("unique_witnesses_count"))
            if wit is not None and wit >= 0.0:
                c1, c2 = self.quantiles["WitnessCount"]
                out["WitnessCount"] = "Low" if wit <= c1 else ("Med" if wit <= c2 else "High")

        out["WitnessContradiction"] = _parse_binary(
            row.get("WitnessContradiction", row.get("logic_witness_contradiction"))
        )

        if "VouchesReceived" in row and str(row["VouchesReceived"]) in NODE_STATES["VouchesReceived"]:
            out["VouchesReceived"] = str(row["VouchesReceived"])
        else:
            out["VouchesReceived"] = _bin_count_012(row.get("vouches_received"))

        if "AccusationsReceived" in row and str(row["AccusationsReceived"]) in NODE_STATES["AccusationsReceived"]:
            out["AccusationsReceived"] = str(row["AccusationsReceived"])
        else:
            out["AccusationsReceived"] = _bin_count_012(row.get("accusations_received"))

        return out

    def fit(
        self,
        rows: list[dict[str, Any]],
        priors: dict[str, Any] | None = None,
        default_alpha: float = 1.0,
        sample_weights: list[float] | None = None,
        unweighted_logic_nodes: bool = True,
    ) -> "AmongUsBayesNet":
        """Learn shared CPT parameters via Dirichlet MAP estimation (Koller & Friedman, 2009, Ch. 17)."""
        if default_alpha <= 0.0:
            raise ValueError(f"default_alpha must be positive, got {default_alpha}")
        if sample_weights is not None and len(sample_weights) != len(rows):
            raise ValueError("sample_weights length must match rows length")

        self.default_alpha = float(default_alpha)
        active_priors = DEFAULT_DOMAIN_PRIORS if priors is None else priors
        self._fit_quantiles(rows)

        disc_rows = [self._discretize_row(r, include_target=True) for r in rows]
        weights = (
            [1.0] * len(rows)
            if sample_weights is None
            else [max(0.0, float(w)) for w in sample_weights]
        )

        self.cpts = {}
        for nid in TOPO_ORDER:
            states = NODE_STATES[nid]
            node_priors = active_priors.get(nid, {}) if isinstance(active_priors, dict) else {}
            counts: dict[str, dict[str, float]] = {}

            for cfg in _iter_parent_configs(nid):
                pkey = "|".join(cfg)
                cell_prior = node_priors.get(pkey, {}) if isinstance(node_priors, dict) else {}
                counts[pkey] = {
                    s: max(1e-6, float(cell_prior.get(s, self.default_alpha))) for s in states
                }

            node_weights = (
                [1.0 if w > 0.0 else 0.0 for w in weights]
                if (sample_weights is not None and unweighted_logic_nodes and nid in UNWEIGHTED_LOGIC_NODES)
                else weights
            )

            for drow, w in zip(disc_rows, node_weights):
                if w <= 0.0:
                    continue
                val = drow.get(nid)
                if val is None:
                    continue
                pkey = _parent_key(nid, drow)
                if pkey is None or pkey not in counts:
                    continue
                counts[pkey][val] += w

            node_cpt: dict[str, dict[str, float]] = {}
            for pkey, cdict in counts.items():
                denom = sum(cdict.values())
                probs = {s: cdict[s] / denom for s in states}
                node_cpt[pkey] = probs
            self.cpts[nid] = node_cpt

        self._compile_arrays()
        self._is_fitted = True
        return self

    def _compile_arrays(self) -> None:
        """Precompile CPT dictionaries into dense NumPy lookup arrays for fast inference."""
        compiled: dict[str, dict[str, Any]] = {}
        for nid in TOPO_ORDER:
            states = NODE_STATES[nid]
            parents = PARENTS[nid]
            state_to_idx = {s: i for i, s in enumerate(states)}
            parent_cards = [len(NODE_STATES[p]) for p in parents]
            n_parent_configs = 1
            for c in parent_cards:
                n_parent_configs *= c

            strides: list[int] = []
            stride = 1
            for c in reversed(parent_cards):
                strides.append(stride)
                stride *= c
            strides.reverse()

            table = np.zeros((n_parent_configs, len(states)), dtype=np.float64)
            for row_idx, cfg in enumerate(_iter_parent_configs(nid)):
                pkey = "|".join(cfg)
                probs_dict = self.cpts[nid][pkey]
                row_vals = [float(probs_dict[s]) for s in states]
                row_sum = sum(row_vals)
                table[row_idx, :] = np.asarray(row_vals, dtype=np.float64) / row_sum

            compiled[nid] = {
                "states": states,
                "state_to_idx": state_to_idx,
                "parents": parents,
                "strides": strides,
                "table": table,
            }
        self._compiled = compiled

    def _mask_row_for_tier(self, row: dict[str, Any], tier: int) -> dict[str, int | None]:
        if tier not in (1, 2, 3, 4):
            raise ValueError(f"tier must be in {{1, 2, 3, 4}}, got {tier}")
        drow = self._discretize_row(row, include_target=False)
        obs_idx: dict[str, int | None] = {}
        for nid in TOPO_ORDER:
            if nid == "Impostor" or NODE_TIER[nid] > tier:
                obs_idx[nid] = None
                continue
            val = drow.get(nid)
            if val is None:
                obs_idx[nid] = None
            else:
                obs_idx[nid] = self._compiled[nid]["state_to_idx"].get(val)
        return obs_idx

    def _infer_lws(
        self, obs_idx: dict[str, int | None], n_samples: int, seed: int | None
    ) -> float:
        """Vectorized Likelihood Weighted Sampling (Fung & Chang, 1990; Shachter & Peot, 1990; Russell & Norvig, 2020)."""
        if n_samples <= 0:
            raise ValueError(f"n_samples must be positive, got {n_samples}")
        rng = np.random.default_rng(seed)
        weights = np.ones(n_samples, dtype=np.float64)
        sampled: dict[str, np.ndarray] = {}

        for nid in TOPO_ORDER:
            info = self._compiled[nid]
            parents: tuple[str, ...] = info["parents"]
            strides: list[int] = info["strides"]
            table: np.ndarray = info["table"]

            if parents:
                pa_flat = np.zeros(n_samples, dtype=np.int64)
                for p, st in zip(parents, strides):
                    pa_flat += sampled[p] * st
                probs = table[pa_flat]
            else:
                probs = np.broadcast_to(table[0], (n_samples, table.shape[1]))

            forced = obs_idx[nid]
            if forced is not None:
                weights *= probs[:, forced]
                sampled[nid] = np.full(n_samples, forced, dtype=np.int64)
            else:
                cdf = np.cumsum(probs, axis=1)
                cdf[:, -1] = 1.0
                u = rng.random(n_samples)[:, None]
                sampled[nid] = (cdf <= u).sum(axis=1)

        total_w = float(weights.sum())
        if total_w <= 0.0:
            return float(self.cpts["Impostor"][""]["1"])
        imp_w = float(weights[sampled["Impostor"] == 1].sum())
        return max(0.0, min(1.0, imp_w / total_w))

    def _infer_exact(self, obs_idx: dict[str, int | None]) -> float:
        """Exact joint enumeration reference over unobserved nodes for a fixed evidence dict."""
        assigned = [0] * len(TOPO_ORDER)
        topo_to_pos = {nid: idx for idx, nid in enumerate(TOPO_ORDER)}
        compiled_list = [
            (
                nid,
                self._compiled[nid]["table"],
                [topo_to_pos[p] for p in self._compiled[nid]["parents"]],
                self._compiled[nid]["strides"],
                obs_idx[nid],
                not self._has_children[nid],
            )
            for nid in TOPO_ORDER
        ]

        mass0 = 0.0
        mass1 = 0.0

        def dfs(pos: int, prob: float) -> None:
            nonlocal mass0, mass1
            if prob <= 0.0:
                return
            if pos == len(compiled_list):
                if assigned[0] == 1:
                    mass1 += prob
                else:
                    mass0 += prob
                return

            _, table, p_positions, strides, forced, is_leaf = compiled_list[pos]
            pa_flat = 0
            for p_pos, st in zip(p_positions, strides):
                pa_flat += assigned[p_pos] * st

            if forced is not None:
                assigned[pos] = forced
                dfs(pos + 1, prob * float(table[pa_flat, forced]))
                return

            if is_leaf and pos != 0:
                # Marginalizing an unobserved leaf node sums exact CPT entries to 1.0
                dfs(pos + 1, prob)
                return

            row = table[pa_flat]
            for s_idx in range(row.shape[0]):
                assigned[pos] = s_idx
                dfs(pos + 1, prob * float(row[s_idx]))

        dfs(0, 1.0)
        denom = mass0 + mass1
        if denom <= 0.0:
            return float(self.cpts["Impostor"][""]["1"])
        return max(0.0, min(1.0, mass1 / denom))

    def predict_proba_row(
        self,
        row: dict[str, Any],
        tier: int = 4,
        method: str = "lws",
        n_samples: int = 2000,
        seed: int | None = None,
    ) -> float:
        """Compute posterior P(Impostor=1 | active tier evidence for one candidate)."""
        if not self._is_fitted:
            raise RuntimeError("AmongUsBayesNet must be fitted or loaded before inference")
        m = method.lower().strip()
        if m not in ("lws", "exact"):
            raise ValueError(f"Unknown inference method '{method}', expected 'lws' or 'exact'")
        obs_idx = self._mask_row_for_tier(row, tier=tier)
        if m == "exact":
            return self._infer_exact(obs_idx)
        return self._infer_lws(obs_idx, n_samples=n_samples, seed=seed)

    def predict_meeting_posterior(
        self,
        meeting_rows: list[dict[str, Any]],
        self_player: str | None = None,
        tier: int = 4,
        method: str = "lws",
        n_samples: int = 2000,
        seed: int | None = None,
    ) -> dict[str, float]:
        """Compute normalized candidate suspicion distribution across alive meeting candidates."""
        candidates = [
            r for r in meeting_rows if self_player is None or r.get("player_id") != self_player
        ]
        if not candidates:
            return {}

        raw_probs: dict[str, float] = {}
        for idx, row in enumerate(candidates):
            pid = str(row.get("player_id", f"P{idx}"))
            row_seed = None if seed is None else int(seed) + idx * 1009
            raw_probs[pid] = self.predict_proba_row(
                row,
                tier=tier,
                method=method,
                n_samples=n_samples,
                seed=row_seed,
            )

        total = sum(raw_probs.values())
        if total <= 0.0:
            uniform = 1.0 / len(raw_probs)
            return {pid: uniform for pid in raw_probs}
        return {pid: val / total for pid, val in raw_probs.items()}

    def choose_meeting_chat(
        self,
        meeting_rows: list[dict[str, Any]],
        self_player: str,
        tier: int = 4,
        method: str = "lws",
        n_samples: int = 2000,
        seed: int | None = None,
        sightings: list[dict[str, Any]] | None = None,
        seen_rooms: dict[str, str] | None = None,
        self_room: str | None = None,
        time_window: str | None = None,
        accuse_threshold: float = 0.45,
        vouch_threshold: float = 0.18,
    ) -> dict[str, Any]:
        """Option B Pass 1: select a Quick Chat statement from pre-chat Bayesian suspicion."""
        pre_post = self.predict_meeting_posterior(
            meeting_rows,
            self_player=self_player,
            tier=tier,
            method=method,
            n_samples=n_samples,
            seed=seed,
        )
        candidates = [
            r for r in meeting_rows if r.get("player_id") != self_player
        ]
        alive_others = [str(r.get("player_id", f"P{idx}")) for idx, r in enumerate(candidates)]
        row_by_pid = {
            str(r.get("player_id", f"P{idx}")): r for idx, r in enumerate(candidates)
        }

        chat_type = "PASS"
        args: dict[str, Any] = {}

        if alive_others:
            # 1. Eyewitnessed kill or vent sighting
            witnessed_hit = False
            for sg in reversed(sightings or []):
                kind = str(sg.get("kind", ""))
                subj = str(sg.get("subject", ""))
                if kind in ("SAW_KILL", "SAW_VENT") and subj in alive_others:
                    chat_type = "ACCUSE"
                    args = {"target": subj, "reason": kind}
                    witnessed_hit = True
                    break

            # 2. High Bayesian suspicion above accuse_threshold
            if not witnessed_hit and pre_post:
                top_p = max(pre_post, key=pre_post.get)
                if top_p in alive_others and pre_post[top_p] >= accuse_threshold:
                    top_row = row_by_pid.get(top_p, {})
                    discrepancy_cols = (
                        "task_bar_discrepancy",
                        "TaskBarDiscrepancy",
                        "logic_impossible_travel",
                        "LogicImpossibleTravel",
                        "logic_witness_contradiction",
                        "WitnessContradiction",
                    )
                    has_alibi_flag = tier >= 3 and any(
                        _parse_binary(top_row.get(col)) == "1" for col in discrepancy_cols
                    )
                    chat_type = "ACCUSE"
                    args = {
                        "target": top_p,
                        "reason": "BAD_ALIBI" if has_alibi_flag else "SUSPICIOUS",
                    }
                    witnessed_hit = True

            # 3. Low Bayesian suspicion for a player seen in a room -> vouch
            if not witnessed_hit and seen_rooms:
                vouch_cands = [
                    p
                    for p in alive_others
                    if seen_rooms.get(p) and pre_post.get(p, 1.0) <= vouch_threshold
                ]
                if vouch_cands:
                    best_v = min(vouch_cands, key=lambda p: pre_post.get(p, 1.0))
                    chat_type = "VOUCH"
                    args = {"target": best_v, "room": str(seen_rooms[best_v])}
                    witnessed_hit = True

            # 4. Honest CLAIM_LOC for self
            if not witnessed_hit and self_room and time_window:
                chat_type = "CLAIM_LOC"
                args = {"room": str(self_room), "time_window": str(time_window)}

        return {
            "chat_type": chat_type,
            "args": args,
            "text": format_quick_chat(chat_type, args),
            "pre_chat_posterior": pre_post,
        }

    def save(self, path: str | Path) -> None:
        """Serialize learned quantiles and Dirichlet MAP CPTs to JSON."""
        if not self._is_fitted:
            raise RuntimeError("Cannot save unfitted AmongUsBayesNet")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "topo_order": list(TOPO_ORDER),
            "parents": {k: list(v) for k, v in PARENTS.items()},
            "node_tier": dict(NODE_TIER),
            "node_states": {k: list(v) for k, v in NODE_STATES.items()},
            "strict_partial_obs": self.strict_partial_obs,
            "default_alpha": self.default_alpha,
            "quantiles": {k: list(v) for k, v in self.quantiles.items()},
            "cpts": self.cpts,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "AmongUsBayesNet":
        """Load serialized JSON CPTs and quantiles into a ready AmongUsBayesNet."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        net = cls(strict_partial_obs=bool(payload.get("strict_partial_obs", True)))
        net.default_alpha = float(payload.get("default_alpha", 1.0))
        net.quantiles = {
            k: (float(v[0]), float(v[1])) for k, v in payload["quantiles"].items()
        }
        net.cpts = payload["cpts"]
        net._compile_arrays()
        net._is_fitted = True
        return net

    def format_cpts_markdown(self) -> str:
        """Render all learned MAP CPT tables as Markdown for human inspection."""
        if not self._is_fitted:
            raise RuntimeError("Fit or load AmongUsBayesNet before formatting CPTs")
        lines: list[str] = []
        for nid in TOPO_ORDER:
            parents = PARENTS[nid]
            states = NODE_STATES[nid]
            pa_label = " | ".join(parents) if parents else "Prior"
            lines.append(f"### {nid} (Tier E{NODE_TIER[nid]})")
            header = f"| {pa_label} | " + " | ".join(states) + " |"
            sep = "| :--- | " + " | ".join("---:" for _ in states) + " |"
            lines.extend([header, sep])
            for cfg in _iter_parent_configs(nid):
                pkey = "|".join(cfg)
                probs = self.cpts[nid][pkey]
                row_vals = " | ".join(f"{probs[s]:.4f}" for s in states)
                lines.append(f"| {pkey or '—'} | {row_vals} |")
            lines.append("")
        return "\n".join(lines)


# =============================================================================
# CSV Loader, Grouped Cross-Validation & Metrics (Pure Stdlib + NumPy)
# =============================================================================

def load_meeting_csv(
    path: str | Path,
    human_only: bool = False,
    exclude_game_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Load a meeting feature CSV into row dicts while stripping forbidden leakage keys."""
    excluded = exclude_game_ids or set()
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            gid = str(raw.get("game_id", ""))
            if gid in excluded:
                continue
            if human_only:
                is_hum = _parse_binary(raw.get("is_human"))
                if is_hum != "1":
                    continue
            cleaned = {k: v for k, v in raw.items() if k not in FORBIDDEN_LEAKAGE_COLS}
            rows.append(cleaned)
    return rows


def group_kfold_splits(
    rows: list[dict[str, Any]], n_splits: int = 5
) -> list[tuple[list[int], list[int]]]:
    """Deterministic GroupKFold split by `game_id` with zero same-game train/val overlap."""
    by_game: dict[str, list[int]] = {}
    for idx, row in enumerate(rows):
        gid = str(row.get("game_id", f"row_{idx}"))
        by_game.setdefault(gid, []).append(idx)

    n_games = len(by_game)
    k = max(2, min(int(n_splits), n_games))
    if n_games < 2:
        raise ValueError(f"Need at least 2 distinct game_ids for GroupKFold, found {n_games}")

    # Balance folds by greedy assignment of largest game groups
    sorted_games = sorted(by_game.items(), key=lambda item: (-len(item[1]), item[0]))
    folds_idx: list[list[int]] = [[] for _ in range(k)]
    fold_sizes = [0] * k
    for _, idxs in sorted_games:
        target_fold = min(range(k), key=lambda f_i: (fold_sizes[f_i], f_i))
        folds_idx[target_fold].extend(idxs)
        fold_sizes[target_fold] += len(idxs)

    splits: list[tuple[list[int], list[int]]] = []
    for va_fold in range(k):
        val_indices = sorted(folds_idx[va_fold])
        val_set = set(val_indices)
        train_indices = [i for i in range(len(rows)) if i not in val_set]
        splits.append((train_indices, val_indices))
    return splits


def compute_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Exact rank-based ROC-AUC with average-rank tie handling (Fawcett, 2006)."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    ranks = np.empty(len(p), dtype=np.float64)
    i = 0
    while i < len(p):
        j = i + 1
        while j < len(p) and sorted_p[j] == sorted_p[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j

    pos_rank_sum = float(ranks[y == 1].sum())
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def compute_pr_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Exact step-wise Average Precision / PR-AUC (Davis & Goadrich, 2006)."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return float("nan")

    order = np.argsort(-p, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    idx = np.arange(1, len(y_sorted) + 1)
    precisions = tp / idx
    return float(precisions[y_sorted == 1].sum() / n_pos)


def compute_f1(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    pred = (np.asarray(y_prob, dtype=np.float64) >= threshold).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def compute_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Proper quadratic probability calibration score (Brier, 1950)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def compute_log_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def compute_top1_meeting_accuracy(
    rows: list[dict[str, Any]], probs: list[float] | np.ndarray
) -> float:
    """Fraction of meetings (having an alive Impostor) whose argmax suspicion matches Impostor."""
    by_meeting: dict[tuple[str, str], list[tuple[int, float]]] = {}
    for row, p in zip(rows, probs):
        key = (str(row.get("game_id", "")), str(row.get("meeting_id", "")))
        imp = 1 if _parse_binary(row.get("is_impostor")) == "1" else 0
        by_meeting.setdefault(key, []).append((imp, float(p)))

    hits = 0
    total = 0
    for entries in by_meeting.values():
        if sum(imp for imp, _ in entries) == 0:
            continue
        best_imp, _ = max(entries, key=lambda item: item[1])
        hits += int(best_imp == 1)
        total += 1
    return (hits / total) if total > 0 else float("nan")


def evaluate_tiers_cv(
    rows: list[dict[str, Any]],
    tiers: tuple[int, ...] = (1, 2, 3, 4),
    n_splits: int = 5,
    method: str = "lws",
    n_samples: int = 2000,
    seed: int = 42,
    default_alpha: float = 1.0,
    human_weight: float = 1.0,
) -> list[dict[str, Any]]:
    """Evaluate Tiers E1..E4 via leak-free GroupKFold CV on `game_id`."""
    splits = group_kfold_splits(rows, n_splits=n_splits)
    y_all = np.asarray(
        [1 if _parse_binary(r.get("is_impostor")) == "1" else 0 for r in rows],
        dtype=np.int64,
    )

    oof_preds: dict[int, np.ndarray] = {t: np.zeros(len(rows), dtype=np.float64) for t in tiers}
    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        tr_rows = [rows[i] for i in tr_idx]
        tr_weights = (
            None
            if abs(human_weight - 1.0) <= 1e-9
            else [
                human_weight if _parse_binary(r.get("is_human")) == "1" else 1.0
                for r in tr_rows
            ]
        )
        net = AmongUsBayesNet(strict_partial_obs=True).fit(
            tr_rows, default_alpha=default_alpha, sample_weights=tr_weights
        )
        for t in tiers:
            for j, ridx in enumerate(va_idx):
                row_seed = seed + fold_idx * 10000 + j
                oof_preds[t][ridx] = net.predict_proba_row(
                    rows[ridx], tier=t, method=method, n_samples=n_samples, seed=row_seed
                )

    summary: list[dict[str, Any]] = []
    for t in tiers:
        p = oof_preds[t]
        summary.append(
            {
                "tier": t,
                "roc_auc": round(compute_roc_auc(y_all, p), 4),
                "pr_auc": round(compute_pr_auc(y_all, p), 4),
                "f1": round(compute_f1(y_all, p, threshold=0.35), 4),
                "brier": round(compute_brier_score(y_all, p), 4),
                "log_loss": round(compute_log_loss(y_all, p), 4),
                "top1_meeting_acc": round(compute_top1_meeting_accuracy(rows, p), 4),
            }
        )
    return summary


def benchmark_lws_convergence(
    model: AmongUsBayesNet,
    rows: list[dict[str, Any]],
    sample_budgets: tuple[int, ...] = (100, 500, 2000, 10000),
    tier: int = 4,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Measure mean & max |P_LWS - P_exact| across sample budgets M."""
    exact_probs = [
        model.predict_proba_row(r, tier=tier, method="exact") for r in rows
    ]
    out: list[dict[str, Any]] = []
    for m in sample_budgets:
        errs = [
            abs(
                model.predict_proba_row(
                    r, tier=tier, method="lws", n_samples=m, seed=seed + idx
                )
                - exact_probs[idx]
            )
            for idx, r in enumerate(rows)
        ]
        out.append(
            {
                "n_samples": m,
                "mean_abs_error": round(float(np.mean(errs)), 5),
                "max_abs_error": round(float(np.max(errs)), 5),
            }
        )
    return out


# =============================================================================
# CLI Entry Point
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit, evaluate (GroupKFold E1..E4), and serialize 4-Tier AmongUsBayesNet."
    )
    parser.add_argument(
        "--input",
        default="data/human_meeting_features_combined.csv",
        help="Input meeting features CSV path",
    )
    parser.add_argument(
        "--human-only",
        action="store_true",
        help="Filter rows to is_human == 1 before fitting/evaluation",
    )
    parser.add_argument(
        "--human-weight",
        type=float,
        default=1.0,
        help="MAP weight for is_human == 1 rows relative to 1.0 bot weight (default: 1.0)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Default symmetric Dirichlet smoothing alpha (default: 1.0)",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=2000,
        help="Likelihood Weighted Sampling particle count (default: 2000)",
    )
    parser.add_argument(
        "--exclude-game",
        action="append",
        default=[],
        help="Exclude a game_id (repeatable)",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Run 5-fold GroupKFold evaluation across Tiers E1..E4 and LWS convergence check",
    )
    parser.add_argument(
        "--print-cpts",
        action="store_true",
        help="Print learned MAP CPT tables in Markdown",
    )
    parser.add_argument(
        "--save",
        default="",
        help="Optional JSON path to save fitted AmongUsBayesNet",
    )
    args = parser.parse_args()

    rows = load_meeting_csv(
        args.input,
        human_only=args.human_only,
        exclude_game_ids=set(args.exclude_game),
    )
    if not rows:
        raise SystemExit(f"No rows loaded from {args.input} (human_only={args.human_only})")

    weights = (
        None
        if abs(args.human_weight - 1.0) <= 1e-9
        else [args.human_weight if _parse_binary(r.get("is_human")) == "1" else 1.0 for r in rows]
    )
    net = AmongUsBayesNet(strict_partial_obs=True).fit(
        rows, default_alpha=args.alpha, sample_weights=weights
    )
    n_games = len({str(r.get("game_id", "")) for r in rows})
    print(
        f"Fitted AmongUsBayesNet on {len(rows)} rows ({n_games} games) from {args.input} "
        f"| human_only={args.human_only} | human_weight={args.human_weight} | alpha={args.alpha}"
    )
    print(f"Quantiles: {net.quantiles}")

    if args.eval:
        cv = evaluate_tiers_cv(
            rows,
            tiers=(1, 2, 3, 4),
            n_splits=5,
            method="lws",
            n_samples=args.n_samples,
            seed=42,
            default_alpha=args.alpha,
            human_weight=args.human_weight,
        )
        print("\n=== GroupKFold (game_id) E1-E4 Tier Sweep (LWS) ===")
        for item in cv:
            print(
                f"  Tier E{item['tier']} | ROC-AUC={item['roc_auc']:.4f} | "
                f"PR-AUC={item['pr_auc']:.4f} | F1={item['f1']:.4f} | "
                f"Brier={item['brier']:.4f} | LogLoss={item['log_loss']:.4f} | "
                f"Top1-Meet={item['top1_meeting_acc']:.4f}"
            )
        subset = rows[: min(40, len(rows))]
        conv = benchmark_lws_convergence(net, subset, tier=4, seed=42)
        print("\n=== LWS vs Exact Reference Convergence (Tier E4) ===")
        for c in conv:
            print(
                f"  M={c['n_samples']:5d} | mean |LWS-Exact|={c['mean_abs_error']:.5f} | "
                f"max |LWS-Exact|={c['max_abs_error']:.5f}"
            )

    if args.print_cpts:
        print("\n" + net.format_cpts_markdown())

    if args.save:
        net.save(args.save)
        print(f"Saved model JSON to {args.save}")


if __name__ == "__main__":
    main()
