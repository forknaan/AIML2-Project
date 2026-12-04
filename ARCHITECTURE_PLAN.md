# Mini-Among Us 2D — AI Architecture & Team Implementation Plan

This document specifies the finalized experimental question, MVP-first hybrid AI architecture (**RRT\*** + **Crewmate A3C** + **4-Tier Bayesian Network with Human-Like Forgetting**), literal from-scratch algorithms, parallel vs. sequential team dependency graph, Model Card risk analysis, and per-module verification checklists for **Mini-Among Us 2D**.

Core game physics (including per-minigame variable timers `TASK_DURATION_RANGES` and `LIGHTS_FIX_DURATION_RANGE`), logging, and exports live in [engine.py](engine.py), [server.py](server.py), and [export_features.py](export_features.py). Baseline synthetic data lives in [data/synthetic/](data/synthetic/) (`1,000` headless bot games).

---

## 1. Finalized Experimental Question & Scope

### Experimental Question

> *As we gradually increase the number of behavioral evidence nodes in our Bayesian Network, from tracking only dead-body proximity to adding task-bar discrepancies, vent sightings, and group alibis, what is the effect on the RL crewmate's voting accuracy, win rate, and training convergence speed?*

### Independent Variable ($X$): 4 Progressive Bayesian Evidence Tiers

| Tier | Active Evidence Subset | Auditable Features Fed to Bayesian Inference |
|---|---|---|
| **Tier 1 (`E1`)** | Dead-body proximity only | `body_proximity` (time-windowed proximity / last-seen body proximity from Crewmate observations), `reported_body` |
| **Tier 2 (`E2`)** | `E1` + Task-bar discrepancies | Adds `task_bar_discrepancy` (observed player channeling `is_doing_task` at/leaving a station while `tasks_completed_total` fails to increment) |
| **Tier 3 (`E3`)** | `E2` + Vent sightings | Adds `saw_vent` (witnessed `SAW_VENT` or accusation `reason == "SAW_VENT"`), `logic_impossible_travel` |
| **Tier 4 (`E4`)** | `E3` + Group alibis & social context | Adds `unique_witnesses_count`, `vouches_received`, `accusations_received`, `logic_witness_contradiction`, `chat_type`, plus human timing (`chat_rt_ms`, `vote_rt_ms`) |

### Dependent Variables ($Y$)

1. **RL Crewmate Voting Accuracy:** Per-meeting fraction of Crewmates voting to eject the true Impostor + Top-1 meeting posterior accuracy.
2. **Crewmate Win Rate:** Total Crewmate win rate (`IMPOSTOR_EJECTED` + `TASKS_COMPLETED` breakdowns).
3. **A3C Training Convergence Speed:** Environment steps and episodes required for the Crewmate A3C policy to reach target rolling return and win-rate thresholds across `E1`–`E4`.

### MVP-First vs. Stretch Scope

- **MVP (Guaranteed End-to-End Result & Plots):** Train **Crewmate-only** Hierarchical A3C + **RRT\*** against the **fixed built-in heuristic Impostor** in [engine.py](engine.py), coupled during meetings to the **4-Tier Bayesian Network with Human-Like Forgetting**, and sweep Tiers `E1`–`E4` (plus forgetting decay $\lambda$) to answer the Experimental Question cleanly.
- **Stretch Goals (Post-MVP):** Train an adaptive Impostor A3C policy + alternating self-play, add optional `GRUCell` recurrent memory in A3C, and wire trained agents into [server.py](server.py) lobby slots for live human play.

---

## 2. System Overview: Three-Layer Hybrid Agent

Each Crewmate AI agent decomposes geometry, tactical Map play, and social deduction into **three auditable, from-scratch algorithms**:

| Layer | Question Answered | Literal Algorithm (From Scratch) | Needs Human Data? |
|---|---|---|---|
| **1. Motion Planning (`motion_planner.py`)** | *How do I move collision-free from $(x, y)$ to target $(g_x, g_y)$?* | **RRT\*** (Optimal Rapidly-exploring Random Tree) + greedy shortcutting + pure-pursuit WASD tracker | **No** (uses `engine.py` map geometry) |
| **2. Tactical RL (`env.py` + `a3c.py`)** | *What high-level action or goal should I pursue right now?* | **Hierarchical Crewmate A3C** (Asynchronous Advantage Actor-Critic, Mnih et al. 2016) with action masking & `SharedAdam` | **No** (trains online vs. fixed heuristic Impostor; optional BC warm-start later) |
| **3. Social Deduction (`social_bayes.py`)** | *During a meeting, given what I still remember, who is the Impostor?* | **Hybrid Naive Bayes** + **4-Tier Bayesian Network with Exponential Decay Forgetting** (MLE + Laplace smoothing + exact Variable Elimination) | **Code & tests: No.** **Final human CPTs: Yes (~200 human games)** |

> **Why separate RRT\* from A3C?**  
> Learning wall-sliding around 6 rooms and 7 narrow corridors via raw WASD RL wastes hundreds of thousands of gradient steps on pure geometry. Separating **RRT\* (collision-free navigation)** from **A3C (high-level tactical selection)** lets A3C learn strategy and directly reveals how richer Bayesian meeting evidence (`E1`–`E4`) speeds up RL convergence. A `raw_wasd` mode stays in `env.py` as an ablation flag.

---

## 3. Dependency Graph & Parallel vs. Sequential Execution Plan

### Master Dependency DAG

```text
[DONE] engine.py (10 Hz physics, variable mini-game timers, LOS, collision, bots)
[DONE] export_features.py (23-col CSV extractor; extend with additive E2/E3 + age columns)
[DONE] data/synthetic/ (1,000 synthetic bot games)
        │
        ├──────────────────────────────┬──────────────────────────────┬──────────────────────────────┐
        ▼                              ▼                              ▼                              ▼
  [TRACK A — PARALLEL]          [TRACK B — PARALLEL]           [TRACK C — PARALLEL]          [TRACK D — PARALLEL]
  M1: motion_planner.py         M2: env.py (MVP Crewmate       M4: social_bayes.py           M5: Human Playtests
  From-scratch RRT* +           obs/mask/rewards + evidence    4-Tier Naive Bayes &          Collect ~200 real
  WASD tracker + tests          timestamp buffer; stub nav)    Bayes Net + VE + Forgetting   5-human games via
        │                              │                       (verified on synthetic)       server.py + export
        └──────────────┬───────────────┘                              │                              │
                       ▼                                              │                              │
        [SEQUENTIAL — DEPENDS ON M1 + M2]                             │                              │
        M2b: Wire RRT* + bayes_tier (E1..E4) + forgetting             │                              │
             into env.py (Hierarchical Options Action Space)          │                              │
                       │                                              │                              │
                       ▼                                              ▼                              ▼
        [SEQUENTIAL — DEPENDS ON M2b]                  [SEQUENTIAL — DEPENDS ON M4 + M5]
        M3: a3c.py + train_a3c.py (MVP Crewmate)       M4b: Fit & Audit Social Bayes on ~200 Human Games
        From-scratch A3C (SharedAdam, N-step           (Human CPTs, chat_rt_ms/vote_rt_ms, E1..E4 tiers,
        returns) vs. fixed heuristic Impostor          Forgetting calibration, Naive Bayes vs. Bayes Net CV)
                       │                                              │
                       └──────────────────────┬───────────────────────┘
                                              ▼
                       [SEQUENTIAL — MVP EVALUATION (DEPENDS ON M3 + M4b)]
                       M6: E1–E4 Experimental Sweep & Report Plots
                       • Plug human-trained Bayes Net into env.py (meeting_mode="bayes_net")
                       • Sweep bayes_tier in {E1, E2, E3, E4} + forgetting lambda
                       • Measure Voting Accuracy, Win Rate, and Convergence Speed (multi-seed)
                                              │
                                              ▼
                       [STRETCH — OPTIONAL POST-MVP (DEPENDS ON M6)]
                       M7: Impostor A3C, Alternating Self-Play, GRU Memory & Live server.py Slots
```

### What Can Run in Parallel Right Now (Zero Blockers)

Four independent tracks can be developed **simultaneously**:

- **Track A (Motion Planning):** Build and test `motion_planner.py` (depends only on [engine.py](engine.py) geometry constants & `is_walkable`).
- **Track B (RL Env & A3C Core):** Build `env.py` (MVP Crewmate-only obs/reward/mask + per-round evidence age tracker) and `a3c.py` (`ActorCriticNet`, `SharedAdam`, worker loop — testable right away in `raw_wasd` mode before M1 merges).
- **Track C (Social Bayes + Forgetting + `export_features.py` additive fields):** Build `social_bayes.py` (`HybridNaiveBayes`, 4-tier `AmongUsBayesNet`, exact Variable Elimination, `ForgettingConfig`, `GroupKFold` evaluator) and add additive `task_bar_discrepancy`, `saw_vent`, and `evidence_age_*` extraction helpers; audit immediately on [data/synthetic/meeting_features.csv](data/synthetic/meeting_features.csv) + existing human rows.
- **Track D (Human Data Collection):** Host playtest sessions via [server.py](server.py) toward ~200 human games in `data/games_log.jsonl`, re-running `python export_features.py` after each session.

### What Must Be Sequential (Strict Dependencies)

1. **M2b (`env.py` hierarchical options + tiered Bayes meetings)** waits for **M1 (`motion_planner.py`)** + **M4 (`social_bayes.py` interface)**.
2. **M3 (MVP Crewmate A3C training)** waits for **M2b**.
3. **M4b (Final human CPT fitting & forgetting calibration)** waits for **M4** + **M5 (~200 human games)**.
4. **M6 (Final `E1`–`E4` experimental sweep & plots)** waits for **M3** + **M4b**.
5. **M7 (Stretch: Impostor A3C, self-play, live `server.py` deployment)** begins only after **M6** is complete and verified.

---

## 4. Detailed Module Specifications & Literal Algorithms

---

### Module 1: Motion Planning with RRT\* (`motion_planner.py` + `test_motion_planner.py`)

- **Dependencies:** [engine.py](engine.py) (`WALKABLE_RECTS`, `ROOM_AABBS`, `CORRIDOR_AABBS`, `PLAYER_RADIUS`, `is_walkable`, `get_zone`, `VENTS`, `TASK_STATIONS`, `LIGHTS_PANEL_POS`, `EMERGENCY_BUTTON_POS`) + Python stdlib / `numpy` only.
- **Configuration Space ($\mathcal{C}_{\text{free}}$):**
  $$\mathcal{C}_{\text{free}} = \big\{(x, y) \in [0, 1200] \times [0, 800] \;\big|\; \text{is\_walkable}(x, y, r_{\text{plan}})\big\}$$
  where $r_{\text{plan}} = \text{PLAYER\_RADIUS} + \delta_{\text{margin}}$ (`14.0 + 4.0 = 18.0 px`, falling back to `14.0 px` if start or goal is tight against a wall) so paths preserve clearance from doorway corners.

#### Literal RRT\* Algorithm (Karaman & Frazzoli, 2011)

Given `start = (sx, sy)`, `goal = (gx, gy)`, optional dynamic threat circles `threats = [(tx, ty, radius, weight)]`, step size $\eta = 35.0\text{ px}$, iteration budget $N$ (e.g., `400` online, `1500` offline cache), and goal bias $p_{\text{goal}} = 0.15$:

1. **Initialize tree:** $V = \{x_{\text{start}}\}$, $E = \emptyset$, $\text{cost}(x_{\text{start}}) = 0$, $\text{parent}(x_{\text{start}}) = \text{None}$.
2. **For** $i = 1, \dots, N$:
   - **SampleFree():** With probability $p_{\text{goal}}$, set $x_{\text{rand}} = x_{\text{goal}}$. Otherwise sample uniformly inside `WALKABLE_RECTS` weighted by rectangle area (avoids wasting ~65% of samples in non-walkable void space) and accept if `is_walkable(x_rand, r_plan)`.
   - **Nearest($V, x_{\text{rand}}$):** $x_{\text{nearest}} = \arg\min_{v \in V} \|v - x_{\text{rand}}\|_2$.
   - **Steer($x_{\text{nearest}}, x_{\text{rand}}, \eta$):** Move from $x_{\text{nearest}}$ toward $x_{\text{rand}}$ by $\min(\eta, \|x_{\text{rand}} - x_{\text{nearest}}\|_2)$ to get $x_{\text{new}}$.
   - **CollisionFree($a, b$):** Sample segment $\overline{ab}$ every $\Delta s = 4.0\text{ px}$; valid iff every sample satisfies `is_walkable(p, r_plan)` (prevents corner-cutting across AABB walls).
   - **EdgeCost($a, b$):**
     $$c(a, b) = \|b - a\|_2 + \sum_{(t, R, w) \in \text{threats}} w \cdot \text{overlap\_penalty}(\overline{ab}, t, R)$$
     *(Zero penalty on threat-free shortest routes; positive penalty when Crewmates route safely around suspicious players or bodies.)*
   - **Near($V, x_{\text{new}}$):** Compute shrinking RRT\* rewiring ball radius:
     $$r_n = \min\!\left(\gamma_{\text{RRT}^*} \sqrt{\frac{\log(|V| + 1)}{|V| + 1}},\; r_{\max}\right)$$
     and collect $X_{\text{near}} = \{v \in V \mid \|v - x_{\text{new}}\|_2 \le r_n\}$.
   - **Choose Best Parent:**
     $$x_{\min} = \arg\min_{x \in X_{\text{near}} \cup \{x_{\text{nearest}}\},\; \text{CollisionFree}(x, x_{\text{new}})} \big(\text{cost}(x) + c(x, x_{\text{new}})\big)$$
     Insert $x_{\text{new}}$ with parent $x_{\min}$ and $\text{cost}(x_{\text{new}}) = \text{cost}(x_{\min}) + c(x_{\min}, x_{\text{new}})$.
   - **Rewire Tree:** For every $x_{\text{near}} \in X_{\text{near}}$:
     if $\text{CollisionFree}(x_{\text{new}}, x_{\text{near}})$ and $\text{cost}(x_{\text{new}}) + c(x_{\text{new}}, x_{\text{near}}) < \text{cost}(x_{\text{near}})$:
     reassign $\text{parent}(x_{\text{near}}) \leftarrow x_{\text{new}}$ and propagate the cost delta down its subtree.
3. **Goal Connection:** Connect all $v \in V$ within $r_{\text{goal}}$ of $x_{\text{goal}}$ where `CollisionFree(v, x_goal)`, select minimum-cost terminal node, and backtrack parent pointers.
4. **Greedy Line-of-Sight Path Shortcutting:** Iteratively replace sub-paths $(p_i, \dots, p_j)$ with direct segment $(p_i, p_j)$ whenever `CollisionFree(p_i, p_j)` holds and $c(p_i, p_j) \le \sum_{k=i}^{j-1} c(p_k, p_{k+1})$.
5. **Fast A3C Rollout Support (`RRTStarCache` + Online Replanning):**
   - Online `plan_path(start, goal, threats)` runs full RRT\* whenever dynamic threats exist or replanning is triggered (goal change or off-path drift $> 40\text{ px}$).
   - For high-speed threat-free A3C rollouts, `RRTStarCache` precomputes RRT\* paths between map anchors (room centers, task stations, vents, lights panel, emergency button) once at startup and stitches local start/end segments online.
6. **Pure-Pursuit WASD Controller (`PathFollower`):**
   - Advances waypoint index within $16\text{ px}$ of the current waypoint, computes $(dx, dy)$ to the active lookahead point, and outputs 8-way `(w, a, s, d)` booleans for `engine.step()`.

#### Frozen Interface Contract (`motion_planner.py`)

```python
class RRTStarPlanner:
    def plan_path(
        self,
        start: tuple[float, float],
        goal: tuple[float, float],
        threats: list[tuple[float, float, float, float]] | None = None,
        max_iter: int = 400,
        seed: int | None = None,
    ) -> list[tuple[float, float]]: ...

class PathFollower:
    def set_goal(
        self,
        start: tuple[float, float],
        goal: tuple[float, float],
        threats: list[tuple[float, float, float, float]] | None = None,
    ) -> None: ...
    def step_keys(self, pos: tuple[float, float]) -> dict[str, bool]: ...
    def is_arrived(self, pos: tuple[float, float], tol: float = 20.0) -> bool: ...
```

---

### Module 2: Hierarchical RL Environment Wrapper (`env.py` + `test_env.py`)

- **Dependencies:** [engine.py](engine.py) + `numpy` (+ `motion_planner.py` in M2b, + `social_bayes.py` in M2b/M6; works immediately in `raw_wasd` ablation mode during parallel development).
- **Two Classes:**
  1. `MiniAmongUsEnv` **(MVP Primary):** Single-agent Gym-style wrapper with `role_mode="crewmate"` as MVP default (randomized across slots `P0`–`P4` every reset; the Impostor and 3 teammate Crewmates run pluggable bot/Bayes policies). *(Supports `role_mode="impostor" | "both"` for Stretch.)*
  2. `MiniAmongUsMultiAgentEnv` **(Stretch / Multi-Agent Evaluation):** Steps all 5 slots (`P0`–`P4`) with arbitrary mixes of RL checkpoints, heuristic bots, and Bayes Net voters.
- **Strict Partial Observability (`obs` $\in \mathbb{R}^{108}$, documented by `OBS_SPEC`):**
  Constructed *exclusively* from `engine.get_observation(player_id)` (never reads hidden roles or off-vision positions):
  - Self & global state (`15`): normalized $(x, y, v_x, v_y)$, role, alive, doing task, task progress ratio, vision radius, `lights_out`, total tasks `/12`, alive `/5`, `map_time/180`, `round_time/180`, `round/5`.
  - Zone one-hot (`13`): 6 rooms + 7 corridors.
  - Cooldowns & affordances (`12`): emergency CD, meetings called, `can_report`, `can_call_meeting`, `can_start_task`, `near_lights_panel`; Impostor-only (0 for Crewmate): `kill_cd`, `vent_cd`, `sabotage_cd`, `can_kill`, `can_vent`, `can_sabotage`.
  - Objective vectors (`18`): relative $(dx, dy, d)$ + RRT\* heading $(u_x, u_y)$ toward nearest assigned incomplete task (or nearest vent), Electrical breaker panel, Emergency Button, and remaining personal tasks `/4`.
  - Other 4 players with memory (`4 × 9 = 36`): `is_alive`, `currently_visible`, `rel_dx`, `rel_dy`, `rel_vx`, `rel_vy`, `is_doing_task`, `last_seen_age_norm`, `saw_crime`.
  - Nearest visible body (`4`) + Meeting/suspicion context (`10`, including Bayesian suspicion summary when active).
- **Round Evidence & Recency Buffer (Feeds Tiers `E1`–`E4` + Forgetting):**
  During each round in `MAP` phase, `env.py` tracks strictly observable per-player events and timestamps (`t_observed`) from `get_observation(pid)` alone:
  - Last-seen proximity to discovered body / caller (`E1`)
  - Task-bar mismatch (`is_doing_task` observed while `tasks_completed_total` stalls) (`E2`)
  - Vent sighting (`SAW_VENT`) & location claim travel check (`E3`)
  - Visible witnesses, time alone, room transitions, chat/vouches/accusations (`E4`)
  At meeting time, ages $\Delta t_j = t_{\text{meeting}} - t_{\text{observed}}$ are passed cleanly to `AmongUsBayesNet.predict_meeting_posterior(..., tier=self.bayes_tier, evidence_ages=..., forgetting=self.forgetting_config)`.
- **Action Space Modes (`control_mode`):**
  - **`"hierarchical_rrt"` (MVP Default — `Discrete(15)` tactical actions + exact binary mask $m_t \in \{0,1\}^{15}$):**
    - `0`: `HOLD_IDLE` (stand still / continue active task or lights repair; variable mini-game duration handled inside `engine.py`)
    - `1`: `GO_NEAREST_TASK` (RRT\* to nearest incomplete assigned task)
    - `2`: `GO_LIGHTS_PANEL` (RRT\* to Electrical breaker when `lights_out == True`)
    - `3`: `GO_VISIBLE_BODY` (RRT\* to nearest visible dead body)
    - `4`: `GO_EMERGENCY_BUTTON` (RRT\* to Cafeteria button)
    - `5..9`: `PATROL_ROOM_0..4` (RRT\* to `Medbay`, `Admin`, `Storage`, `Reactor`, `Electrical`)
    - `10`: `STALK_OR_FLEE_PLAYER` (Crewmate: threat-penalized RRT\* escape route away from suspicious/nearest player; Impostor: stalk nearest Crewmate)
    - `11`: `INTERACT` (`E` key: report body / fix lights / start task / call emergency)
    - `12`: `KILL` (Impostor only; masked off for Crewmates)
    - `13`: `VENT` (Impostor only; masked off for Crewmates)
    - `14`: `SABOTAGE_LIGHTS` (Impostor only; masked off for Crewmates)
  - **`"raw_wasd"` (Ablation Mode — `Discrete(13)`):** `IDLE`, 8-way WASD, `INTERACT`, `KILL`, `VENT`, `SABOTAGE`.
- **Decision Interval (`frame_skip`):** Default `5` ticks (`0.5s`) in `hierarchical_rrt` mode (`PathFollower` executes 10 Hz WASD keys across sub-ticks, breaking early on arrival, phase transition, or task completion).
- **Meeting Resolution (`meeting_mode`):**
  - `"bayes_net"` **(MVP Primary for Experiment):** Resolves Quick Chat, computes tiered Bayesian posterior with forgetting (`bayes_tier` $\in \{1,2,3,4\}$), votes for $\arg\max_p P(\text{Imp}=p)$ if confidence exceeds $\tau$ else `SKIP`, and records per-step **voting accuracy** + meeting outcomes into `info`.
  - `"heuristic"` **(Unit-test / Map-only control):** Uses built-in bot chat/voting from [engine.py](engine.py).
- **Auditable Rewards (`RewardConfig` dataclass, logged in `info["reward_terms"]`):**
  - Terminal Win / Loss: `+10.0` / `-10.0`
  - Crewmate: `+2.0` personal task complete, `+0.02/tick` task channeling, `+1.0` fix lights, `+0.5` report body, `+2.0` correct Impostor vote/ejection, `-1.0` misvote / Crewmate ejected, `-2.0` killed/ejected, `-0.005/step`
  - Impostor *(Stretch)*: `+3.0` kill, `-1.0` witnessed-kill penalty, `+0.2` sabotage lights, `+0.5` survive meeting, `-3.0` ejected, `-0.003/step`

---

### Module 3: Tactical RL — From-Scratch Crewmate **A3C** (`a3c.py` + `train_a3c.py` + `test_a3c.py`)

- **Dependencies:** `env.py` + PyTorch (`torch`, `torch.multiprocessing`) — **zero external RL libraries**.
- **MVP Training Target:** Train **Crewmate A3C** against the **fixed built-in heuristic Impostor** across each Bayesian evidence tier (`bayes_tier` $\in \{1, 2, 3, 4\}$) so we directly measure how richer social evidence impacts Crewmate voting accuracy, win rate, and convergence speed. *(Impostor A3C & alternating self-play move to Stretch M7.)*
- **Network (`ActorCriticNet`):**
  - Shared trunk: `LayerNorm(108)` → `Linear(108, 128)` → `ReLU` → `Linear(128, 128)` → `ReLU` *(plus optional `GRUCell(128, 128)` flag `use_gru=True` for Stretch)*.
  - Actor head: `Linear(128, |A|)` → logits $z_t \in \mathbb{R}^{|\mathcal{A}|}$; Critic head: `Linear(128, 1)` → value $V_\phi(o_t) \in \mathbb{R}$.
  - **Exact Action Masking:**
    $$\tilde{z}_{t,a} = \begin{cases} z_{t,a} & m_{t,a} = 1 \\ -10^9 & m_{t,a} = 0 \end{cases}, \qquad \pi_\theta(a \mid o_t) = \text{softmax}(\tilde{z}_t)_a$$
- **Custom `SharedAdam`:** Subclasses `torch.optim.Optimizer`, pre-allocates and shares memory (`share_memory_()`) on `step`, `exp_avg` ($m_t$), and `exp_avg_sq` ($v_t$) tensors for lock-free async worker updates (top-level picklable for Windows `spawn` and Linux/Colab).
- **Asynchronous Worker Loop ($W = 4\text{--}8$ workers, rollout horizon $t_{\max} = 20$):**
  1. Pull global parameters: $\theta_{\text{local}} \leftarrow \theta_{\text{global}}$.
  2. Roll out $n \le t_{\max}$ steps collecting $(o_k, a_k, m_k, r_k, \log\pi(a_k|o_k), H_k, V(o_k))$.
  3. Bootstrap $R_n = 0$ if terminal else $V_\phi(o_n).\text{detach}()$.
  4. Backward $n$-step return & advantage for $k = n-1, \dots, 0$:
     $$R_k = r_k + \gamma R_{k+1}, \qquad A_k = R_k - V_\phi(o_k)$$
     *(Optional `gae_lambda` toggle for GAE($\lambda$) ablation.)*
  5. Exact A3C objective:
     $$\mathcal{L}_{\text{A3C}} = -\frac{1}{n}\sum_{k=0}^{n-1}\log\pi_\theta(a_k \mid o_k)\,\text{sg}(A_k) + \frac{c_v}{2n}\sum_{k=0}^{n-1}\big(R_k - V_\phi(o_k)\big)^2 - \frac{c_e}{n}\sum_{k=0}^{n-1}H\big(\pi_\theta(\cdot \mid o_k)\big)$$
     ($\gamma = 0.99$, $c_v = 0.5$, $c_e = 0.02 \to 0.005$, gradient norm clip $\|\nabla\|_2 \le 40.0$.)
  6. Run `loss.backward()` locally, transfer gradients to `global_net`, and step `SharedAdam`.
- **Convergence Telemetry Logged Every Episode (`metrics_log.csv`):**
  `global_steps`, `episode`, `bayes_tier`, `forgetting_lambda`, `episode_return`, `crewmate_win`, `win_reason`, `voting_accuracy`, `tasks_completed`, `steps_to_target_winrate`.

---

### Module 4: 4-Tier Social Deduction — From-Scratch **Naive Bayes + Bayesian Network with Forgetting** (`social_bayes.py` + `test_social_bayes.py`)

- **Dependencies:** `numpy` + Python stdlib (`csv`, `json`, `math`, `random`) — **zero `sklearn` / `pgmpy` black boxes**.
- **Strict Leakage Policy:** Drops `voted_for_impostor` unconditionally. Strict `E1`–`E4` tiers use strictly observable quantities during map/meeting play; omniscient `min_dist_to_body_last_seen` from offline CSVs is excluded unless explicitly flagged for offline post-game comparison.

#### Model 4A: `HybridNaiveBayes` (Baseline)

- **Discrete nodes** (`reported_body`, `task_bar_discrepancy`, `saw_vent`, `chat_type`, `logic_impossible_travel`, `logic_witness_contradiction`): Categorical MLE with Laplace smoothing $\alpha$:
  $$P(X_j = v \mid I = c) = \frac{N_{c,j,v} + \alpha}{N_c + \alpha |V_j|}$$
- **Continuous nodes** (`body_proximity`, `time_alone_ratio`, `avg_speed`, `idle_ratio`, `direction_change_rate`, `unique_witnesses_count`, `unique_rooms_visited`, `vouches_received`, `accusations_received`, `chat_rt_ms`, `vote_rt_ms`): Gaussian MLE with variance floor $\epsilon = 10^{-6}$:
  $$\log p(x_j \mid I = c) = -\tfrac{1}{2}\log\big(2\pi(\sigma_{c,j}^2 + \epsilon)\big) - \frac{(x_j - \mu_{c,j})^2}{2(\sigma_{c,j}^2 + \epsilon)}$$
- **Missing-Value Marginalization:** `NaN` or forgotten features contribute `0` to log-likelihood instead of distorting Gaussian stats.
- **Meeting-Level 1-Impostor Normalization:** Across alive candidates $\mathcal{C} = \mathcal{A} \setminus \{\text{self}\}$:
  $$P(\text{Impostor} = p \mid \mathbf{E}_{\mathcal{A}}) = \frac{\exp(\ell_p)}{\sum_{q \in \mathcal{C}} \exp(\ell_q)}$$

#### Model 4B: `AmongUsBayesNet` (4-Tier Causal DAG + Exact Variable Elimination + Forgetting)

```text
                                 [Tier E1]
                    ┌──► BodyProximity ──► ReportedBody
                    │
                    │            [Tier E2]
                    ├──► MovementProfile ──► TaskBarDiscrepancy
                    │
Impostor (I) ───────┼──► SawVent ──► LogicImpossibleTravel      [Tier E3]
                    │                    ▲
                    │            ┌───────┴─────────┐             [Tier E4]
                    ├──► ChatType ──► ChatRT       │
                    │       │                      ▼
                    └──► Isolation ──► WitnessCount ──► WitnessContradiction ──► AccusationsReceived ──► VoteRT
                                           │
                                           └──► VouchesReceived
```

- **Nested Tier Masking (`tier` $\in \{1, 2, 3, 4\}$):**
  At inference time, nodes outside the active tier (`E1` $\subset$ `E2` $\subset$ `E3` $\subset$ `E4`) are explicitly treated as unobserved and summed out cleanly by Variable Elimination on the single fitted DAG:
  - `tier=1 (E1)`: observes `{BodyProximity, ReportedBody}`
  - `tier=2 (E2)`: observes `E1` $\cup$ `{MovementProfile, TaskBarDiscrepancy}`
  - `tier=3 (E3)`: observes `E2` $\cup$ `{SawVent, LogicImpossibleTravel}`
  - `tier=4 (E4)`: observes `E3` $\cup$ all group alibi, witness, vouch/accusation, `ChatType`, `ChatRT`, `VoteRT` nodes
- **Leak-Free Discretization & CPT Learning (MLE + Dirichlet/Laplace $\alpha$):**
  Continuous features are binned via **training-fold quantiles only**. For every node $X_i$ with parents $\text{Pa}(X_i) = \mathbf{u}$:
  $$\hat{P}(X_i = x_i \mid \text{Pa}(X_i) = \mathbf{u}) = \frac{N(x_i, \mathbf{u}) + \alpha}{N(\mathbf{u}) + \alpha |X_i|}$$
- **Exact Inference via Variable Elimination (`Factor` class in pure NumPy):**
  1. Restrict CPT factors to observed (non-forgotten) evidence values $X_j = e_j$.
  2. Multiply factors and sum out unobserved, `NaN`, or tier-excluded variables to yield exact $P(I = c, \mathbf{e}_{\text{obs}})$.
  3. Normalize per-player $P(I = 1 \mid \mathbf{e})$ and meeting-level 1-Impostor posterior across $\mathcal{C}$.

#### Human-Like Forgetting Implementation (`ForgettingConfig`)

Real human Crewmates forget older observations as a round drags on. Every sighting or evidence node $X_j$ has an age at meeting time $\Delta t_j = t_{\text{meeting}} - t_{\text{observed}} \ge 0$ (in seconds).

Using standard **exponential decay**, the probability that a player still remembers an observation made $\Delta t_j$ seconds ago is:

$$p_{\text{keep}}(\Delta t_j) = e^{-\lambda\,\Delta t_j} \in (0, 1], \qquad \text{half-life } t_{1/2} = \frac{\ln 2}{\lambda}$$

- Setting $\lambda = 0$ disables forgetting ($p_{\text{keep}} = 1$, perfect-memory baseline).
- For example, with $t_{1/2} = 30\text{ s}$ ($\lambda \approx 0.0231\text{ s}^{-1}$), a sighting from `0s` ago has `100%` recall, `30s` ago has `50%`, and `60s` ago has `25%`.

**How it plugs into the Bayesian Network (zero extra math):** Before running Variable Elimination for a meeting, each piece of observed evidence $e_j$ is kept with probability $p_{\text{keep}}(\Delta t_j)$ (using a seeded RNG) and otherwise dropped as missing (`None`). Standard Variable Elimination automatically sums out any missing/forgotten nodes—no CPT modification required.

- **Explainability (`explain_prediction`):** Reports each node's raw age $\Delta t_j$, recall probability $p_{\text{keep}}(\Delta t_j)$, whether it was remembered or forgotten, and its exact CPT likelihood ratio $\hat{P}(x_i \mid \text{pa}, I=1) / \hat{P}(x_i \mid \text{pa}, I=0)$.

#### Frozen Interface Contract (`social_bayes.py`)

```python
@dataclass
class ForgettingConfig:
    decay_rate: float = 0.023  # lambda (per second); 0.0 disables forgetting (half-life = ln(2)/lambda)

class AmongUsBayesNet:
    def fit(self, rows: list[dict], alpha: float = 1.0) -> "AmongUsBayesNet": ...
    def predict_proba_row(
        self,
        row: dict,
        tier: int = 4,
        evidence_ages: dict[str, float] | None = None,
        forgetting: ForgettingConfig | None = None,
        rng: random.Random | None = None,
    ) -> float: ...
    def predict_meeting_posterior(
        self,
        meeting_rows: list[dict],
        self_player: str | None = None,
        tier: int = 4,
        evidence_ages_by_player: dict[str, dict[str, float]] | None = None,
        forgetting: ForgettingConfig | None = None,
        rng: random.Random | None = None,
    ) -> dict[str, float]: ...
    def explain_prediction(self, row: dict, tier: int = 4, evidence_ages=None, forgetting=None) -> list[dict]: ...
    def save(self, path: str) -> None: ...
    @classmethod
    def load(cls, path: str) -> "AmongUsBayesNet": ...
```

---

### Module 5: Human Data Collection (~200 Games) — Parallel Track

- Host multiplayer sessions with `python server.py` over local Wi-Fi/hotspot; filter out pre-rebalance test games (e.g., `20261124_175008_40bf`) during training.
- Run `python export_features.py` after each session to update `data/keystroke_trajectories.csv` and `data/meeting_features.csv`.
- Once ~200 games are collected, fit and save the human social model:
  ```bash
  python social_bayes.py --input data/meeting_features.csv --human-only --save models/human_bayes_net.json
  ```

---

### Module 6: Experimental Sweep (`E1`–`E4`), Ablations & Plots (`evaluate_experiment.py`)

Directly answers the Experimental Question across **5 random training seeds per condition**:

1. **Primary Sweep ($X \in \{E1, E2, E3, E4\}$):** Train Crewmate A3C + RRT\* under identical budget against the fixed heuristic Impostor using `bayes_tier = 1, 2, 3, 4`, measuring:
   - **Voting Accuracy** (correct Impostor vote % + Top-1 posterior accuracy)
   - **Crewmate Win Rate** (`IMPOSTOR_EJECTED` vs. `TASKS_COMPLETED` breakdown)
   - **Training Convergence Speed** (steps to target rolling return/win-rate + smoothed learning curves with mean $\pm$ std error bands)
2. **Forgetting Sweep Ablation:** On `E4`, sweep exponential `decay_rate` $\lambda \in \{0.0, 0.01, 0.023, 0.05\}$ (from perfect memory $\lambda = 0$ down to a ~14s half-life) to measure how sighting decay affects voting accuracy and win rate.
3. **Human Social Audit (`GroupKFold` by `game_id` on ~200 human games):** Compare `Logic Rules` vs. `HybridNaiveBayes` vs. `AmongUsBayesNet` (`E1`–`E4`) on ROC-AUC, PR-AUC, F1, Brier Score, Log-Loss, and Top-1 Meeting Identification Accuracy.
4. **Motion Planning Audit:** RRT\* collision rate (`0%` target), path length ratio vs. shortest doorway path, and replanning latency (ms).

---

### Module 7: Stretch Goals (Post-MVP Only)

- Train an adaptive Impostor A3C policy + alternating self-play against the MVP Crewmate checkpoint.
- Evaluate `GRUCell(128, 128)` recurrent A3C vs. feedforward A3C under heavy fog-of-war.
- Plug trained A3C + RRT\* + Bayesian Network Crewmates into [server.py](server.py) lobby slots so humans can play live against the AI.

---

## 5. Model Card — What Could Go Wrong?

If a game developer uses our RRT\* + A3C + Bayesian Network agents as a stand in for human players, they risk miscalibrating the game balance because our agents do not show actual human thinking, social persuasion, or error patterns. Unlike real players, who get distracted by mini games, panic during Lights Out, forget different sightings, and vote based on voice tone or social pressure, our agents follow generally near optimal collision free paths, finish tasks based on a variable timer, and perform probabilistic inference over structured Quick Chat templates (something which also varies from real games), which can overestimate human crewmate voting accuracy and task speed. In addition, A3C poses a problem where agents may discover weird rewardmaxxing strategies (such as hugging exact vision radii or camping doorway sightlines or walking on top of each agent) while missing exploits that creative human impostors use against a fixed policy baseline, and a Bayesian Network trained on a small playtest may absorb group specific habits that fail to generalize to broader desktop and mobile audiences. And so, developers should therefore use these agents only for early relative understanding of their game, never as a sole replacement for human beta testing.

*(Implementation note: `engine.py` explicitly models human-like mini-game timing variance via per-minigame randomized `TASK_DURATION_RANGES` and `LIGHTS_FIX_DURATION_RANGE`, while `social_bayes.py` models exponential sighting forgetting via `ForgettingConfig`, partially mitigating perfect-memory and fixed-timer artifacts while retaining the out-of-distribution risks noted above.)*

---

## 6. Per-Module Audit & Verification Checklists

| Module | Test File | Mandatory Passing Checks |
|---|---|---|
| **M1: RRT\*** | `test_motion_planner.py` | 100% of sampled path segments collision-free (`is_walkable`), connects every room pair across corridors, cost improves with rewiring (`RRT* <= RRT`), threat-avoidance routes around hazard zones, `PathFollower` reaches target inside `engine.py`. |
| **M2: RL Env** | `test_env.py` | Zero partial-observability leakage (mutating off-vision players/bodies changes `obs` by `0.0`), legal masks verified across all states, both `hierarchical_rrt` and `raw_wasd` modes + `bayes_tier=1..4` complete episodes cleanly, headless throughput benchmarked. |
| **M3: A3C** | `test_a3c.py` | Masked softmax gives exact `0.0` probability on illegal actions, $n$-step return/advantage numerical unit test, multi-worker `SharedAdam` weight-sync test on Windows `spawn`, Crewmate smoke training run logs finite losses & improving returns. |
| **M4: Social Bayes** | `test_social_bayes.py` | Every CPT sums to `1.0` ($\pm 10^{-12}$); Variable Elimination matches brute-force joint-table enumeration to $< 10^{-12}$ (including missing `NaN` nodes); progressive tiers `tier=1..4` strictly restrict active evidence nodes; exponential forgetting matches $\lambda = 0$ perfect memory when disabled, falls back to the prior as $\lambda \to \infty$ (all sightings dropped), and matches empirical $e^{-\lambda \Delta t}$ recall across trials; zero `game_id` leakage in `GroupKFold`; `--human-only` CLI verified. |
