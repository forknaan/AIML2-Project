# Mini-Among Us 2D: AI Architecture & Team Implementation Plan

This document specifies the finalized experimental question, MVP-first hybrid AI architecture (**RRT\*** + **Crewmate A2C** + **4-Tier Bayesian Network with MAP & LWS**), from-scratch **07-380** algorithms, dependency graph (parallel vs. sequential work), Model Card risk analysis, frozen module interfaces, and verification checklists for **Mini-Among Us 2D**.

Core game physics (including per-minigame variable timers `TASK_DURATION_RANGES` and `LIGHTS_FIX_DURATION_RANGE`), logging, and exports live in [engine.py](engine.py), [server.py](server.py), and [export_features.py](export_features.py). Baseline synthetic data lives in [data/synthetic/](data/synthetic/) (`1,000` headless bot games, used only for pipeline verification).

---

## 1. Finalized Experimental Question & MVP Scope

### Experimental Question

> *As we gradually increase the number of behavioral evidence nodes in our Bayesian Network, from tracking only dead-body proximity to adding task-bar discrepancies, vent sightings, and group alibis, what is the effect on the RL crewmate's voting accuracy, win rate, and training convergence speed?*

### Independent Variable ($X$): 4 Progressive Bayesian Evidence Tiers

| Tier | Active Evidence Subset | Auditable Features Fed to Bayesian Inference |
| :--- | :--- | :--- |
| **Tier 1 (`E1`)** | Dead-body proximity only | `body_proximity` (time-windowed proximity / last-seen body proximity from Crewmate observations), `reported_body` |
| **Tier 2 (`E2`)** | `E1` + Task-bar discrepancies | Adds `task_bar_discrepancy` (observed player channeling `is_doing_task` at/leaving a station while `tasks_completed_total` fails to increment) |
| **Tier 3 (`E3`)** | `E2` + Vent sightings | Adds `saw_vent` (witnessed `SAW_VENT` or accusation `reason == "SAW_VENT"`), `logic_impossible_travel` |
| **Tier 4 (`E4`)** | `E3` + Group alibis & social context | Adds `unique_witnesses_count`, `vouches_received`, `accusations_received`, `logic_witness_contradiction`, `chat_type` |

### Dependent Variables ($Y$)

1. **RL Crewmate Voting Accuracy:** Per-meeting fraction of Crewmates voting to eject the true Impostor + Top-1 meeting posterior accuracy.
2. **Crewmate Win Rate:** Total Crewmate win rate (`IMPOSTOR_EJECTED` + `TASKS_COMPLETED` breakdowns).
3. **A2C Training Convergence Speed:** Environment steps and episodes required for the Crewmate A2C policy to reach target rolling return and win-rate thresholds across `E1`–`E4`.

### MVP-First vs. Stretch Scope

* **MVP (Guaranteed End-to-End Result & Plots):** Train **Crewmate-only** **A2C + RRT\*** against the **fixed built-in heuristic Impostor** in [engine.py](engine.py), coupled during meetings to the **4-Tier Bayesian Network (MAP + LWS)**, and sweep Tiers `E1`–`E4` to answer the Experimental Question cleanly.
* **Stretch Goals (Module 7, Post-MVP):** Train an adaptive Impostor A2C policy + alternating self-play, add exponential-decay sighting forgetting to the Bayesian Network, and evaluate optional `MovementProfile` features in `E2`.

---

## 2. System Overview: Three-Layer Hybrid Agent

Rather than forcing one monolithic neural network to solve geometry, tactics, and social reasoning simultaneously, each AI agent integrates **three core 07-380 algorithms**:

| Layer | Question Answered | Core 07-380 Algorithm (From Scratch) | Engineering Glue (Non-Course Support) | Needs Human Data? |
| :--- | :--- | :--- | :--- | :--- |
| **1. Motion Planning (`motion_planner.py`)** | *How do I move collision-free from $(x, y)$ to target $(g_x, g_y)$?* | **RRT\*** (Pre-Fall-Break, Lec 4) | Pure-pursuit WASD tracker | **No** (uses `engine.py` map geometry) |
| **2. Tactical RL (`env.py` + `a2c.py`)** | *What high-level action or goal should I pursue right now?* | **A2C** (Advantage Actor-Critic, Post-Fall-Break, Lec 14) | Action masking | **No** (trains online vs. fixed heuristic Impostor first; self-play in Stretch) |
| **3. Social Deduction (`social_bayes.py`)** | *During a meeting, given what I observed, who is the Impostor?* | **4-Tier Bayesian Network** with **MAP estimation** (Dirichlet priors) & **Likelihood Weighted Sampling** (Pre-Fall-Break, Lec 8 & 11) | Quantile discretization, JSON serialization, exact inference unit-test reference | **Code & tests: No.** **Final human CPTs: Yes (~200 human games)** |

> **Why RRT\* instead of RL for low-level navigation?**
> Learning wall-sliding around 6 rooms and 7 narrow corridors via raw WASD RL wastes hundreds of thousands of gradient steps on pure geometry. Separating **RRT\*** (low-level collision-free pathing) from **A2C** (discrete tactical goal selection) lets A2C focus on strategy and reveals how richer Bayesian social evidence (`E1`–`E4`) affects convergence speed.

---

## 3. Dependency Graph & Parallel vs. Sequential Execution Plan

### Master Dependency DAG

```text
[DONE] engine.py (10 Hz physics, variable mini-game timers, LOS, collision, bots)
[DONE] export_features.py (23-col CSV extractor; extend with additive E2/E3 columns)
[DONE] data/synthetic/ (1,000 synthetic bot games)
        │
        ├──────────────────────────────┬──────────────────────────────┬──────────────────────────────┐
        ▼                              ▼                              ▼                              ▼
  [TRACK A - PARALLEL]          [TRACK B - PARALLEL]           [TRACK C - PARALLEL]          [TRACK D - PARALLEL]
  M1: motion_planner.py         M2: env.py (MVP Crewmate       M4: social_bayes.py           M5: Human Playtests
  From-scratch RRT* +           obs(112)/mask/rewards;         4-Tier Bayes Net (MAP +       Collect ~200 real
  WASD tracker + tests          mock/stub nav first)           LWS) + tests                  human games via
        │                              │                                                     server.py + export
        └──────────────┬───────────────┘                              │                              │
                       ▼                                              │                              │
        [SEQUENTIAL - DEPENDS ON M1 + M2 + M4]                        │                              │
        M2b: Wire RRT* + bayes_tier (E1..E4) + 4-dim suspicion        │                              │
             posterior into env.py ("tactical_rrt" action space)      │                              │
                       │                                              │                              │
                       ▼                                              ▼                              ▼
        [SEQUENTIAL - DEPENDS ON M2b]                  [SEQUENTIAL - DEPENDS ON M4 + M5]
        M3: a2c.py + train_a2c.py (MVP Crewmate)       M4b: Fit & Audit Social Bayes on ~200 Human Games
        From-scratch single-process A2C (N-step        (Learn human CPTs via MAP with informative Dirichlet
        returns) vs. fixed heuristic Impostor          priors, GroupKFold CV, LWS error)
                       │                                              │
                       └──────────────────────┬───────────────────────┘
                                              ▼
                       [SEQUENTIAL - MVP EVALUATION (DEPENDS ON M3 + M4b)]
                       M6: E1–E4 Experimental Sweep & Report Plots
                       • Feed human-trained Bayes Net posterior into env.py obs(112) + voting
                       • Sweep bayes_tier in {E1, E2, E3, E4}
                       • Measure Voting Accuracy, Win Rate, Convergence Speed & LWS error
                                              │
                                              ▼
                       [STRETCH - OPTIONAL POST-MVP (DEPENDS ON M6)]
                       M7: Impostor A2C, Alternating Self-Play, Exponential Forgetting & MovementProfile
```

### What Can Run in Parallel Right Now (Zero Blockers)

Four independent tracks can be developed **simultaneously**:

* **Track A (Motion Planning):** Build and test `motion_planner.py` (depends only on [engine.py](engine.py) geometry constants & `is_walkable`).
* **Track B (RL Env & A2C Core):** Build `env.py` observation/reward/mask logic and single-process `a2c.py` network + rollout loop (verified with a stub navigator first, then wired to Track A's `RRTStarPlanner`).
* **Track C (Social Bayes + `export_features.py` additive fields):** Build `social_bayes.py` (4-tier `AmongUsBayesNet` with MAP estimation, Likelihood Weighted Sampling, and `GroupKFold` evaluator) and verify on `data/synthetic/meeting_features.csv`.
* **Track D (Human Data Collection):** Host playtest sessions via [server.py](server.py) (full live games in `data/games_log.jsonl` + Fast-Forward Meeting Collector `/collector` in `data/fast_forward_games_log.jsonl`) to collect **~200 human meetings/games**, running `python export_features.py` after each session.

### What Must Be Sequential (Strict Dependencies)

1. **M2b (`env.py` tactical goal action space + tiered Bayes meetings)** waits for **M1 (`motion_planner.py`)** + **M4 (`social_bayes.py` interface)**.
2. **M3 (MVP Crewmate A2C training)** waits for **M2b**.
3. **M4b (Human CPT fitting via MAP & social analysis)** waits for **M4 (`social_bayes.py`)** + **M5 (~200 human games)**.
4. **M6 (Final `E1`–`E4` experimental sweep & plots)** waits for **M3** + **M4b**.
5. **M7 (Stretch: Impostor A2C, self-play, exponential forgetting, `MovementProfile`)** begins only after **M6** is complete.

---

## 4. Detailed Module Specifications & Literal Algorithms

### Module 1: Motion Planning with RRT\* (`motion_planner.py` + `test_motion_planner.py`)

* **Dependencies:** [engine.py](engine.py) (`WALKABLE_RECTS`, `ROOM_AABBS`, `CORRIDOR_AABBS`, `PLAYER_RADIUS`, `is_walkable`, `get_zone`, `VENTS`, `TASK_STATIONS`, `LIGHTS_PANEL_POS`, `EMERGENCY_BUTTON_POS`) + Python stdlib / `numpy` only.
* **Configuration Space ($\mathcal{C}_{\text{free}}$):**

$$
\mathcal{C}_{\text{free}} = \big\{(x, y) \in [0, 1200] \times [0, 800] \;\big\vert\; \text{is\_walkable}(x, y, r_{\text{plan}})\big\}
$$

where $r_{\text{plan}} = \text{PLAYER\_RADIUS} + \delta_{\text{margin}}$ (`14.0 + 4.0 = 18.0 px`, falling back to `14.0 px` if the start or goal is tight against a wall) so paths keep clearance from doorway corners.

#### Literal RRT\* Algorithm (Karaman & Frazzoli, 2011)

Given `start = (sx, sy)`, `goal = (gx, gy)`, optional dynamic threat circles `threats = [(tx, ty, radius, weight)]`, step size $\eta = 35.0\text{ px}$, iteration budget $N$ (e.g., `400` online), and goal bias $p_{\text{goal}} = 0.15$:

1. **Initialize tree:** $V = \{x_{\text{start}}\}$, $E = \emptyset$, $\text{cost}(x_{\text{start}}) = 0$, $\text{parent}(x_{\text{start}}) = \text{None}$.
2. **For** $i = 1, \dots, N$:
   * **SampleFree():** With probability $p_{\text{goal}}$, set $x_{\text{rand}} = x_{\text{goal}}$. Otherwise sample uniformly inside `WALKABLE_RECTS` weighted by rectangle area (avoids wasting ~65% of samples in non-walkable void space) and accept if `is_walkable(x_rand, r_plan)`.
   * **Nearest($V, x_{\text{rand}}$):** $x_{\text{nearest}} = \arg\min_{v \in V} \|v - x_{\text{rand}}\|_2$.
   * **Steer($x_{\text{nearest}}, x_{\text{rand}}, \eta$):** Move from $x_{\text{nearest}}$ toward $x_{\text{rand}}$ by $\min(\eta, \|x_{\text{rand}} - x_{\text{nearest}}\|_2)$ to obtain $x_{\text{new}}$.
   * **CollisionFree($a, b$):** Sample points along segment $\overline{ab}$ every $\Delta s = 4.0\text{ px}$; valid iff every point satisfies `is_walkable(p, r_plan)` (prevents corner-cutting across AABB walls).
   * **EdgeCost($a, b$):**

$$
c(a, b) = \|b - a\|_2 + \sum_{(t, R, w) \in \text{threats}} w \cdot \text{overlap\_penalty}(\overline{ab}, t, R)
$$

   *(Zero threat penalty for standard shortest paths; positive penalty for Crewmates routing around suspicious players or Impostor escape routes avoiding visible Crewmates.)*

   * **Near($V, x_{\text{new}}$):** Compute shrinking RRT\* rewiring ball radius:

$$
r_n = \min\!\left(\gamma_{\text{RRT}^*} \sqrt{\frac{\log(|V| + 1)}{|V| + 1}},\; r_{\max}\right)
$$

   and collect $X_{\text{near}} = \{v \in V \mid \|v - x_{\text{new}}\|_2 \le r_n\}$.

   * **Choose Best Parent:**

$$
x_{\min} = \arg\min_{x \in X_{\text{near}} \cup \{x_{\text{nearest}}\},\; \text{CollisionFree}(x, x_{\text{new}})} \big(\text{cost}(x) + c(x, x_{\text{new}})\big)
$$

   Insert $x_{\text{new}}$ with parent $x_{\min}$ and $\text{cost}(x_{\text{new}}) = \text{cost}(x_{\min}) + c(x_{\min}, x_{\text{new}})$.

   * **Rewire Tree:** For every $x_{\text{near}} \in X_{\text{near}}$: if $\text{CollisionFree}(x_{\text{new}}, x_{\text{near}})$ and $\text{cost}(x_{\text{new}}) + c(x_{\text{new}}, x_{\text{near}}) < \text{cost}(x_{\text{near}})$, reassign $\text{parent}(x_{\text{near}}) \leftarrow x_{\text{new}}$ and propagate the cost delta down its subtree.
3. **Goal Connection:** Connect all $v \in V$ within $r_{\text{goal}}$ of $x_{\text{goal}}$ where `CollisionFree(v, x_goal)`, choose the minimum-cost terminal node, and backtrack parent pointers.

#### Engineering Support for Real-Time 10 Hz Execution (Non-Algorithm Glue)

* **Pure-Pursuit WASD Controller (`PathFollower`):** Advances waypoint index when within $16\text{ px}$ of the current waypoint, computes $(dx, dy)$ to the active lookahead waypoint, and converts it to 8-way `(w, a, s, d)` boolean keys matching `engine.step()`. Triggers replanning on goal change or off-path deviation $> 40\text{ px}$.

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

### Module 2: RL Environment Wrapper (`env.py` + `test_env.py`)

* **Dependencies:** [engine.py](engine.py) + `numpy` (+ `motion_planner.py` + `social_bayes.py` in M2b).
* **Primary Class (`MiniAmongUsEnv`):** Single-agent wrapper (`role_mode="crewmate"` as MVP default against fixed built-in heuristic Impostor, randomized across slots `P0`–`P4` each episode; supports `role_mode="impostor" | "both"` for Stretch self-play).
* **Strict Partial Observability (`obs` $\in \mathbb{R}^{112}$, documented by `OBS_SPEC`):**
  Built *exclusively* from `engine.get_observation(player_id)` and the agent's own belief state:
  * Self & global state (`15`): normalized $(x, y, v_x, v_y)$, role, alive, doing task, task progress ratio, vision radius, `lights_out`, total tasks `/12`, alive `/5`, `map_time/180`, `round_time/180`, `round/5`.
  * Zone one-hot (`13`): 6 rooms + 7 corridors.
  * Cooldowns & affordances (`12`): emergency CD, meetings called, `can_report`, `can_call_meeting`, `can_start_task`, `near_lights_panel`; Impostor-only (0 for Crewmate): `kill_cd`, `vent_cd`, `sabotage_cd`, `can_kill`, `can_vent`, `can_sabotage`.
  * Objective vectors (`18`): relative $(dx, dy, d)$ + RRT\* initial heading $(u_x, u_y)$ toward nearest assigned task (or nearest vent), Electrical breaker panel, Emergency Button, and remaining personal tasks `/4`.
  * Other 4 players with short-term spatial memory (`4 x 9 = 36`): `is_alive`, `currently_visible`, `rel_dx`, `rel_dy`, `rel_vx`, `rel_vy`, `is_doing_task`, `last_seen_age_norm`, `saw_crime`.
  * Bayes Net suspicion posterior (`4`): posterior probability $P(\text{Impostor} = p \mid \mathbf{e})$ for each of the other 4 players from the most recent meeting (`AmongUsBayesNet`), initialized to uniform $1/|\mathcal{C}|$ before Meeting 1. This lets the A2C policy condition map tactics (e.g., routing away from highly suspected players or triggering emergency meetings) on social beliefs.
  * Nearest visible body (`4`) + Meeting context (`10`).
* **Round Evidence Buffer (Feeds Tiers `E1`–`E4`):**
  During each round in `MAP` phase, `env.py` records strictly observable per-player events from `get_observation(pid)`:
  * Last-seen proximity to discovered body / caller (`E1`)
  * Task-bar discrepancy (`is_doing_task` completion/drop observed inside vision while `tasks_completed_total` fails to increment; leaving line-of-sight cancels observation without flagging innocent teammates) (`E2`)
  * Vent sighting (`SAW_VENT`) & location claim travel check (`E3`)
  * Visible witnesses, isolation ratio, room transitions, Quick Chat, vouches/accusations (`E4`)
  At meeting time, the collected round evidence is passed to `AmongUsBayesNet.predict_meeting_posterior(..., tier=self.bayes_tier)`.
* **Action Space (`"tactical_rrt"` — `Discrete(15)` high-level tactical goals + exact binary mask $m_t \in \{0,1\}^{15}$):**
  * `0`: `HOLD_IDLE` (stand still / continue active task channel or lights repair; variable mini-game duration handled in `engine.py`)
  * `1`: `GO_NEAREST_TASK` (RRT\* to nearest incomplete task — or nearest task station to fake as Impostor; automatically triggers `interact` and holds stationary once in station range to complete the task cleanly)
  * `2`: `GO_LIGHTS_PANEL` (RRT\* to Electrical breaker when `lights_out == True`; automatically triggers `interact` and holds stationary once inside breaker range)
  * `3`: `GO_VISIBLE_BODY` (RRT\* to nearest visible dead body; automatically triggers `interact` once in report range)
  * `4`: `GO_EMERGENCY_BUTTON` (RRT\* to Cafeteria button)
  * `5..9`: `PATROL_ROOM_0..4` (RRT\* to `Medbay`, `Admin`, `Storage`, `Reactor`, `Electrical`; also serves as escape room selection and cancels channeling if fleeing)
  * `10`: `STALK_OR_FLEE_PLAYER` (Crewmate: threat-penalized RRT\* escape route away from nearest visible or highest-suspicion player; Impostor: RRT\* toward nearest visible Crewmate)
  * `11`: `INTERACT` (`E` key: report / fix lights / start task / call emergency)
  * `12`: `KILL` (Impostor only, masked off unless `can_kill_target is not None`)
  * `13`: `VENT` (Impostor only, masked off unless `can_vent == True`)
  * `14`: `SABOTAGE_LIGHTS` (Impostor only, masked off unless `can_sabotage == True`)
  * **Decision Interval (`frame_skip`):** Default `5` ticks (`0.5s`) in `tactical_rrt` mode (`PathFollower` outputs smooth 10 Hz WASD keys across sub-ticks, breaking early on arrival, phase change, kill, or task completion). While a Crewmate has `is_doing_task=True`, `get_action_mask` also focuses exploration on finishing the task (`HOLD_IDLE` / `GO_NEAREST_TASK`) or aborting for emergencies (`lights_out`, `visible_bodies`, `visible_players`).
* **Meeting Resolution (`meeting_mode`):**
  * `"bayes_net"` **(MVP Primary for Experiment — Two-Pass Bayes-Guided Discussion & Voting, `teammates_use_bayes=True`):**
    1. **Discussion pass (before voting):** Before players vote, calls `social_bayes.AmongUsBayesNet.choose_meeting_chat(...)` (which runs Pass 1 `predict_meeting_posterior(...)` on the active `bayes_tier` $\in \{1, 2, 3, 4\}$ using only the map-phase clues collected so far, leaving chat/vouch/accusation nodes unobserved) so the agent generates structured Quick Chat directly from Bayesian inference: `ACCUSE` a witnessed killer/venter (`SAW_KILL` / `SAW_VENT`) or top high-suspicion suspect, `VOUCH` for a low-suspicion player seen in a room, or honestly `CLAIM_LOC` / `PASS`. When `teammates_use_bayes=True`, each alive Crewmate teammate maintains an isolated per-player partial-observability tracker and uses the same active-tier Bayesian chat & vote pipeline (isolated from `obs(112)`) so cooperative team voting reflects `E1`–`E4` evidence rather than `choose_bot_vote` random skipping.
    2. **Voting pass (after everyone speaks):** Re-runs `social_bayes.AmongUsBayesNet.predict_meeting_posterior(...)` using Likelihood Weighted Sampling on the active `bayes_tier` with the completed meeting's chat, witness-contradiction, vouch, and accusation clues included, updates the agent's 4-dim suspicion posterior for the next round, votes for $\arg\max_p P(\text{Imp}=p)$ if confidence $\ge \tau$ else `SKIP`, and logs per-step **voting accuracy** in `info`.
  * `"heuristic"` **(Unit-test / Map-only control):** Uses built-in bot chat/voting from [engine.py](engine.py).
* **Dense Reward Shaping (`RewardConfig` dataclass, logged in `info["reward_terms"]`):**
  * Terminal Win / Loss: `+10.0` / `-10.0`
  * Crewmate: `+2.0` personal task complete, `+0.02/tick` channeling progress, `+1.0` fix lights, `+0.5` report body, `+2.0` correct Impostor vote/ejection, `-1.0` misvote / Crewmate ejected, `-2.0` killed/ejected, `-0.005/step`
  * Impostor *(Stretch)*: `+3.0` kill, `-1.0` witnessed-kill penalty, `+0.2` sabotage lights, `+0.5` survive meeting, `-3.0` ejected, `-0.003/step`

---

### Module 3: Tactical RL: From-Scratch Crewmate **A2C** (`a2c.py` + `train_a2c.py` + `test_a2c.py`)

* **Dependencies:** `env.py` + PyTorch (`torch`). Single-process, zero external RL libraries.
* **MVP Training Target:** Train **Crewmate A2C** against the **fixed built-in heuristic Impostor** across each Bayesian evidence tier (`bayes_tier` $\in \{1, 2, 3, 4\}$) to measure how richer social evidence impacts voting accuracy, win rate, and convergence speed. *(Impostor A2C & self-play are deferred to Stretch Module 7.)*
* **Network (`ActorCriticNet`):**
  * Shared trunk: `LayerNorm(112)` $\to$ `Linear(112, 128)` $\to$ `ReLU` $\to$ `Linear(128, 128)` $\to$ `ReLU`.
  * Actor head: `Linear(128, |A|)` $\to$ raw logits $z_t \in \mathbb{R}^{|\mathcal{A}|}$; Critic head: `Linear(128, 1)` $\to$ value $V_\phi(o_t) \in \mathbb{R}$.
  * **Exact Action Masking:**

$$
\tilde{z}_{t,a} = \begin{cases} z_{t,a} & m_{t,a} = 1 \\ -10^9 & m_{t,a} = 0 \end{cases}, \qquad \pi_\theta(a \mid o_t) = \text{softmax}(\tilde{z}_t)_a
$$

* **Single-Process Rollout Loop (rollout horizon $t_{\max} = 20$, standard `torch.optim.Adam`, `lr = 1e-3` with per-rollout advantage normalization):**
  1. Roll out $n \le t_{\max}$ steps storing $(o_k, a_k, m_k, r_k, \log\pi(a_k|o_k), H_k, V(o_k))$.
  2. Bootstrap $R_n = 0$ if terminal else $V_\phi(o_n).\text{detach}()$.
  3. Backward $n$-step return & advantage for $k = n-1, \dots, 0$ (standardized per rollout when $n > 1$):

$$
R_k = r_k + \gamma R_{k+1}, \qquad A_k = R_k - V_\phi(o_k)
$$

  4. Exact A2C objective ($\gamma = 0.99$, $c_v = 0.5$, $c_e = 0.02 \to 0.005$, gradient norm clip $\|\nabla\|_2 \le 40.0$):

$$
\mathcal{L}_{\text{A2C}} = -\frac{1}{n}\sum_{k=0}^{n-1}\log\pi_\theta(a_k \mid o_k)\,\text{sg}(A_k) + \frac{c_v}{2n}\sum_{k=0}^{n-1}\big(R_k - V_\phi(o_k)\big)^2 - \frac{c_e}{n}\sum_{k=0}^{n-1}H\big(\pi_\theta(\cdot \mid o_k)\big)
$$

  5. Run `optimizer.zero_grad()`, `loss.backward()`, gradient norm clipping, and `optimizer.step()`.
* **Convergence Telemetry Logged Every Episode (`metrics_log.csv`):**
  `global_steps`, `episode`, `bayes_tier`, `episode_return`, `crewmate_win`, `win_reason`, `voting_accuracy`, `tasks_completed`, `steps_to_target_winrate`. Both `train_a2c` and `evaluate_policy` enforce wall-clock progress heartbeats (`log_interval_sec=20.0`, `flush=True`) alongside episode-based `log_every`, ensuring Google Colab long runs emit visible updates well within `< 30` seconds even on CPU.
* **Notebook Execution Modes (`Mini_Among_Us_Project_Colab.ipynb`):**
  Default **`LONG_RUN = False`** and **`MOUNT_GOOGLE_DRIVE = False`** load the repository's committed `models/human_bayes_net.json` and pre-trained `results/e1_e4_sweep_v3/` checkpoints, running a fast live train + held-out test pass across all tiers (`< 2` min with zero Drive permissions needed). Switching **`LONG_RUN = True`** retrains `E1`–`E4` from scratch with `resume=False` and `<= 20s` heartbeat progress logging.

---

### Module 4: 4-Tier Social Deduction: **Bayesian Network** (`social_bayes.py` + `test_social_bayes.py`)

* **Dependencies:** `numpy` + Python stdlib (`csv`, `json`, `math`, `random`). Zero `sklearn` / `pgmpy` black boxes.
* **Strict Leakage Policy:** Drops `voted_for_impostor` unconditionally; default `strict_partial_obs=True` also excludes omniscient `min_dist_to_body_last_seen` (kept only for optional post-game offline audit).

#### `AmongUsBayesNet` (Primary Model: 4-Tier Causal DAG + MAP + LWS, Lec 8 & 11)

```text
                                 [Tier E1]
                    ┌──► BodyProximity ──► ReportedBody
                    │
                    │            [Tier E2]
                    ├──► TaskBarDiscrepancy
                    │
Impostor (I) ───────┼──► SawVent ──► LogicImpossibleTravel      [Tier E3]
                    │                    ▲
                    │            ┌───────┴─────────┐             [Tier E4]
                    ├──► ChatType                  │
                    │       │                      ▼
                    ├──► Isolation ──► WitnessCount ──► WitnessContradiction ──► AccusationsReceived
                    │                      │
                    └──────────────────────┴──────────► VouchesReceived
```

*(12 nodes, 19 directed edges; `Impostor (I)` also connects directly to `ReportedBody`, `LogicImpossibleTravel`, `WitnessCount`, `WitnessContradiction`, `VouchesReceived`, and `AccusationsReceived` as defined by `PARENTS` in [social_bayes.py](social_bayes.py).)*

* **Documented Audit Refinements (`social_bayes.py`):**
  1. **Strictly-positive `BodyProximity` tertiles & flat `ReportedBody | None` prior:** `_fit_quantiles` filters out exact reporters (`body_proximity == 0.0`) before computing `[q33, q67]` so `Close` (`0.0 <= bp <= q33`) captures non-reporting near-body suspects instead of collapsing onto `0.0`; `ReportedBody | None` falls back to flat `default_alpha=1.0` because Emergency Meeting callers have `body_proximity = -1.0`.
  2. **Eliminate Tier `E4` d-separation on `VouchesReceived`:** Adding `Impostor -> VouchesReceived` (Pearl, 1988; 19 edges total) with mild Dirichlet priors prevents `WitnessCount` from d-separating `VouchesReceived` from `Impostor` inside Tier `E4`.
  3. **Unweighted deterministic logic flags (`unweighted_logic_nodes: bool = True`):** When `sample_weights` / `--human-weight` upweights human rows on behavioral/social nodes, deterministic physics/logic flags (`UNWEIGHTED_LOGIC_NODES = {"LogicImpossibleTravel", "WitnessContradiction"}`) retain unit (`1.0`) weights so occasional human Quick Chat dropdown misclicks cannot invert their CPT likelihood ratios.

* **Nested Evidence Tiers (`tier` $\in \{1, 2, 3, 4\}$):**
  At inference time, nodes outside the active tier (`E1` $\subset$ `E2` $\subset$ `E3` $\subset$ `E4`) are treated as unobserved and forward-sampled naturally inside Likelihood Weighted Sampling:
  * `tier=1 (E1)`: observes `{BodyProximity, ReportedBody}`
  * `tier=2 (E2)`: observes `E1` $\cup$ `{TaskBarDiscrepancy}`
  * `tier=3 (E3)`: observes `E2` $\cup$ `{SawVent, LogicImpossibleTravel}`
  * `tier=4 (E4)`: observes `E3` $\cup$ all group alibi, witness, vouch/accusation, and `ChatType` nodes

> **Caveat (Why `MovementProfile` is deferred to Stretch):** Two issues make `MovementProfile` (`avg_speed`, `idle_ratio`, `direction_change_rate`, `unique_rooms_visited`) risky for MVP `E2`:
>
> 1. **Small-dataset CPT overfitting (~200 human games):** With only ~200 games, adding four continuous movement statistics spreads limited data across more CPT states, increasing the risk of sparse or noisy estimates that overfit (or fall back heavily on MAP priors) rather than keeping `E2` focused on the cleaner `task_bar_discrepancy` signal.
> 2. **Human-to-RRT\* movement mismatch:** Humans hesitate, pause, jitter, and wander, whereas an A2C agent following RRT\* waypoints moves along crisp, steady paths with minimal idling or random direction changes. Fitting `MovementProfile` CPTs on human logs and plugging them into A2C rollouts makes those features out-of-distribution at evaluation time—unlike `task_bar_discrepancy`, which transfers cleanly across humans and bots.

* **Leak-Free Discretization:** Continuous features binned into interpretable states (`Low/Med/High`, `Fast/Med/Slow`) using **training-fold quantiles only**.

* **CPT Parameter Learning via MAP Estimation with Informative Dirichlet Priors (Lec 8):**
  Even with ~200 human games, conditioning on multiple parent variables can leave some CPT cells sparse. To avoid overfitting or zero-probability entries, CPT parameters are shared across all player slots and estimated via **MAP with Dirichlet priors** $\text{Dir}(\boldsymbol{\alpha}_{\mathbf{u}})$:

$$
\hat{P}_{\text{MAP}}(X_i = x_i \mid \text{Pa}(X_i) = \mathbf{u}) = \frac{N(x_i, \mathbf{u}) + \alpha_{x_i, \mathbf{u}}}{N(\mathbf{u}) + \sum_{x' \in \text{Val}(X_i)} \alpha_{x', \mathbf{u}}}
$$

  where uniform pseudocounts ($\alpha_{x_i, \mathbf{u}} = \alpha$) act as a flat Dirichlet prior (equivalent to Laplace smoothing), and domain-informed pseudocounts (e.g., higher prior probability that an Impostor triggers `SawVent`, `TaskBarDiscrepancy`, `LogicWitnessContradiction`, or `LogicImpossibleTravel`) regularize sparse parent configurations. Every learned CPT is exportable as JSON or a Markdown table for auditing.

* **Primary Inference via Likelihood Weighted Sampling (Lec 11):**
  Given retained evidence $\mathbf{e}$ (after tier filtering and omitting any `NaN` fields) and sample budget $M$ (default $M = 2000$):
  1. For each sample $m = 1, \dots, M$, initialize weight $w^{(m)} = 1$.
  2. Iterate through nodes $X_i$ in topological order of the DAG:
     * **If $X_i$ is observed ($X_i = e_i$):** fix $x_i^{(m)} = e_i$ and update the importance weight:

$$
w^{(m)} \leftarrow w^{(m)} \cdot \hat{P}_{\text{MAP}}\big(X_i = e_i \mid \text{Pa}(X_i) = \text{pa}_i^{(m)}\big)
$$

     * **If $X_i$ is unobserved (including query $I$, tier-excluded, or `NaN` nodes):** sample $x_i^{(m)} \sim \hat{P}_{\text{MAP}}\big(X_i \mid \text{Pa}(X_i) = \text{pa}_i^{(m)}\big)$.
  3. Compute the weighted posterior estimate:

$$
\hat{P}_{\text{LWS}}(I = 1 \mid \mathbf{e}) = \frac{\sum_{m=1}^{M} w^{(m)}\,\mathbf{1}[I^{(m)} = 1]}{\sum_{m=1}^{M} w^{(m)}}
$$

  4. Normalize individual posteriors across alive candidates $\mathcal{C} = \mathcal{A} \setminus \{\text{self}\}$ to form the meeting-level 1-Impostor distribution (and the 4-dim suspicion vector passed to `env.py`).

* **Exact Ground-Truth Verification Reference:** Implement a compact exact inference check (exact joint enumeration / Variable Elimination) inside `social_bayes.py` solely as a unit-test and report diagnostic to verify that LWS is unbiased and to plot LWS absolute error vs. sample count $M \in \{100, 500, 2000, 10000\}$.

#### Frozen Interface Contract (`social_bayes.py`)

```python
class AmongUsBayesNet:
    def fit(
        self,
        rows: list[dict],
        priors: dict | None = None,
        default_alpha: float = 1.0,
    ) -> "AmongUsBayesNet": ...
    def predict_proba_row(
        self,
        row: dict,
        tier: int = 4,
        method: str = "lws",
        n_samples: int = 2000,
        seed: int | None = None,
    ) -> float: ...
    def predict_meeting_posterior(
        self,
        meeting_rows: list[dict],
        self_player: str | None = None,
        tier: int = 4,
        method: str = "lws",
        n_samples: int = 2000,
        seed: int | None = None,
    ) -> dict[str, float]: ...
    def choose_meeting_chat(
        self,
        meeting_rows: list[dict],
        self_player: str,
        tier: int = 4,
        method: str = "lws",
        n_samples: int = 2000,
        seed: int | None = None,
        sightings: list[dict] | None = None,
        seen_rooms: dict[str, str] | None = None,
        self_room: str | None = None,
        time_window: str | None = None,
        accuse_threshold: float = 0.45,
        vouch_threshold: float = 0.18,
    ) -> dict[str, Any]: ...
    def save(self, path: str) -> None: ...
    @classmethod
    def load(cls, path: str) -> "AmongUsBayesNet": ...
```

---

### Module 5: Human Data Collection (~200 Games) (Parallel Track)

* Host multiplayer sessions with `python server.py` over local Wi-Fi/hotspot (`/` logs full 10 Hz games to `data/games_log.jsonl`; `/collector` logs rapid partial-observability meeting decisions to `data/fast_forward_games_log.jsonl`); filter out pre-rebalance test games (e.g., `20261124_175008_40bf`) during training.
* Target **~200 completed human games / meeting scenarios**. Because conditioning on multiple parent variables in `AmongUsBayesNet` can still leave rare CPT cells sparse, parameter sharing across player slots and MAP estimation with informative Dirichlet priors keep CPT estimates well-calibrated.
* Run `python export_features.py` after each session to update `data/keystroke_trajectories.csv`, `data/meeting_features.csv`, `data/fast_forward_meeting_features.csv`, and `data/human_meeting_features_combined.csv` (or `data/meeting_features.csv` if no fast-forward log exists yet).
* Fit and save the human social model on the combined human meeting dataset:

```bash
python social_bayes.py --input data/human_meeting_features_combined.csv --human-only --save models/human_bayes_net.json
```

---

### Module 6: Experimental Sweep (`E1`–`E4`), Ablations & Plots (`evaluate_experiment.py`)

Directly answers the Experimental Question across **5 random training seeds per condition**:

1. **Primary Sweep ($X \in \{E1, E2, E3, E4\}$):** Train Crewmate A2C + RRT\* under identical budget against the fixed heuristic Impostor using `bayes_tier = 1, 2, 3, 4`, measuring:
   * **Voting Accuracy** (correct Impostor vote % + Top-1 posterior accuracy)
   * **Crewmate Win Rate** (`IMPOSTOR_EJECTED` vs. `TASKS_COMPLETED` breakdown)
   * **Training Convergence Speed** (steps to target rolling return/win-rate + smoothed learning curves with mean $\pm$ std error bands)
2. **Human Social Audit (`GroupKFold` by `game_id` on ~200 human games):** Evaluate `AmongUsBayesNet` (LWS across `E1`–`E4`) on **ROC-AUC, PR-AUC, F1, Brier Score, Log-Loss, and Top-1 Meeting Identification Accuracy**, plus an LWS convergence plot against the exact inference reference and printed human MAP CPT tables.
3. **Motion Planning Audit:** RRT\* collision rate (`0%` target), path length ratio vs. shortest doorway path, and replanning latency (ms).
4. **Live Replay & Colab Visualization (`simulate_replay_game`, `render_replay_html`):** Generates full 5 Hz game trajectories + Option B two-pass meeting transcripts and renders an interactive 60 FPS HTML5 Canvas replay viewer (auto-playing map sprites, vision radius, lights sabotage alerts, live suspicion bars, and Quick Chat log) inline inside Google Colab.

---

### Module 7: Stretch Goals (Post-MVP Only)

* **Adaptive Impostor A2C + Alternating Self-Play:** Train an adaptive Impostor A2C policy against the MVP Crewmate checkpoint (reusing `MiniAmongUsEnv` by plugging in a frozen opponent policy checkpoint).
  * *Why deferred:* Follows professor feedback to get a simpler single-agent Crewmate pipeline working reliably against a fixed heuristic Impostor before introducing the non-stationarity and extra training overhead of dual-policy self-play. The `env.py` Impostor hooks remain in place so self-play can be enabled later without refactoring.
* **Exponential-Decay Sighting Forgetting:** Add `ForgettingConfig`, evidence-age tracking, and a $\lambda$-sweep ablation on `E4` to model how older sightings fade before a meeting.
  * *Why deferred:* Not a core 07-380 algorithm and outside the `E1`–`E4` experimental question; implementing it in MVP requires extra timestamp/age plumbing across `export_features.py`, `env.py`, and `social_bayes.py` plus a separate hyperparameter sweep to run and explain. Deferring it keeps MVP focused while leaving perfect memory as an honest limitation in the Model Card.
* **Optional `MovementProfile` Features in `E2`:** Evaluate `avg_speed`, `idle_ratio`, `direction_change_rate`, and `unique_rooms_visited` as an additional `E2` node.
  * *Why deferred / caveat:* With ~200 human games, adding four continuous movement statistics risks sparse, overfitted CPT cells (or heavy reliance on MAP priors); furthermore, human movement (hesitating, pausing, jittering) differs sharply from smooth RRT\* waypoint following, so human-fitted movement CPTs would be out-of-distribution during live A2C rollouts.

---

## 5. Model Card — What Could Go Wrong?

If a game developer uses our RRT\* + A2C + Bayesian Network agents as a stand in for human players, they risk miscalibrating the game balance because our agents do not show actual human thinking, social persuasion, or error patterns. Unlike real players, who get distracted by mini games, panic during Lights Out, forget different sightings, and vote based on voice tone or social pressure, our agents follow generally near optimal collision free paths, finish tasks based on a variable timer, and perform probabilistic inference over structured Quick Chat templates (something which also varies from real games), which can overestimate human crewmate voting accuracy and task speed. In addition, A2C poses a problem where agents may discover weird rewardmaxxing strategies (such as hugging exact vision radii or camping doorway sightlines or walking on top of each agent) while missing exploits that creative human impostors use against a fixed policy baseline, and a Bayesian Network trained on a small playtest may absorb group specific habits that fail to generalize to broader desktop and mobile audiences. And so, developers should therefore use these agents only for early relative understanding of their game, never as a sole replacement for human beta testing.

*(Implementation note: `engine.py` models human-like mini-game timing variance via per-minigame randomized `TASK_DURATION_RANGES` and `LIGHTS_FIX_DURATION_RANGE`, while exponential sighting forgetting is deferred to Stretch Module 7, leaving perfect-memory and out-of-distribution risks as documented limitations.)*

---

## 6. Per-Module Audit & Verification Checklists

| Module | Test File | Mandatory Passing Checks |
| :--- | :--- | :--- |
| **M1: RRT\*** | `test_motion_planner.py` | 100% of sampled path segments collision-free (`is_walkable`), connects every room pair across corridors, cost improves with rewiring (`RRT* <= RRT`), threat-avoidance routes around hazard zones, `PathFollower` reaches target inside `engine.py`. |
| **M2: RL Env** | `test_env.py` | Zero partial-observability leakage (mutating off-vision players/bodies changes `obs` by `0.0`), 4-dim suspicion posterior updates cleanly after meetings, legal masks verified across all states, `tactical_rrt` mode + `bayes_tier=1..4` complete episodes cleanly, headless throughput benchmarked. |
| **M3: A2C** | `test_a2c.py` | Masked softmax gives exact `0.0` probability on illegal actions, $n$-step return/advantage numerical unit test, Crewmate smoke training run logs finite losses & improving returns. |
| **M4: Social Bayes** | `test_social_bayes.py` | Every MAP CPT sums to `1.0` ($\pm 10^{-12}$) and handles unseen parent states via Dirichlet priors; LWS posterior converges to exact enumeration/VE reference within tolerance as $M$ grows (including missing `NaN` nodes); progressive tiers `tier=1..4` strictly restrict active evidence nodes; zero `game_id` leakage in `GroupKFold`; `--human-only` CLI verified. |

---

## 7. References & Citations

Full file-to-source attributions and library references are maintained in **[REFERENCES.md](REFERENCES.md)**:

- **Game Environment & Geometry:** Innersloth LLC (2018), *Among Us*; Liang & Barsky (1984), "A New Concept and Method for Line Clipping", *ACM TOG* 3(1), 1–22; Cormen et al. (2009), *Introduction to Algorithms* (3rd ed.), MIT Press.
- **Motion Planning & Control (`motion_planner.py`):** Karaman & Frazzoli (2011), "Sampling-based Algorithms for Optimal Motion Planning", *IJRR* 30(7), 846–894; LaValle (1998), *Tech Report TR 98-11*; Coulter (1992), *CMU-RI-TR-92-01* (Pure Pursuit); Ericson (2004), *Real-Time Collision Detection*.
- **Tactical RL (`env.py`, `a2c.py`):** Mnih et al. (2016), "Asynchronous Methods for Deep Reinforcement Learning", *ICML* (A2C/A3C); Sutton & Barto (2018), *Reinforcement Learning: An Introduction* (2nd ed.); Huang & Ontañón (2022), "A Closer Look at Invalid Action Masking in Policy Gradient Algorithms", *FLAIRS-35*.
- **Probabilistic Social Deduction (`social_bayes.py`):** Pearl (1988), *Probabilistic Reasoning in Intelligent Systems*; Koller & Friedman (2009), *Probabilistic Graphical Models* (MAP Ch. 17, LWS Ch. 12); Russell & Norvig (2020), *Artificial Intelligence: A Modern Approach* (4th ed.); Fung & Chang (1990) & Shachter & Peot (1990), *UAI 5* (Likelihood Weighting); Brier (1950); Fawcett (2006); Davis & Goadrich (2006).
- **Model Reporting & Course Materials:** Mitchell et al. (2019), "Model Cards for Model Reporting", *ACM FAT\* 2019*; CMU 07-380 Course Lectures (Lec 4, 8, 11, 14).
- **AI Assistance Disclosure:** AI coding assistants (Google Antigravity / Gemini) assisted with code, tests, notebooks, and documentation; every external algorithm and dependency is documented and cited above.
