# Mini-Among Us 2D: AI Architecture & Team Implementation Plan

This document specifies the finalized experimental question, MVP-first hybrid AI architecture (**RRT\*** + **Crewmate A3C** + **4-Tier Bayesian Network with MAP, LWS & Exponential Forgetting**), from-scratch **07-380** algorithms, dependency graph (parallel vs. sequential work), Model Card risk analysis, frozen module interfaces, and verification checklists for **Mini-Among Us 2D**.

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
| **Tier 4 (`E4`)** | `E3` + Group alibis & social context | Adds `unique_witnesses_count`, `vouches_received`, `accusations_received`, `logic_witness_contradiction`, `chat_type`, plus human timing (`chat_rt_ms`, `vote_rt_ms`) |

### Dependent Variables ($Y$)

1. **RL Crewmate Voting Accuracy:** Per-meeting fraction of Crewmates voting to eject the true Impostor + Top-1 meeting posterior accuracy.
2. **Crewmate Win Rate:** Total Crewmate win rate (`IMPOSTOR_EJECTED` + `TASKS_COMPLETED` breakdowns).
3. **A3C Training Convergence Speed:** Environment steps and episodes required for the Crewmate A3C policy to reach target rolling return and win-rate thresholds across `E1`–`E4`.

### MVP-First vs. Stretch Scope

* **MVP (Guaranteed End-to-End Result & Plots):** Train **Crewmate-only** **A3C + RRT\*** against the **fixed built-in heuristic Impostor** in [engine.py](engine.py), coupled during meetings to the **4-Tier Bayesian Network (MAP + LWS + Exponential Forgetting)**, and sweep Tiers `E1`–`E4` (plus forgetting decay $\lambda$) to answer the Experimental Question cleanly.
* **Stretch Goals (Module 7, Post-MVP):** Train an adaptive Impostor A3C policy + alternating self-play, evaluate optional `GRUCell` recurrent memory in A3C, and plug trained agents into [server.py](server.py) lobby slots for live human play.

---

## 2. System Overview: Three-Layer Hybrid Agent

Rather than forcing one monolithic neural network to solve geometry, tactics, and social reasoning simultaneously, each AI agent integrates **three core 07-380 algorithms**:

| Layer | Question Answered | Core 07-380 Algorithm (From Scratch) | Engineering Glue (Non-Course Support) | Needs Human Data? |
| :--- | :--- | :--- | :--- | :--- |
| **1. Motion Planning (`motion_planner.py`)** | *How do I move collision-free from $(x, y)$ to target $(g_x, g_y)$?* | **RRT\*** (Pre-Fall-Break, Lec 4) | Greedy shortcutting, `RRTStarCache`, pure-pursuit WASD tracker | **No** (uses `engine.py` map geometry) |
| **2. Tactical RL (`env.py` + `a3c.py`)** | *What high-level action or goal should I pursue right now?* | **A3C** (Asynchronous Advantage Actor-Critic, Post-Fall-Break, Lec 14) | Action masking, `SharedAdam` multiprocessing wrapper | **No** (trains online vs. fixed heuristic Impostor first; self-play in Stretch) |
| **3. Social Deduction (`social_bayes.py`)** | *During a meeting, given what I still remember, who is the Impostor?* | **4-Tier Bayesian Network** with **MAP estimation** (Dirichlet priors) & **Likelihood Weighted Sampling** (Pre-Fall-Break, Lec 8 & 11), plus **Naive Bayes** baseline (Lec 9–10) | Quantile discretization, exponential-decay forgetting filter, JSON serialization, exact inference unit-test reference | **Code & tests: No.** **Final human CPTs: Yes (~200 human games)** |

> **Why RRT\* instead of RL for low-level navigation?**
> Learning wall-sliding around 6 rooms and 7 narrow corridors via raw WASD RL wastes hundreds of thousands of gradient steps on pure geometry. Separating **RRT\*** (low-level collision-free pathing) from **A3C** (discrete tactical goal selection) lets A3C focus on strategy and reveals how richer Bayesian social evidence (`E1`–`E4`) affects convergence speed. A `raw_wasd` mode stays in `env.py` as an ablation baseline.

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
  [TRACK A - PARALLEL]          [TRACK B - PARALLEL]           [TRACK C - PARALLEL]          [TRACK D - PARALLEL]
  M1: motion_planner.py         M2: env.py (MVP Crewmate       M4: social_bayes.py           M5: Human Playtests
  From-scratch RRT* +           obs(112)/mask/rewards + age    4-Tier Naive Bayes &          Collect ~200 real
  WASD tracker + tests          buffer; mock/stub nav first)   Bayes Net (MAP + LWS +        5-human games via
        │                              │                       Forgetting) + tests           server.py + export
        └──────────────┬───────────────┘                              │                              │
                       ▼                                              │                              │
        [SEQUENTIAL - DEPENDS ON M1 + M2 + M4]                        │                              │
        M2b: Wire RRT* + bayes_tier (E1..E4) + 4-dim suspicion        │                              │
             posterior into env.py ("tactical_rrt" action space)      │                              │
                       │                                              │                              │
                       ▼                                              ▼                              ▼
        [SEQUENTIAL - DEPENDS ON M2b]                  [SEQUENTIAL - DEPENDS ON M4 + M5]
        M3: a3c.py + train_a3c.py (MVP Crewmate)       M4b: Fit & Audit Social Bayes on ~200 Human Games
        From-scratch A3C (SharedAdam, N-step           (Learn human CPTs via MAP with informative Dirichlet
        returns) vs. fixed heuristic Impostor          priors, Naive Bayes vs. Bayes Net CV, LWS error)
                       │                                              │
                       └──────────────────────┬───────────────────────┘
                                              ▼
                       [SEQUENTIAL - MVP EVALUATION (DEPENDS ON M3 + M4b)]
                       M6: E1–E4 Experimental Sweep & Report Plots
                       • Feed human-trained Bayes Net posterior into env.py obs(112) + voting
                       • Sweep bayes_tier in {E1, E2, E3, E4} + exponential forgetting lambda
                       • Measure Voting Accuracy, Win Rate, Convergence Speed & LWS error
                                              │
                                              ▼
                       [STRETCH - OPTIONAL POST-MVP (DEPENDS ON M6)]
                       M7: Impostor A3C, Alternating Self-Play, GRU Memory & Live server.py Slots
```

### What Can Run in Parallel Right Now (Zero Blockers)

Four independent tracks can be developed **simultaneously**:

* **Track A (Motion Planning):** Build and test `motion_planner.py` (depends only on [engine.py](engine.py) geometry constants & `is_walkable`).
* **Track B (RL Env & A3C Core):** Build `env.py` observation/reward/mask logic + evidence-age buffer and `a3c.py` network + `SharedAdam` + worker loop (verified immediately in `raw_wasd` mode, then wired to Track A's `RRTStarPlanner`).
* **Track C (Social Bayes + Forgetting + `export_features.py` additive fields):** Build `social_bayes.py` (`NaiveBayesClassifier`, 4-tier `AmongUsBayesNet` with MAP estimation, Likelihood Weighted Sampling, exponential forgetting, and `GroupKFold` evaluator) and verify on `data/synthetic/meeting_features.csv`.
* **Track D (Human Data Collection):** Host playtest sessions via [server.py](server.py) and collect **~200 human games** in `data/games_log.jsonl`, running `python export_features.py` after each session.

### What Must Be Sequential (Strict Dependencies)

1. **M2b (`env.py` tactical goal action space + tiered Bayes meetings)** waits for **M1 (`motion_planner.py`)** + **M4 (`social_bayes.py` interface)**.
2. **M3 (MVP Crewmate A3C training)** waits for **M2b**.
3. **M4b (Human CPT fitting via MAP & social analysis)** waits for **M4 (`social_bayes.py`)** + **M5 (~200 human games)**.
4. **M6 (Final `E1`–`E4` experimental sweep & plots)** waits for **M3** + **M4b**.
5. **M7 (Stretch: Impostor A3C, self-play, live `server.py` deployment)** begins only after **M6** is complete.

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

Given `start = (sx, sy)`, `goal = (gx, gy)`, optional dynamic threat circles `threats = [(tx, ty, radius, weight)]`, step size $\eta = 35.0\text{ px}$, iteration budget $N$ (e.g., `400` online, `1500` offline cache), and goal bias $p_{\text{goal}} = 0.15$:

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

* **Greedy Line-of-Sight Path Shortcutting:** Iteratively replace sub-paths $(p_i, \dots, p_j)$ with direct segment $(p_i, p_j)$ whenever `CollisionFree(p_i, p_j)` holds and $c(p_i, p_j) \le \sum_{k=i}^{j-1} c(p_k, p_{k+1})$.
* **Fast A3C Rollout Support (`RRTStarCache` + Online Replanning):** Online `plan_path(start, goal, threats)` runs full RRT\* whenever dynamic threats are present or replanning is triggered (goal change or off-path deviation $> 40\text{ px}$). For high-speed threat-free A3C training, `RRTStarCache` precomputes RRT\* paths between map anchors once at startup and stitches local start/end segments online.
* **Pure-Pursuit WASD Controller (`PathFollower`):** Advances waypoint index when within $16\text{ px}$ of the current waypoint, computes $(dx, dy)$ to the active lookahead waypoint, and converts it to 8-way `(w, a, s, d)` boolean keys matching `engine.step()`.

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

* **Dependencies:** [engine.py](engine.py) + `numpy` (+ `motion_planner.py` + `social_bayes.py` in M2b; works in `raw_wasd` mode immediately in parallel).
* **Two Classes:**
  1. `MiniAmongUsEnv` **(MVP Primary):** Single-agent wrapper (`role_mode="crewmate"` as MVP default against fixed built-in heuristic Impostor, randomized across slots `P0`–`P4` each episode; supports `role_mode="impostor" | "both"` for Stretch).
  2. `MiniAmongUsMultiAgentEnv` **(Stretch / Multi-Agent Evaluation):** Steps all 5 slots (`P0`–`P4`) with arbitrary mixes of RL checkpoints, heuristic bots, Bayes Net voters, and human players.
* **Strict Partial Observability (`obs` $\in \mathbb{R}^{112}$, documented by `OBS_SPEC`):**
  Built *exclusively* from `engine.get_observation(player_id)` and the agent's own belief state:
  * Self & global state (`15`): normalized $(x, y, v_x, v_y)$, role, alive, doing task, task progress ratio, vision radius, `lights_out`, total tasks `/12`, alive `/5`, `map_time/180`, `round_time/180`, `round/5`.
  * Zone one-hot (`13`): 6 rooms + 7 corridors.
  * Cooldowns & affordances (`12`): emergency CD, meetings called, `can_report`, `can_call_meeting`, `can_start_task`, `near_lights_panel`; Impostor-only (0 for Crewmate): `kill_cd`, `vent_cd`, `sabotage_cd`, `can_kill`, `can_vent`, `can_sabotage`.
  * Objective vectors (`18`): relative $(dx, dy, d)$ + RRT\* initial heading $(u_x, u_y)$ toward nearest assigned task (or nearest vent), Electrical breaker panel, Emergency Button, and remaining personal tasks `/4`.
  * Other 4 players with short-term spatial memory (`4 x 9 = 36`): `is_alive`, `currently_visible`, `rel_dx`, `rel_dy`, `rel_vx`, `rel_vy`, `is_doing_task`, `last_seen_age_norm`, `saw_crime`.
  * Bayes Net suspicion posterior (`4`): posterior probability $P(\text{Impostor} = p \mid \mathbf{e})$ for each of the other 4 players from the most recent meeting (`AmongUsBayesNet`), initialized to uniform $1/|\mathcal{C}|$ before Meeting 1. This lets the A3C policy condition map tactics (e.g., routing away from highly suspected players or triggering emergency meetings) on social beliefs.
  * Nearest visible body (`4`) + Meeting context (`10`).
* **Round Evidence & Recency Buffer (Feeds Tiers `E1`–`E4` + Forgetting):**
  During each round in `MAP` phase, `env.py` records strictly observable per-player events and observation timestamps (`t_observed`) from `get_observation(pid)`:
  * Last-seen proximity to discovered body / caller (`E1`)
  * Task-bar discrepancy (`is_doing_task` observed while `tasks_completed_total` fails to increment) (`E2`)
  * Vent sighting (`SAW_VENT`) & location claim travel check (`E3`)
  * Visible witnesses, isolation ratio, room transitions, Quick Chat, vouches/accusations (`E4`)
  At meeting time, ages $\Delta t_j = t_{\text{meeting}} - t_{\text{observed}}$ are passed to `AmongUsBayesNet.predict_meeting_posterior(..., tier=self.bayes_tier, evidence_ages=..., forgetting=self.forgetting_config)`.
* **Action Space Modes (`control_mode`):**
  * **`"tactical_rrt"` (MVP Primary Mode: `Discrete(15)` high-level tactical goals + exact binary mask $m_t \in \{0,1\}^{15}$):**
    * `0`: `HOLD_IDLE` (stand still / continue active task channel or lights repair; variable mini-game duration handled in `engine.py`)
    * `1`: `GO_NEAREST_TASK` (RRT\* to nearest incomplete task, or nearest task station to fake as Impostor)
    * `2`: `GO_LIGHTS_PANEL` (RRT\* to Electrical breaker when `lights_out == True`)
    * `3`: `GO_VISIBLE_BODY` (RRT\* to nearest visible dead body)
    * `4`: `GO_EMERGENCY_BUTTON` (RRT\* to Cafeteria button)
    * `5..9`: `PATROL_ROOM_0..4` (RRT\* to `Medbay`, `Admin`, `Storage`, `Reactor`, `Electrical`; also serves as escape room selection)
    * `10`: `STALK_OR_FLEE_PLAYER` (Crewmate: threat-penalized RRT\* escape route away from nearest visible or highest-suspicion player; Impostor: RRT\* toward nearest visible Crewmate)
    * `11`: `INTERACT` (`E` key: report / fix lights / start task / call emergency)
    * `12`: `KILL` (Impostor only, masked off unless `can_kill_target is not None`)
    * `13`: `VENT` (Impostor only, masked off unless `can_vent == True`)
    * `14`: `SABOTAGE_LIGHTS` (Impostor only, masked off unless `can_sabotage == True`)
  * **`"raw_wasd"` (Ablation Mode: `Discrete(13)`):** `IDLE`, 8-way WASD, `INTERACT`, `KILL`, `VENT`, `SABOTAGE`. Enables direct comparison of **Raw-WASD A3C** vs. **A3C + RRT\***.
* **Decision Interval (`frame_skip`):** Default `5` ticks (`0.5s`) in `tactical_rrt` mode (`PathFollower` outputs smooth 10 Hz WASD keys across sub-ticks, breaking early on arrival, phase change, kill, or task completion).
* **Meeting Resolution (`meeting_mode`):**
  * `"bayes_net"` **(MVP Primary for Experiment):** Resolves Quick Chat, calls `social_bayes.AmongUsBayesNet.predict_meeting_posterior(...)` using Likelihood Weighted Sampling on the active tier (`bayes_tier` $\in \{1, 2, 3, 4\}$) + exponential forgetting, updates the agent's 4-dim suspicion posterior, votes for $\arg\max_p P(\text{Imp}=p)$ if confidence $\ge \tau$ else `SKIP`, and logs per-step **voting accuracy** in `info`.
  * `"heuristic"` **(Unit-test / Map-only control):** Uses built-in bot chat/voting from [engine.py](engine.py).
* **Dense Reward Shaping (`RewardConfig` dataclass, logged in `info["reward_terms"]`):**
  * Terminal Win / Loss: `+10.0` / `-10.0`
  * Crewmate: `+2.0` personal task complete, `+0.02/tick` channeling progress, `+1.0` fix lights, `+0.5` report body, `+2.0` correct Impostor vote/ejection, `-1.0` misvote / Crewmate ejected, `-2.0` killed/ejected, `-0.005/step`
  * Impostor *(Stretch)*: `+3.0` kill, `-1.0` witnessed-kill penalty, `+0.2` sabotage lights, `+0.5` survive meeting, `-3.0` ejected, `-0.003/step`

---

### Module 3: Tactical RL: From-Scratch Crewmate **A3C** (`a3c.py` + `train_a3c.py` + `test_a3c.py`)

* **Dependencies:** `env.py` + PyTorch (`torch`, `torch.multiprocessing`). Zero external RL libraries.
* **MVP Training Target:** Train **Crewmate A3C** against the **fixed built-in heuristic Impostor** across each Bayesian evidence tier (`bayes_tier` $\in \{1, 2, 3, 4\}$) to measure how richer social evidence impacts voting accuracy, win rate, and convergence speed. *(Impostor A3C & self-play are deferred to Stretch Module 7.)*
* **Network (`ActorCriticNet`):**
  * Shared trunk: `LayerNorm(112)` $\to$ `Linear(112, 128)` $\to$ `ReLU` $\to$ `Linear(128, 128)` $\to$ `ReLU` *(optional `GRUCell(128, 128)` flag `use_gru=True` for Stretch)*.
  * Actor head: `Linear(128, |A|)` $\to$ raw logits $z_t \in \mathbb{R}^{|\mathcal{A}|}$; Critic head: `Linear(128, 1)` $\to$ value $V_\phi(o_t) \in \mathbb{R}$.
  * **Exact Action Masking:**

$$
\tilde{z}_{t,a} = \begin{cases} z_{t,a} & m_{t,a} = 1 \\ -10^9 & m_{t,a} = 0 \end{cases}, \qquad \pi_\theta(a \mid o_t) = \text{softmax}(\tilde{z}_t)_a
$$

* **Multiprocessing Optimizer (`SharedAdam`):** Subclasses `torch.optim.Optimizer`, pre-allocates and calls `.share_memory_()` on per-parameter `step`, `exp_avg` ($m_t$), and `exp_avg_sq` ($v_t$) tensors for asynchronous updates across CPU worker processes (top-level picklable for Windows `spawn` and Linux/Colab).
* **Asynchronous Worker Loop ($W = 4\text{--}8$ workers, rollout horizon $t_{\max} = 20$):**
  1. Pull global weights: $\theta_{\text{local}} \leftarrow \theta_{\text{global}}$.
  2. Roll out $n \le t_{\max}$ steps storing $(o_k, a_k, m_k, r_k, \log\pi(a_k|o_k), H_k, V(o_k))$.
  3. Bootstrap $R_n = 0$ if terminal else $V_\phi(o_n).\text{detach}()$.
  4. Backward $n$-step return & advantage for $k = n-1, \dots, 0$:

$$
R_k = r_k + \gamma R_{k+1}, \qquad A_k = R_k - V_\phi(o_k)
$$

  5. Exact A3C objective ($\gamma = 0.99$, $c_v = 0.5$, $c_e = 0.02 \to 0.005$, gradient norm clip $\|\nabla\|_2 \le 40.0$):

$$
\mathcal{L}_{\text{A3C}} = -\frac{1}{n}\sum_{k=0}^{n-1}\log\pi_\theta(a_k \mid o_k)\,\text{sg}(A_k) + \frac{c_v}{2n}\sum_{k=0}^{n-1}\big(R_k - V_\phi(o_k)\big)^2 - \frac{c_e}{n}\sum_{k=0}^{n-1}H\big(\pi_\theta(\cdot \mid o_k)\big)
$$

  6. Compute `loss.backward()` locally, copy local gradients onto `global_net`, and step `SharedAdam`.
* **Convergence Telemetry Logged Every Episode (`metrics_log.csv`):**
  `global_steps`, `episode`, `bayes_tier`, `forgetting_lambda`, `episode_return`, `crewmate_win`, `win_reason`, `voting_accuracy`, `tasks_completed`, `steps_to_target_winrate`.

---

### Module 4: 4-Tier Social Deduction: **Naive Bayes + Bayesian Network with Forgetting** (`social_bayes.py` + `test_social_bayes.py`)

* **Dependencies:** `numpy` + Python stdlib (`csv`, `json`, `math`, `random`). Zero `sklearn` / `pgmpy` black boxes.
* **Strict Leakage Policy:** Drops `voted_for_impostor` unconditionally; default `strict_partial_obs=True` also excludes omniscient `min_dist_to_body_last_seen` (kept only for optional post-game offline audit).

#### Model 4A: `NaiveBayesClassifier` (Baseline, Lec 9–10)

Combines categorical and Gaussian class-conditional features under the conditional independence assumption:

* **Discrete features** (`reported_body`, `task_bar_discrepancy`, `saw_vent`, `chat_type`, `logic_impossible_travel`, `logic_witness_contradiction`): Categorical **MAP estimation with Dirichlet priors** $\alpha_{c,j,v} > 0$:

$$
\hat{P}_{\text{MAP}}(X_j = v \mid I = c) = \frac{N_{c,j,v} + \alpha_{c,j,v}}{N_c + \sum_{v' \in V_j} \alpha_{c,j,v'}}
$$

* **Continuous features** (`body_proximity`, `time_alone_ratio`, `avg_speed`, `idle_ratio`, `direction_change_rate`, `unique_witnesses_count`, `unique_rooms_visited`, `vouches_received`, `accusations_received`, `chat_rt_ms`, `vote_rt_ms`): Gaussian likelihood with variance floor $\epsilon = 10^{-6}$:

$$
\log p(x_j \mid I = c) = -\tfrac{1}{2}\log\big(2\pi(\sigma_{c,j}^2 + \epsilon)\big) - \frac{(x_j - \mu_{c,j})^2}{2(\sigma_{c,j}^2 + \epsilon)}
$$

* **Exact Missing-Value Marginalization:** `NaN` or forgotten values contribute `0` to log-likelihood rather than distorting means or variances.
* **Meeting-Level 1-Impostor Normalization:** Across alive candidates $\mathcal{C} = \mathcal{A} \setminus \{\text{self}\}$:

$$
P(\text{Impostor} = p \mid \mathbf{E}_{\mathcal{A}}) = \frac{\exp(\ell_p)}{\sum_{q \in \mathcal{C}} \exp(\ell_q)}
$$

#### Model 4B: `AmongUsBayesNet` (Primary Model: 4-Tier Causal DAG + MAP + LWS + Forgetting, Lec 8 & 11)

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

* **Nested Evidence Tiers (`tier` $\in \{1, 2, 3, 4\}$):**
  At inference time, nodes outside the active tier (`E1` $\subset$ `E2` $\subset$ `E3` $\subset$ `E4`) are treated as unobserved and forward-sampled naturally inside Likelihood Weighted Sampling:
  * `tier=1 (E1)`: observes `{BodyProximity, ReportedBody}`
  * `tier=2 (E2)`: observes `E1` $\cup$ `{MovementProfile, TaskBarDiscrepancy}`
  * `tier=3 (E3)`: observes `E2` $\cup$ `{SawVent, LogicImpossibleTravel}`
  * `tier=4 (E4)`: observes `E3` $\cup$ all group alibi, witness, vouch/accusation, `ChatType`, `ChatRT`, `VoteRT` nodes

* **Leak-Free Discretization:** Continuous features binned into interpretable states (`Low/Med/High`, `Fast/Med/Slow`) using **training-fold quantiles only**.

* **CPT Parameter Learning via MAP Estimation with Informative Dirichlet Priors (Lec 8):**
  Even with ~200 human games, conditioning on multiple parent variables can leave some CPT cells sparse. To avoid overfitting or zero-probability entries, CPT parameters are shared across all player slots and estimated via **MAP with Dirichlet priors** $\text{Dir}(\boldsymbol{\alpha}_{\mathbf{u}})$:

$$
\hat{P}_{\text{MAP}}(X_i = x_i \mid \text{Pa}(X_i) = \mathbf{u}) = \frac{N(x_i, \mathbf{u}) + \alpha_{x_i, \mathbf{u}}}{N(\mathbf{u}) + \sum_{x' \in \text{Val}(X_i)} \alpha_{x', \mathbf{u}}}
$$

  where uniform pseudocounts ($\alpha_{x_i, \mathbf{u}} = \alpha$) act as a flat Dirichlet prior (equivalent to Laplace smoothing), and domain-informed pseudocounts (e.g., higher prior probability that an Impostor triggers `SawVent`, `TaskBarDiscrepancy`, `LogicWitnessContradiction`, or `LogicImpossibleTravel`) regularize sparse parent configurations. Every learned CPT is exportable as JSON or a Markdown table for auditing.

* **Human-Like Exponential-Decay Forgetting (`ForgettingConfig`):**
  Real human Crewmates forget older sightings as a round drags on. Every observed piece of evidence $X_j$ has an age at meeting time $\Delta t_j = t_{\text{meeting}} - t_{\text{observed}} \ge 0$ (in seconds). Using standard **exponential decay**, the probability of still remembering that observation after $\Delta t_j$ seconds is:

$$
p_{\text{keep}}(\Delta t_j) = e^{-\lambda\,\Delta t_j} \in (0, 1], \qquad \text{half-life } t_{1/2} = \frac{\ln 2}{\lambda}
$$

  * Setting $\lambda = 0$ disables forgetting ($p_{\text{keep}} = 1$, perfect-memory baseline).
  * For example, with $t_{1/2} = 30\text{ s}$ ($\lambda \approx 0.0231\text{ s}^{-1}$), a sighting from `0s` ago has `100%` recall, `30s` ago has `50%`, and `60s` ago has `25%`.
  * **Plugs cleanly into LWS with zero extra inference math:** Before running Likelihood Weighted Sampling at a meeting, each observed sighting $e_j$ is kept with probability $p_{\text{keep}}(\Delta t_j)$ (using a seeded RNG) and otherwise dropped (`None`). Because dropped nodes become unobserved, LWS simply forward-samples them from $\hat{P}_{\text{MAP}}$ rather than conditioning on them—automatically integrating them out.

* **Primary Inference via Likelihood Weighted Sampling (Lec 11):**
  Given retained evidence $\mathbf{e}$ (after tier filtering and exponential forgetting drop, plus omitting any `NaN` fields) and sample budget $M$ (default $M = 2000$):
  1. For each sample $m = 1, \dots, M$, initialize weight $w^{(m)} = 1$.
  2. Iterate through nodes $X_i$ in topological order of the DAG:
     * **If $X_i$ is observed ($X_i = e_i$):** fix $x_i^{(m)} = e_i$ and update the importance weight:

$$
w^{(m)} \leftarrow w^{(m)} \cdot \hat{P}_{\text{MAP}}\big(X_i = e_i \mid \text{Pa}(X_i) = \text{pa}_i^{(m)}\big)
$$

     * **If $X_i$ is unobserved (including query $I$, tier-excluded, `NaN`, or forgotten nodes):** sample $x_i^{(m)} \sim \hat{P}_{\text{MAP}}\big(X_i \mid \text{Pa}(X_i) = \text{pa}_i^{(m)}\big)$.
  3. Compute the weighted posterior estimate:

$$
\hat{P}_{\text{LWS}}(I = 1 \mid \mathbf{e}) = \frac{\sum_{m=1}^{M} w^{(m)}\,\mathbf{1}[I^{(m)} = 1]}{\sum_{m=1}^{M} w^{(m)}}
$$

  4. Normalize individual posteriors across alive candidates $\mathcal{C} = \mathcal{A} \setminus \{\text{self}\}$ to form the meeting-level 1-Impostor distribution (and the 4-dim suspicion vector passed to `env.py`).

* **Exact Ground-Truth Verification Reference:** Implement a compact exact inference check (exact joint enumeration / Variable Elimination) inside `social_bayes.py` solely as a unit-test and report diagnostic to verify that LWS is unbiased and to plot LWS absolute error vs. sample count $M \in \{100, 500, 2000, 10000\}$.
* **Explainability (`explain_prediction`):** Reports each node's raw age $\Delta t_j$, recall probability $p_{\text{keep}}(\Delta t_j)$, whether it was remembered or forgotten, CPT probability $P(x_i \mid \text{pa}, I=1)$ vs. $P(x_i \mid \text{pa}, I=0)$, and exact likelihood ratio.

#### Frozen Interface Contract (`social_bayes.py`)

```python
@dataclass
class ForgettingConfig:
    decay_rate: float = 0.023  # lambda (per second); 0.0 disables forgetting (half-life = ln(2)/lambda)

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
        evidence_ages: dict[str, float] | None = None,
        forgetting: ForgettingConfig | None = None,
        method: str = "lws",
        n_samples: int = 2000,
        seed: int | None = None,
    ) -> float: ...
    def predict_meeting_posterior(
        self,
        meeting_rows: list[dict],
        self_player: str | None = None,
        tier: int = 4,
        evidence_ages_by_player: dict[str, dict[str, float]] | None = None,
        forgetting: ForgettingConfig | None = None,
        method: str = "lws",
        n_samples: int = 2000,
        seed: int | None = None,
    ) -> dict[str, float]: ...
    def explain_prediction(
        self,
        row: dict,
        tier: int = 4,
        evidence_ages: dict[str, float] | None = None,
        forgetting: ForgettingConfig | None = None,
        seed: int | None = None,
    ) -> list[dict]: ...
    def save(self, path: str) -> None: ...
    @classmethod
    def load(cls, path: str) -> "AmongUsBayesNet": ...
```

---

### Module 5: Human Data Collection (~200 Games) (Parallel Track)

* Host multiplayer sessions with `python server.py` over local Wi-Fi/hotspot; filter out pre-rebalance test games (e.g., `20261124_175008_40bf`) during training.
* Target **~200 completed human games**. Because conditioning on multiple parent variables in `AmongUsBayesNet` can still leave rare CPT cells sparse, parameter sharing across player slots and MAP estimation with informative Dirichlet priors keep CPT estimates well-calibrated.
* Run `python export_features.py` after each session to update `data/keystroke_trajectories.csv` and `data/meeting_features.csv`.
* Fit and save the human social model:

```bash
python social_bayes.py --input data/meeting_features.csv --human-only --save models/human_bayes_net.json
```

---

### Module 6: Experimental Sweep (`E1`–`E4`), Ablations & Plots (`evaluate_experiment.py`)

Directly answers the Experimental Question across **5 random training seeds per condition**:

1. **Primary Sweep ($X \in \{E1, E2, E3, E4\}$):** Train Crewmate A3C + RRT\* under identical budget against the fixed heuristic Impostor using `bayes_tier = 1, 2, 3, 4`, measuring:
   * **Voting Accuracy** (correct Impostor vote % + Top-1 posterior accuracy)
   * **Crewmate Win Rate** (`IMPOSTOR_EJECTED` vs. `TASKS_COMPLETED` breakdown)
   * **Training Convergence Speed** (steps to target rolling return/win-rate + smoothed learning curves with mean $\pm$ std error bands)
2. **Forgetting Sweep Ablation:** On `E4`, sweep exponential `decay_rate` $\lambda \in \{0.0, 0.01, 0.023, 0.05\}$ (from perfect memory $\lambda = 0$ down to a ~14s half-life) to measure how sighting decay affects voting accuracy and win rate.
3. **Human Social Audit (`GroupKFold` by `game_id` on ~200 human games):** Compare `Logic Rules` vs. `NaiveBayesClassifier` vs. `AmongUsBayesNet` (LWS across `E1`–`E4`) on **ROC-AUC, PR-AUC, F1, Brier Score, Log-Loss, and Top-1 Meeting Identification Accuracy**, plus an LWS convergence plot against the exact inference reference and printed human MAP CPT tables.
4. **Motion Planning Audit:** RRT\* collision rate (`0%` target), path length ratio vs. shortest doorway path, and replanning latency (ms).

---

### Module 7: Stretch Goals (Post-MVP Only)

* Train an adaptive Impostor A3C policy + alternating self-play against the MVP Crewmate checkpoint (`Raw-WASD A3C` vs. `A3C + RRT*` vs. `Self-Play A3C + RRT*`).
* Evaluate `GRUCell(128, 128)` recurrent A3C vs. feedforward A3C under heavy fog-of-war.
* Plug trained A3C + RRT\* + Bayesian Network agents into [server.py](server.py) lobby slots so humans can play live against the AI.

---

## 5. Model Card — What Could Go Wrong?

If a game developer uses our RRT\* + A3C + Bayesian Network agents as a stand in for human players, they risk miscalibrating the game balance because our agents do not show actual human thinking, social persuasion, or error patterns. Unlike real players, who get distracted by mini games, panic during Lights Out, forget different sightings, and vote based on voice tone or social pressure, our agents follow generally near optimal collision free paths, finish tasks based on a variable timer, and perform probabilistic inference over structured Quick Chat templates (something which also varies from real games), which can overestimate human crewmate voting accuracy and task speed. In addition, A3C poses a problem where agents may discover weird rewardmaxxing strategies (such as hugging exact vision radii or camping doorway sightlines or walking on top of each agent) while missing exploits that creative human impostors use against a fixed policy baseline, and a Bayesian Network trained on a small playtest may absorb group specific habits that fail to generalize to broader desktop and mobile audiences. And so, developers should therefore use these agents only for early relative understanding of their game, never as a sole replacement for human beta testing.

*(Implementation note: `engine.py` models human-like mini-game timing variance via per-minigame randomized `TASK_DURATION_RANGES` and `LIGHTS_FIX_DURATION_RANGE`, while `social_bayes.py` models exponential sighting forgetting via `ForgettingConfig`, partially mitigating perfect-memory and fixed-timer artifacts while retaining the out-of-distribution risks noted above.)*

---

## 6. Per-Module Audit & Verification Checklists

| Module | Test File | Mandatory Passing Checks |
| :--- | :--- | :--- |
| **M1: RRT\*** | `test_motion_planner.py` | 100% of sampled path segments collision-free (`is_walkable`), connects every room pair across corridors, cost improves with rewiring (`RRT* <= RRT`), threat-avoidance routes around hazard zones, `PathFollower` reaches target inside `engine.py`. |
| **M2: RL Env** | `test_env.py` | Zero partial-observability leakage (mutating off-vision players/bodies changes `obs` by `0.0`), 4-dim suspicion posterior updates cleanly after meetings, legal masks verified across all states, both `tactical_rrt` and `raw_wasd` modes + `bayes_tier=1..4` complete episodes cleanly, headless throughput benchmarked. |
| **M3: A3C** | `test_a3c.py` | Masked softmax gives exact `0.0` probability on illegal actions, $n$-step return/advantage numerical unit test, multi-worker `SharedAdam` weight-sync test on Windows `spawn`, Crewmate smoke training run logs finite losses & improving returns. |
| **M4: Social Bayes** | `test_social_bayes.py` | Every MAP CPT sums to `1.0` ($\pm 10^{-12}$) and handles unseen parent states via Dirichlet priors; LWS posterior converges to exact enumeration/VE reference within tolerance as $M$ grows (including missing `NaN` nodes); progressive tiers `tier=1..4` strictly restrict active evidence nodes; exponential forgetting matches $\lambda = 0$ perfect memory when disabled, falls back to the prior as $\lambda \to \infty$ (all sightings dropped), and matches empirical $e^{-\lambda \Delta t}$ recall across trials; zero `game_id` leakage in `GroupKFold`; `--human-only` CLI verified. |
