# Mini-Among Us 2D — Real-Time Multiplayer & AI Trajectory Sandbox

A real-time 10 Hz 2D top-down social deduction environment ("Mini-Among Us") with smooth WASD movement (`130 px/s`), true 2D wall-occluded Line-of-Sight shadows, Sabotage Lights, interactive task mini-games, synthesized WebAudio SFX, WebSocket LAN multiplayer, and full 10 Hz keystroke/trajectory logging.

## Architecture & Game Balance

- `engine.py` — **100% pure Python (stdlib only)** 10 Hz (`dt = 0.1s`) 2D fixed-timestep state machine (`MiniAmongUsEngine`) with AABB room/hallway collision & wall sliding, exact Liang-Barsky `has_line_of_sight()`, `get_zone(x, y)`, `130 px/s` speed, `4` assigned tasks per Crewmate (`12` total to win, variable per-minigame timers (`3.0–7.0s`) or interactive human mini-game), `80 px` kill range, `6.0s` / `8.0s` / `12.0s` kill cooldowns, `25.0s` Sabotage Lights cooldown (`220 px -> 85 px` Crewmate vision vs `260 px` Impostor vision), `2.0s` vent cooldown, `15.0s` emergency cooldown, and natural waypoint bots.
- `server.py` + `templates/index.html` — FastAPI + WebSocket server (`0.0.0.0:3000`) with a 60fps HTML5 `<canvas>` renderer featuring raycasted wall shadows, Among Us bean characters & bone bodies, interactive task popups (Keypad, 1-to-5 Manifolds, Match 3 Wires, 3-Switch Lights Breaker), dramatic Meeting/Ejection banners, WebAudio SFX, and append-only JSONL logging to `data/games_log.jsonl`.
- `collector.py` + `templates/collector.html` + `test_collector.py` — **Fast-Forward Meeting Collector** (`/collector`) that fast-forwards headless `engine.py` Map rounds into Meeting 1, presents one player's partial-observability briefing (`E1`–`E4` cues), records human Quick Chat + Vote + reaction times (`chat_rt_ms`, `vote_rt_ms`), and logs to `data/fast_forward_games_log.jsonl` without touching `data/games_log.jsonl`.
- `export_features.py` — Deterministic pipeline exporting `data/games_log.jsonl` into `data/keystroke_trajectories.csv` (23 cols) and `data/meeting_features.csv` (30 cols, including additive `E1`–`E3` cues `body_proximity`, `task_bar_discrepancy`, `saw_vent` and human-weighted social features; automatically refreshing `data/fast_forward_meeting_features.csv` + `data/human_meeting_features_combined.csv` when `data/fast_forward_games_log.jsonl` is present).
- `test_engine.py` — Unit tests, LOS/partial-observability isolation checks, and 20-game headless balance benchmark.

## AI Architecture & Team Roadmap

See **[ARCHITECTURE_PLAN.md](ARCHITECTURE_PLAN.md)** for the finalized experimental question (`E1`–`E4` evidence sweep), MVP Crewmate-first roadmap, parallel vs. sequential team tracks, literal from-scratch 07-380 algorithms (**RRT\*** collision-free motion planning, **A2C + RRT\*** tactical RL, and **4-Tier Bayesian Network with MAP estimation & Likelihood Weighted Sampling**), Model Card risk analysis, and per-module verification checklists.

## Controls (Map Phase)

- **Move:** `W` `A` `S` `D` or `Arrow Keys` (or on-screen touch D-pad)
- **Interact:** `E` or `Space` (Report body, fix Lights breaker in Electrical, open task mini-game, or press Cafeteria Emergency Button)
- **Kill (Impostor only):** `Q` (within `80 px` when kill cooldown reaches `0.0s`)
- **Vent (Impostor only):** `V` (within `60 px` of `Medbay <-> Admin` or `Reactor <-> Electrical` grates)
- **Sabotage Lights (Impostor only):** `F` (`25.0s` cooldown; cuts Crewmate vision to `85 px` until repaired in Electrical)

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Automated Tests & 20-Game Balance Check
```bash
python test_engine.py
python test_collector.py
```

### 3. Host Local Multiplayer Game (Wi-Fi / Hotspot)
```bash
python server.py
```
Open the printed LAN URL (`http://<your-local-ip>:3000`, or `http://127.0.0.1:3000` on the host machine) on teammates' laptops or phones, claim slots `P0`–`P4` (empty slots can be filled with 2D bots), and click **Start Real-Time Game**.

### 4. Rapid Human Data Collection (Fast-Forward Meeting Collector)
Start the server (`python server.py`) and open **http://127.0.0.1:3000/collector** (or `http://<your-local-ip>:3000/collector`, or click **Fast-Forward Meeting Collector** in the lobby):
1. Enter your **Name Tag**, choose Role (`Auto 35% Imp / 65% Crew` | `Crewmate` | `Impostor`) and Scenario mode (`Balanced` surfaces more vents and `E1`–`E4` cues), then click **Start Collecting Now**.
2. Review your partial-observability minimap trail and `E1`–`E4` evidence cards, submit **1 Quick Chat statement** + **1 Vote** (reaction times are recorded automatically), and press `Enter` for the next scenario.
3. Click **Export Collector CSVs** to generate `data/fast_forward_meeting_features.csv` and `data/human_meeting_features_combined.csv` (`is_human == 1` rows across both full games and fast-forward meetings, keeping `data/games_log.jsonl` untouched).

### 5. Export Colab-Ready CSVs
Click **Export CSVs** in the lobby/game-over screen or run:
```bash
python export_features.py
```
Load in Google Colab:
```python
import pandas as pd
from engine import MiniAmongUsEngine, get_zone, has_line_of_sight

traj_df = pd.read_csv("keystroke_trajectories.csv")
meetings_df = pd.read_csv("meeting_features.csv")
```

## References & Citations

See **[REFERENCES.md](REFERENCES.md)** for complete module-by-module academic citations, open-source library attributions (`NumPy`, `pandas`, `Matplotlib`, `PyTorch`, `scikit-learn`, `FastAPI`, `Uvicorn`, `HTTPX`), and AI-assistance disclosure:

- **Game Mechanics & Rendering:** Innersloth LLC (2018) *Among Us*; Liang & Barsky (1984) *ACM TOG* (LOS segment–AABB clipping); Cormen et al. (2009) (BFS routing); Amit Patel *Red Blob Games* "2D Visibility" & W3C Canvas 2D / Web Audio APIs.
- **Motion Planning:** Karaman & Frazzoli (2011) *IJRR* (RRT\*); LaValle (1998) (RRT); Coulter (1992) *CMU-RI-TR-92-01* (Pure Pursuit); Ericson (2004).
- **Bayesian Social Deduction:** Pearl (1988); Koller & Friedman (2009); Russell & Norvig (2020); Fung & Chang (1990) & Shachter & Peot (1990) (LWS); Brier (1950); Fawcett (2006); Davis & Goadrich (2006).
- **RL & Evaluation Methodology:** Mnih et al. (2016); Sutton & Barto (2018); Huang & Ontañón (2022); Mitchell et al. (2019); CMU 07-380 Lectures.
- **AI Assistance:** Portions of code, tests, notebooks, and documentation were developed with assistance from AI tools (Google Antigravity / Gemini) and are fully verified and attributed here.
