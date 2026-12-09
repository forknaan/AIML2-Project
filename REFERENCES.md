# References, Citations & Source Attributions

This file maintains formal academic citations, open-source software/specification references, and AI-assistance disclosure for **Mini-Among Us 2D** so that every algorithm, mathematical formula, game mechanic, visualization technique, and external library in the repository is properly attributed.

---

## 1. File-to-Source Attribution Map

| File(s) | Concepts / Libraries Used | Primary Citations |
| :--- | :--- | :--- |
| [engine.py](engine.py) | Social deduction game mechanics, Liang–Barsky segment-AABB ray/LOS clipping, unweighted BFS shortest-hop room routing | Innersloth (2018); Liang & Barsky (1984); Cormen et al. (2009) |
| [motion_planner.py](motion_planner.py) | Sampling-based RRT / RRT\* with shrinking rewiring ball radius and subtree propagation, segment–circle threat overlap penalty, pure-pursuit WASD waypoint tracking, NumPy vector math | Karaman & Frazzoli (2011); LaValle (1998); Coulter (1992); Ericson (2004); Harris et al. (2020) |
| [social_bayes.py](social_bayes.py) | 4-tier causal Bayesian Network DAG, Dirichlet MAP CPT parameter learning, vectorized Likelihood Weighted Sampling (LWS), exact joint enumeration, Bayes-guided Quick Chat (`choose_meeting_chat`), ROC-AUC, PR-AUC, Brier Score, log-loss | Pearl (1988); Koller & Friedman (2009); Russell & Norvig (2020); Fung & Chang (1990); Shachter & Peot (1990); Brier (1950); Fawcett (2006); Davis & Goadrich (2006); CMU 07-380 |
| [env.py](env.py), [test_env.py](test_env.py) | Partial-observability 112-dim RL environment wrapper, 15-action `tactical_rrt` mask, Option B two-pass Bayes discussion & voting, RRT\* path execution | Innersloth (2018); Towers et al. (2024); Brockman et al. (2016); Karaman & Frazzoli (2011); Coulter (1992); Huang & Ontañón (2022); Pearl (1988); Koller & Friedman (2009); Harris et al. (2020) |
| [a2c.py](a2c.py), [test_a2c.py](test_a2c.py) | From-scratch PyTorch Advantage Actor-Critic (`ActorCriticNet`), `-1e9` invalid action masking, backward n-step returns & advantages, Adam + gradient clipping, checkpoints | Mnih et al. (2016); Sutton & Barto (2018); Huang & Ontañón (2022); Paszke et al. (2019); Harris et al. (2020); CMU 07-380 |
| [evaluate_experiment.py](evaluate_experiment.py) | Multi-seed `E1`–`E4` Crewmate A2C experimental sweep runner, convergence speed tracking, held-out evaluation | Mnih et al. (2016); Sutton & Barto (2018); Koller & Friedman (2009); Harris et al. (2020); Paszke et al. (2019) |
| [server.py](server.py) | FastAPI REST & WebSocket server, Uvicorn ASGI runner, game/collector/RRT\* endpoints | Ramírez (2018); Encode (HTTPX / Uvicorn / Starlette); Innersloth (2018) |
| [collector.py](collector.py), [export_features.py](export_features.py) | Partial-observability snapshot extraction, reaction-time & `E1`–`E4` feature extraction, CSV/JSONL export | Innersloth (2018); Koller & Friedman (2009) |
| [templates/index.html](templates/index.html), [templates/collector.html](templates/collector.html), [templates/planner_test.html](templates/planner_test.html) | 2D HTML Canvas rendering, 2D raycasted visibility polygon over open space rects, zero-asset Web Audio API synthesizer | W3C HTML Canvas 2D Context; W3C Web Audio API; Patel (Red Blob Games "2D Visibility") |
| [ARCHITECTURE_PLAN.md](ARCHITECTURE_PLAN.md) | System architecture for RRT\* + A2C + Invalid Action Masking + 4-Tier Social Bayes Net + Model Card limitations | Karaman & Frazzoli (2011); Coulter (1992); Mnih et al. (2016); Sutton & Barto (2018); Huang & Ontañón (2022); Koller & Friedman (2009); Mitchell et al. (2019); CMU 07-380 |
| [Mini_Among_Us_Project_Colab.ipynb](Mini_Among_Us_Project_Colab.ipynb), [social_bayes_colab.ipynb](social_bayes_colab.ipynb), [dataset_preview.ipynb](dataset_preview.ipynb) | Colab orchestration, pandas data summaries, Matplotlib visualization, Torch/CUDA checks | Harris et al. (2020); McKinney (2010); Hunter (2007); Paszke et al. (2019); Kluyver et al. (2016) |
| [train_baselines.ipynb](train_baselines.ipynb) | Grouped cross-validation, sklearn LogisticRegression/RandomForest/GradientBoosting/HistGradientBoosting classifiers, PyTorch Multi-Task BC MLP | Pedregosa et al. (2011); Paszke et al. (2019); Fawcett (2006); Davis & Goadrich (2006) |

---

## 2. Algorithms, Game Environment & Evaluation References

1. **Innersloth LLC (2018).** *Among Us* [Video game]. https://www.innersloth.com/games/among-us/ *(Inspiration for rooms, tasks, vents, Lights sabotage, Emergency Button, body reporting, and discussion/voting phases in `engine.py` and UI templates.)*
2. **Liang, Y.-D., & Barsky, B. A. (1984).** "A New Concept and Method for Line Clipping." *ACM Transactions on Graphics (TOG)*, 3(1), 1–22. *(Parametric segment–AABB intersection intervals `_liang_barsky_intervals` used in `engine.py`.)*
3. **Cormen, T. H., Leiserson, C. E., Rivest, R. L., & Stein, C. (2009).** *Introduction to Algorithms* (3rd ed.). MIT Press. *(Breadth-first search shortest-path table `_precompute_room_next_hop` for waypoint bot room navigation in `engine.py`.)*
4. **Patel, A.** "2D Visibility." *Red Blob Games*. https://www.redblobgames.com/articles/visibility/ *(Conceptual foundation for 2D ray-segment wall-shadow visibility polygon rendering in `templates/index.html`.)*
5. **Karaman, S., & Frazzoli, E. (2011).** "Sampling-based Algorithms for Optimal Motion Planning." *The International Journal of Robotics Research*, 30(7), 846–894. *(Asymptotically optimal RRT\* nearest-neighbor search, best-parent selection, shrinking rewiring radius, and subtree cost propagation in `motion_planner.py`.)*
6. **LaValle, S. M. (1998).** "Rapidly-Exploring Random Trees: A New Tool for Path Planning." *Technical Report TR 98-11*, Computer Science Department, Iowa State University. *(Foundational RRT sampling and tree-extension framework extended by RRT\* in `motion_planner.py`.)*
7. **Coulter, R. C. (1992).** "Implementation of the Pure Pursuit Path Tracking Algorithm." *Technical Report CMU-RI-TR-92-01*, The Robotics Institute, Carnegie Mellon University. *(Lookahead waypoint tracking controller `PathFollower` in `motion_planner.py`.)*
8. **Ericson, C. (2004).** *Real-Time Collision Detection*. Morgan Kaufmann. *(Analytic line-segment / sphere-circle intersection overlap `_segment_circle_overlap_len` used in threat-weighted RRT\* edge costs in `motion_planner.py`.)*
9. **Pearl, J. (1988).** *Probabilistic Reasoning in Intelligent Systems: Networks of Plausible Inference*. Morgan Kaufmann. *(Directed Acyclic Graph Bayesian Network semantics and conditional independence / d-separation properties, including the `Impostor -> VouchesReceived` d-separation fix in Tier `E4` of `social_bayes.py`.)*
10. **Koller, D., & Friedman, N. (2009).** *Probabilistic Graphical Models: Principles and Techniques*. MIT Press. *(Bayesian Network parameterization, Dirichlet Maximum A Posteriori (MAP) CPT estimation in Ch. 17, and Likelihood Weighting sampling in Ch. 12.)*
11. **Russell, S., & Norvig, P. (2020).** *Artificial Intelligence: A Modern Approach* (4th ed.). Pearson. *(Exact Bayesian Network enumeration reference, Likelihood Weighting algorithm, and topological ancestral sampling.)*
12. **Fung, R., & Chang, K.-C. (1990).** "Weighing and Integrating Evidence for Stochastic Simulation in Bayesian Networks." *Uncertainty in Artificial Intelligence (UAI 5)*, 209–219. *(Likelihood Weighting importance-sampling estimator.)*
13. **Shachter, R. D., & Peot, M. A. (1990).** "Simulation Approaches to General Probabilistic Inference on Belief Networks." *Uncertainty in Artificial Intelligence (UAI 5)*, 221–231. *(Convergence and variance properties of Likelihood Weighting under evidence.)*
14. **Brier, G. W. (1950).** "Verification of Forecasts Expressed in Terms of Probability." *Monthly Weather Review*, 78(1), 1–3. *(Proper scoring rule `compute_brier_score` in `social_bayes.py`.)*
15. **Fawcett, T. (2006).** "An Introduction to ROC Analysis." *Pattern Recognition Letters*, 27(8), 861–874. *(Rank-based ROC-AUC computation `compute_roc_auc` in `social_bayes.py`.)*
16. **Davis, J., & Goadrich, M. (2006).** "The Relationship Between Precision-Recall and ROC Curves." *Proceedings of the 23rd International Conference on Machine Learning (ICML 2006)*, 233–240. *(Precision–Recall / Average Precision metric `compute_pr_auc` in imbalanced Impostor detection.)*
17. **Mnih, V., Badia, A. P., Mirza, M., Graves, A., Lillicrap, T., Harley, T., Silver, D., & Kavukcuoglu, K. (2016).** "Asynchronous Methods for Deep Reinforcement Learning." *ICML 2016*, PMLR 48, 1928–1937. *(Advantage Actor-Critic A2C/A3C $n$-step policy gradient + value + entropy formulation in `ARCHITECTURE_PLAN.md`.)*
18. **Sutton, R. S., & Barto, A. G. (2018).** *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press. *(Actor-critic $n$-step return bootstrapping and baseline advantage estimation.)*
19. **Huang, S., & Ontañón, S. (2022).** "A Closer Look at Invalid Action Masking in Policy Gradient Algorithms." *FLAIRS-35*. *(Logit `-1e9` masking for illegal discrete actions in `ARCHITECTURE_PLAN.md`.)*
20. **Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E., Raji, I. D., & Gebru, T. (2019).** "Model Cards for Model Reporting." *ACM Conference on Fairness, Accountability, and Transparency (FAT\* 2019)*, 220–229. *(Model Card out-of-distribution and human-bias limitation section in `ARCHITECTURE_PLAN.md`.)*
21. **CMU 07-380 Course Lectures** (Carnegie Mellon University): Motion Planning / RRT\* (Lec 4), Parameter Learning & MAP Estimation (Lec 8), Approximate Inference / Likelihood Weighted Sampling (Lec 11), and Policy Gradients / A2C (Lec 14).

---

## 3. Open-Source Software & Web Standards

- **NumPy:** Harris, C. R., et al. (2020). "Array programming with NumPy." *Nature*, 585, 357–362.
- **pandas:** McKinney, W. (2010). "Data Structures for Statistical Computing in Python." *SciPy 2010*, 56–61.
- **Matplotlib:** Hunter, J. D. (2007). "Matplotlib: A 2D Graphics Environment." *Computing in Science & Engineering*, 9(3), 90–95.
- **PyTorch:** Paszke, A., et al. (2019). "PyTorch: An Imperative Style, High-Performance Deep Learning Library." *NeurIPS 32*, 8024–8035.
- **scikit-learn:** Pedregosa, F., et al. (2011). "Scikit-learn: Machine Learning in Python." *JMLR*, 12, 2825–2830.
- **Jupyter / IPython:** Kluyver, T., et al. (2016). "Jupyter Notebooks — a publishing format for reproducible computational workflows." *ELPUB*, 87–90.
- **FastAPI / Uvicorn / HTTPX / Jinja2:** Ramírez, S. *FastAPI* (https://fastapi.tiangolo.com/); Encode *Uvicorn* & *HTTPX* (https://www.encode.io/); Pallets *Jinja2*.
- **Gymnasium / OpenAI Gym Interface Style:** Towers, M., et al. (2024). *Gymnasium: A Standard Interface for Reinforcement Learning Environments*. Farama Foundation; Brockman, G., et al. (2016). *OpenAI Gym* (arXiv:1606.01540). (`MiniAmongUsEnv` `reset`/`step` API convention in `env.py`.)
- **Web APIs:** W3C *HTML Canvas 2D Context* & *Web Audio API* specifications.

---

## 4. AI Tool Assistance Disclosure

AI coding tools (**Google Antigravity / Gemini**) assisted in generating, refactoring, testing, documenting, and migrating modules, visualization artifacts, and Google Colab notebooks in this repository. All standard algorithms, mathematical estimators, evaluation metrics, game designs, and external software dependencies introduced directly or via AI tools are documented and cited above and within module docstrings.
