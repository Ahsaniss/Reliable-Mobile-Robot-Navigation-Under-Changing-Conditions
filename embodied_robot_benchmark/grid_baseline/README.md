# Reliable Navigation Under Changing Conditions

A small, reproducible 2D robot-navigation benchmark, designed as a starting point for an embodied AI portfolio. Three rule-based agents navigate identical seeded maps under normal observations, noisy observations, limited visibility, and an in-task goal change. This is a simulation, not a physical-robot or learned-policy study.

## Start in Google Colab

1. Unzip this project and upload `Navigation_Benchmark_Colab.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Run all**. The notebook is self-contained: it creates its own Python files, runs checks, executes the benchmark, and displays results. It does not need the ZIP to be uploaded to Colab.
3. Download the generated `navigation_results.zip` from the final notebook cell. You can change `N_EPISODES` and `SEED_START` in the configuration cell.

A CPU is sufficient. The setup cell installs Gymnasium if needed; NumPy, pandas and Matplotlib are required. Internet may be needed to install a missing package.

## Run locally

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s . -v
python experiments.py --episodes 100 --seed-start 0 --output-dir results
```

`navigation.py` exposes a Gymnasium-style `reset`/`step` environment. When Gymnasium is installed it subclasses `gymnasium.Env` and defines action and observation spaces. The core runner can also run without Gymnasium, but Gymnasium is needed for integration with Gym tools. No RL framework or GPU is required.

## Experimental design

- **World:** a 12 × 12 grid, 20% obstacle probability, four-direction movement, fixed start `(0, 0)`, initial goal `(11, 11)` and replacement goal `(0, 11)`. Map generation rejects maps where either goal is disconnected from the start. This is an easier, solvable-map benchmark, not a random sample of all possible maps.
- **Normal:** exact position and complete obstacle map.
- **Noise:** at each observation the reported position shifts by one cell with probability 0.30 (clipped at edges), and each obstacle cell independently flips with probability 0.04. The reported position is forced free in the observed map. Actions still affect the true position.
- **Partial:** only cells within Manhattan distance 2 of the true position are revealed; the rest are unknown. Observations are fresh each step; only the memory agent remembers previous observations. All agents treat unknown cells as free.
- **Goal change:** after 12 actions the goal changes and the next observation reveals it. The episode cannot terminate at the original goal before the switch, so every run is exposed to the change. This makes this scenario's episode length and task objective different from normal.
- **Agents:** A* replans on every observation; a second A* agent keeps the latest observation of each cell in memory; a greedy agent selects the visible legal move closest to the goal. Neither is learned. The greedy agent can cycle. The A* agent may fail when noisy maps show no path, or when unknown cells cause repeated replanning loops.
- **Matching:** each agent/condition uses the same map seeds. The noise generator has a separate deterministic stream per seed; agents may experience different noise later because they take different actions or terminate at different times. This is not identical per-step noise across agents.

## Metrics and interpretation

Success means reaching the applicable goal by 100 actions. A collision is an attempted action into an obstacle or outside the map; the robot remains in place. Mean steps across all episodes includes timeouts at 100; `mean_steps_successes` excludes failures. Goal-change recovery is **steps after the switch among successful goal-change episodes only**; failures are excluded and should be interpreted together with success rate. `success_change_pp` is scenario success percentage points minus the same agent's normal success percentage points. A positive change is possible: noise may break deterministic greedy loops. Success charts include marginal 95% Wilson intervals over map seeds. These intervals do not quantify paired differences between agents or establish causality; maps are shared across conditions and agents. These are descriptive results for the chosen seeds, not a real-world reliability guarantee.

## Included files

- `Navigation_Benchmark_Colab.ipynb` — standalone runnable notebook.
- `navigation.py` — environment and policies.
- `experiments.py` — experiment runner, summary, and plots.
- `test_navigation.py` — reproducibility, map, transition, and baseline checks.
- `results/visibility_sweep_summary.csv` and `visibility_sweep.png` — matched-seed comparison of two planners at visibility radii 1–4.
- `results/` — actual execution with seeds 0–99, 100 episodes per agent and scenario (1,200 total), plus an 800-episode visibility sweep; episode rows, settings, summary, and images.

## Limitations and next steps

The robot is a point on a grid; it has no dynamics, sensing latency, mapping memory, uncertainty model, training, or physical validation. Only one obstacle density, noise level, visibility radius and switch time are tested. Extend with parameter sweeps, paired statistical analysis over independent map seeds, learned policies, richer sensors, and physics-based simulation. Do not present this demonstration as completion of a broader research plan or a real robot deployment. If publishing, link your own repository and report exact settings and seeds.
