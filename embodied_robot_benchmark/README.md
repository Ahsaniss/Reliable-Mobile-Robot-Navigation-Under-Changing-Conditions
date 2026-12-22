# Reliable Perception and Navigation Under Changing Conditions

A reproducible, CPU-friendly simulation study for a prospective master's applicant. It combines a continuous-space mobile robot with range sensors and the earlier discrete grid benchmark. It investigates how observation corruption and changing goals affect robot control, comparing two rule-based controllers with three independently trained tabular Q-learning controllers.

## Run in Colab

Unzip the project and upload `Mobile_Robot_Research_Colab.ipynb` to Google Colab; choose **Runtime → Run all**. The notebook contains its source code, so no other upload is needed. It trains three models, runs tests, evaluates them, displays charts, and offers a results ZIP. The default 600 training episodes per seed and 50 evaluation maps per condition are a demonstration, not a converged benchmark. Increase episode counts for a longer study. It requires NumPy, pandas and Matplotlib, normally available in Colab; the setup cell installs missing packages. A CPU is sufficient.

## Locally

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s . -p 'test_robot.py' -v
python run_experiments.py --train-episodes 600 --eval-episodes 50 --output results
```

## Experimental design

The robot moves in a continuous 10 × 10 planar world with circular obstacles. At each action it turns left, keeps its heading or turns right, and moves forward a fixed distance. This is a kinematic approximation, **not** a rigid-body simulator or full differential-drive dynamics. Obstacles are randomly placed, separated from one another and the start and goals. Paths are not guaranteed to be solvable; the observation is seven range rays, relative goal bearing and distance. The robot is not given an obstacle map. An attempted motion that hits an obstacle or boundary is blocked and counted as a collision. Position, target bearing and range geometry are simulated, not camera outputs.

- **Normal:** accurate seven-ray ranges.
- **Noise:** independent Gaussian range noise (standard deviation 0.12 units), clipped to sensor range.
- **Dropout:** each ray independently drops with probability 0.22 and is reported as maximum range. This optimistic convention can cause collisions.
- **Goal change:** after action 45 the goal changes; the next observation provides the new relative bearing and distance. Episodes cannot terminate at the original goal before this change. This condition is therefore a different task from normal, and success differences mix this task change with recovery difficulty.

A reactive obstacle-avoidance rule and a local vector-field controller use current readings. The Q-learning controller uses three discretized goal-bearing bins and three binary proximity features; it does not observe goal distance and has no memory. Training uses only normal conditions and tabular one-step Q-learning with epsilon-greedy exploration. Controllers are evaluated without exploration. Three independent training seeds use separate training map ranges; evaluation maps use the same seeds across controllers and conditions. Training defaults to 600 episodes per seed and can be insufficient for convergence. Selection bias, hyperparameter tuning, and evaluation on noisy training data are not addressed.

## Data and interpretation

`results/episodes.csv` has a row for each controller, scenario and test map. `summary.csv` contains success rates, collision counts, steps including timeouts, and recovery time among successful changed-goal episodes only. `results.png` shows individual controllers with marginal 95% Wilson intervals across evaluation maps. Controllers share map seeds, so their outcomes are paired; these intervals are **not** confidence intervals for differences, and separate training seeds are not independent test maps. `training_curve.png` displays exploratory training returns, not evaluation scores. `settings.json`, Q tables and raw training returns enable reproduction. Sensor RNGs restart for each controller/condition with matched map seeds, but different trajectories and episode lengths mean the sensed world is not identical after the first step.

The included `results/` contains actual runs: 3 independently trained Q agents and 2 rule-based controllers, 4 scenarios, 50 test maps per combination (1,000 evaluation episodes); 600 training episodes for each Q agent. `grid_baseline/` includes the earlier grid experiment, with its own code, notebook, and results. They are separate studies, not directly comparable.

## Research limitations

This is a portfolio-scale study, not evidence of a novel algorithm, a publication-ready benchmark, physical robot behavior, humanoid control, neural policies or sim-to-real transfer. Range readings and goal bearings are idealized except for the declared corruptions. Circle obstacles lack geometry variety, collisions do not terminate, maps are not guaranteed reachable, no dynamic obstacles are modeled, and only a few noise and dropout levels are evaluated. Q-learning may underperform a hand-designed controller. The experiment uses modest compute, limited seeds, and a small state representation. Before making stronger claims, increase independent training runs and held-out maps, tune baselines on a separate validation set, report paired comparisons and uncertainty over training seeds, conduct perturbation and memory ablations, use a validated physics simulator and real sensors, and compare against established navigation or RL methods. Consult the intended supervisor about scope.

## Additional research analysis

The notebook also computes paired success differences against the reactive controller using a 5,000-resample map bootstrap, and runs an additional sensor severity sweep on 50 separate test maps per setting. The secondary sweep consists of 2,000 episodes. These analyses are exploratory and were added after seeing the original results. The bootstrap intervals condition on each fixed learned model and do not account for training-run uncertainty. See `RESEARCH_PROTOCOL.md` for exact splits, estimands and limitations; `results/paired_comparisons.csv`, `severity_episodes.csv`, `severity_summary.csv`, `severity_settings.json` and `severity_sweep.png` contain the analysis outputs.
