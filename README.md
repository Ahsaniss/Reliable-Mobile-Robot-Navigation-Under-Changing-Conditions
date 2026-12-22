# Reliable Mobile-Robot Navigation Under Changing Conditions

A reproducible simulation study of how simple mobile-robot controllers respond to noisy range readings, sensor dropout, and a changing goal. The project compares two rule-based controllers with three independently trained tabular Q-learning agents on matched test maps.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1wcCy3dAYLJRftQjtSM2qtr_EC212VZt-?usp=sharing)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![Status](https://img.shields.io/badge/status-exploratory-orange)

**Research question:** How do changing observations and goals affect navigation success and collisions, and how much do learned policies vary across training runs?

> **Scope:** This is an exploratory, simplified 2D kinematic simulation. It is not a physical-robot, humanoid-control, camera-perception, or sim-to-real experiment. The additional analysis was developed after inspecting initial results, so it is not a preregistered confirmatory study.

## Contents

- [Project overview](#project-overview)
- [Experimental setup](#experimental-setup)
- [Results from the included run](#results-from-the-included-run)
- [Run the project](#run-the-project)
- [Repository structure](#repository-structure)
- [Limitations and future work](#limitations-and-future-work)
- [Author](#author)

## Project overview

The simulated robot moves through a continuous 10 × 10 world with circular obstacles. At each step, it receives seven geometric range readings and a relative goal bearing and distance, then chooses a turn-and-move action. If its attempted motion hits an obstacle or boundary, it remains in place and the attempt is recorded as a collision.

![Example robot trajectory and obstacles](embodied_robot_benchmark/results/robot_example.png)

*Example trajectory for the reactive controller in a goal-change episode. This is one test map, not an aggregate result.*

### Controllers

- **Reactive:** a hand-designed rule uses the current range readings and goal bearing.
- **Vector field:** a hand-designed controller combines goal attraction with local obstacle repulsion.
- **Q-learning:** three separate tabular policies are trained using different training seeds and map sets. They use a discretized representation of goal bearing and nearby obstacles.

### Evaluation conditions

| Condition | What changes |
| --- | --- |
| Normal | Accurate range readings and a fixed target. |
| Range noise | Gaussian noise is added to range readings; standard deviation is 0.12 simulation units. |
| Sensor dropout | Each range reading is dropped with probability 0.22 and reported as maximum range. |
| Goal change | The target changes after action 45; the new goal is then observable. |

In the goal-change scenario, episodes cannot end at the original target before the switch. Its success rate therefore reflects a different task, not just a direct change from normal performance.

## Experimental setup

- **Training:** 600 episodes for each of three Q-learning agents, using normal-condition observations.
- **Primary evaluation:** 50 held-out map seeds per controller and condition: 5 controllers × 4 conditions × 50 maps = **1,000 episodes**.
- **Sensitivity sweep:** 50 separate held-out map seeds at four noise levels and four dropout levels: 5 controllers × 8 settings × 50 maps = **2,000 episodes**.
- **Seed separation:** training maps, primary evaluation maps and sensitivity-sweep maps use distinct seed ranges. Controllers and conditions are compared on matched evaluation map seeds.
- **Metrics:** task success, attempted collisions, steps, and recovery after a goal change. Recovery averages include successful goal-change episodes only.
- **Uncertainty:** result plots show marginal 95% Wilson intervals for success rates. Paired bootstrap comparisons resample matched test maps; they describe uncertainty for the fixed trained policies and do not include retraining uncertainty.

Exact settings, episode-level results, Q tables, and training returns are available in [`embodied_robot_benchmark/results/`](embodied_robot_benchmark/results/).

## Results from the included run

The table reports success on **50 test maps per controller and condition**. Values come from [`summary.csv`](embodied_robot_benchmark/results/summary.csv); they are sample results for this simulator and its selected seeds.

| Controller | Normal | Range noise | Sensor dropout | Goal change |
| --- | ---: | ---: | ---: | ---: |
| Reactive | 20% | 20% | 20% | 18% |
| Vector field | 100% | 100% | 100% | 100% |
| Q-learning, seed 0 | 96% | 98% | 96% | 82% |
| Q-learning, seed 1 | 28% | 16% | 10% | 6% |
| Q-learning, seed 2 | 68% | 70% | 86% | 60% |

The vector-field controller performed well on these maps, while the three learned policies varied considerably. The result does not prove that either method is generally superior: there are only three trained Q agents, and each success estimate uses 50 maps. The Q agents also had different training map sets, so training-seed and training-data effects are not separated.

![Success rates with marginal 95 percent Wilson confidence intervals](embodied_robot_benchmark/results/results.png)

### Sensitivity to sensor quality

The additional evaluation varies the strength of range noise and the probability of sensor dropout on a second held-out map set. The lines below are descriptive; noise or dropout can sometimes disrupt deterministic loops, so success need not change monotonically.

![Success rates across sensor noise and dropout levels](embodied_robot_benchmark/results/severity_sweep.png)

### Training curves

![Rolling average training returns for three Q-learning agents](embodied_robot_benchmark/results/training_curve.png)

*These curves show exploratory training returns, not evaluation success.*

## Run the project

### Google Colab

1. Open the [project notebook in Colab](https://colab.research.google.com/drive/1wcCy3dAYLJRftQjtSM2qtr_EC212VZt-?usp=sharing).
2. If needed, select **File → Save a copy in Drive**.
3. Select **Runtime → Run all**. A CPU runtime is sufficient. The notebook installs missing dependencies and writes the project modules into the session.
4. Review the tables, figures and failure cases. The final cell creates a results ZIP for download.

The notebook link must have sharing enabled for the intended audience. Running the full training and sensitivity sweep takes longer than a quick test; the configuration cell lets you change episode and map counts.

### Local execution

From the repository root:

```bash
python -m pip install -r embodied_robot_benchmark/requirements.txt
cd embodied_robot_benchmark
python -m unittest discover -s . -p "test*.py" -v
python run_experiments.py --train-episodes 600 --eval-episodes 50 --output local_run
```

The local command retrains the agents and runs the primary evaluation. The Colab notebook also runs the paired analysis and sensitivity sweep (see `research_analysis.py`).

## Repository structure

```text
.
├── README.md
├── Mobile_Robot_Research_Colab.ipynb
├── Mobile_Robot_Research_Extended.zip
└── embodied_robot_benchmark/
    ├── robot_benchmark.py        # simulator and controllers
    ├── run_experiments.py        # training and primary evaluation
    ├── research_analysis.py      # paired bootstrap and sensitivity sweep
    ├── test_robot.py, test_research.py
    ├── RESEARCH_NOTE.md, RESEARCH_PROTOCOL.md
    ├── grid_baseline/            # earlier grid-world baseline
    └── results/                  # CSVs, settings, Q tables, figures
```

| Path | Contents |
| --- | --- |
| [`robot_benchmark.py`](embodied_robot_benchmark/robot_benchmark.py) | Simulator and controller implementations. |
| [`run_experiments.py`](embodied_robot_benchmark/run_experiments.py) | Training and primary evaluation runner. |
| [`research_analysis.py`](embodied_robot_benchmark/research_analysis.py) | Paired bootstrap and sensor-severity sweep. |
| [`episodes.csv`](embodied_robot_benchmark/results/episodes.csv) | Primary evaluation outcomes for each episode. |
| [`summary.csv`](embodied_robot_benchmark/results/summary.csv) | Aggregate primary evaluation results. |
| [`paired_comparisons.csv`](embodied_robot_benchmark/results/paired_comparisons.csv), [`paired_vs_vector_field.csv`](embodied_robot_benchmark/results/paired_vs_vector_field.csv) | Matched-map comparisons against the two rule-based references. |
| [`severity_summary.csv`](embodied_robot_benchmark/results/severity_summary.csv), [`severity_episodes.csv`](embodied_robot_benchmark/results/severity_episodes.csv) | Aggregate and episode-level sensor-sensitivity results. |
| [`settings.json`](embodied_robot_benchmark/results/settings.json), [`severity_settings.json`](embodied_robot_benchmark/results/severity_settings.json) | Experiment settings and map seeds. |

## Limitations and future work

This study uses a simple kinematic robot and geometric range sensors. Obstacles are static circles; maps are not checked for reachability; failed movements can lead to repeated collision attempts; and no physical dynamics or real-world testing are included. The rule-based controllers are simple, the learned state representation is small, and 600 training episodes may not be enough for convergence.

Future work could add more independent training runs, a separate validation set, stronger established navigation baselines, memory ablations, varied environments, and a recognized physics simulator. Any broader claims would require additional evaluation.

## Author

Muhammad Ahsan Raza  
BS Software Engineering, Government College University Faisalabad
