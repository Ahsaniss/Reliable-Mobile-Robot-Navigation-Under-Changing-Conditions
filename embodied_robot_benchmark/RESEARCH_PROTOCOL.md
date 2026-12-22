# Research protocol and reproducibility guide

## Research question

How sensitive are simple mobile-robot controllers to sensor corruption and changing goals, and how much do the results vary across independently trained Q-learning policies?

## Study type and status

This is an exploratory, simulated comparison, designed as a scholarship-application portfolio project. The paired comparison and severity sweep were added after the initial results were inspected: **this is not a preregistered confirmatory study**. No claim of novelty or statistical significance across all research questions is made.

## Design and splits

The primary experiment uses a kinematic robot, seven simulated range rays, a relative goal-bearing signal, and circular obstacles. All controllers receive the same observation types, although the Q policy discretizes range and bearing and discards distance. Three Q agents are trained independently using 600 normal-condition episodes each. The training world seeds are 100000–100599, 110000–110599 and 120000–120599. They are disjoint across agents and disjoint from the primary test seeds 0–49. The reactive and vector-field controllers do not train. Four conditions are evaluated on the same 50 test map seeds per controller (1,000 episodes). Each test seed also determines a separate deterministic observation-noise stream; the actual observations differ when trajectories differ.

A secondary sensitivity analysis uses the saved agents without retraining and test map seeds 1000–1049, disjoint from the default primary test and training seeds. It varies noise standard deviation over 0, 0.08, 0.16, 0.32 and per-ray dropout probability over 0, 0.10, 0.25, 0.40. Each point uses 50 matched maps for each controller (2,000 episodes total). The simulation does not guarantee map reachability. There is no separate tuning set; no inference about general robot populations should be made.

## Outcomes and analysis

Primary outcomes are success by the 120-action limit and collision attempts per episode. Successful goal-change recovery is measured from action 45 to reaching the changed goal, excluding failures; report alongside success rate. The goal-change scenario forces exposure to the switch, changing the task and episode horizon compared with normal.

`summary.csv` contains success proportions and marginal 95% Wilson intervals per fixed trained model across maps. `paired_comparisons.csv` compares each fixed policy with the chosen reactive or vector-field baseline on matching test map seeds. It reports the mean per-map success difference in percentage points and a percentile 95% map bootstrap interval using 5,000 resamples with replacement and random seed 2026. These intervals condition on the already-trained models: they do not include uncertainty from training, hyperparameter selection, or map-generating assumptions. Multiple comparisons are exploratory and are not adjusted. Comparing separately trained policies trained on different map sets confounds initialization and training data. Severity lines are descriptive and have no uncertainty bars; see episode CSVs for raw data.

## Reproduction

Run the notebook with the default values to retrain and regenerate the primary experiment, paired comparisons, severity sweep, plots and raw data. `settings.json` and `severity_settings.json` record seeds and settings; `q_seed_*.npy` contains learned tables; `training_returns.npy` records training episode returns. Exact floating-point reproducibility may vary by hardware and package version; the software requirements specify minimum, not pinned, versions. For an archival experiment, record the actual environment and pin dependencies.

## Important limitations

The original reactive baseline is weak and can repeatedly collide; the vector-field controller is an additional but still simple baseline. Q-learning is tabular and may not converge in 600 episodes. The environment uses simplified kinematic turn-and-move actions, not physical robot dynamics. Sensing is geometric rays, not camera images. Obstacles are static circles, contacts block motion without termination, and no real robot, humanoid or manipulation experiment was performed. Three training runs are too few for robust conclusions across learned policies. For publication-level work, use a stronger baseline, many independently seeded training runs and held-out environments, preregister hypotheses, compare agents with paired analyses across maps and training seeds, account for multiple comparisons, evaluate on a recognized robotics benchmark and physics simulator, and carefully validate collision and sensor models.
