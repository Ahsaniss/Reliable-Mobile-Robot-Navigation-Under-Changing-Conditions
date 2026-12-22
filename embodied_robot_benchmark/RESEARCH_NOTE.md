# Research note: mobile robot reliability under changing conditions

**Status:** completed exploratory simulation, using the implementation and results in this package. This is a portfolio research demonstration, not a claim of novel research or physical-robot validation.

## Question

How do range-sensor corruption and goal changes affect navigation success and collisions for a reactive controller and independently trained tabular Q-learning policies?

## Methods

A kinematic robot operates in a 10 × 10 continuous planar environment, with seven simulated range rays, circular obstacles, and a goal-bearing signal. Two rule-based controllers and three separately trained Q-learning controllers were tested on the same 50 map seeds in each of four scenarios. The Q agents were trained for 600 episodes each on separate map seeds, using normal sensing. Test maps were disjoint from training maps. Episodes lasted at most 120 actions. The main outcomes were task success and collision attempts; successful goal-change recovery times are also recorded.

## Observed results

The included evaluation has 1,000 episodes. Normal-condition success was 20% for the reactive policy and 96%, 28%, and 68% for Q-learning seeds 0, 1, and 2 respectively. Under goal change, the same policies achieved 18%, 82%, 6%, and 60% respectively. Under sensor dropout, success was 20%, 96%, 10%, and 86%, respectively. These are sample success rates over 50 common test maps per policy and scenario. See `results/summary.csv` for collisions, confidence intervals and all conditions, and `results/episodes.csv` for raw outcomes.

These runs demonstrate large variation across Q-learning seeds. They do not establish that Q-learning reliably beats the reactive method: only three models and one simple hand-crafted baseline were tested. The original reactive policy repeatedly collides in this environment. An additional vector-field policy provides a stronger local baseline. Goal-change tasks are not identical to normal tasks because they cannot finish until the goal switches. Training and hyperparameters were not validated in a separate tuning study. The confidence intervals in the summary quantify marginal map-level uncertainty for each fixed controller, not uncertainty across training runs or a paired treatment effect.

## Limitations and next steps

The robot is a simplified planar kinematic model; sensors are geometric range rays, not real visual perception. Obstacle maps are not checked for reachability. Training may not have converged; it covers only normal conditions. Additional work should include a stronger collision-aware controller, independent validation and test maps, more independent training runs, paired comparisons with uncertainty, sensor and environment severity sweeps, ablations, and a recognized physics simulator. Results should not be described as humanoid control, physical experiments, a novel algorithm, or proof of general embodied intelligence.

## Exploratory follow-up

A secondary sweep evaluated the already-trained policies on a separate set of 50 maps at four noise strengths and four dropout probabilities (2,000 additional episodes). The learned policies again behaved differently: at dropout probability 0.40, success was 98%, 2%, and 86% for Q-learning seeds 0, 1, and 2; the reactive controller succeeded on 14%. This variability is a central result, not a reason to select and report only the best seed. Dropout and noise can sometimes improve apparent performance by disrupting deterministic loops, so success need not decrease monotonically with corruption.

On the primary normal-condition test maps, the paired bootstrap success difference between seed 1 and the reactive controller was +8 percentage points, with a map-level percentile interval of −10 to +26 percentage points. The corresponding intervals for other fixed policies and conditions are in `results/paired_comparisons.csv`. These comparisons were added after inspecting the first results, use a weak baseline and do not capture variation across retraining; they are exploratory. See `RESEARCH_PROTOCOL.md` for full analysis details.

## Added vector-field comparison

After the initial analysis, a local vector-field controller was added and evaluated on the same primary test maps. It succeeded on all 50 test maps in each of the four primary conditions, with mean collision counts of 0.56, 0.66, 0.94 and 0.88 for normal, noise, dropout and goal change respectively. These descriptive outcomes do not establish general superiority, and the baseline and analyses were added after inspecting earlier results. See `results/paired_vs_vector_field.csv` and `severity_summary.csv` for the full comparisons. The earlier result descriptions remain for traceability.
