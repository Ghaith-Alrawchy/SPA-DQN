# SPA-DQN: semantic-priority-aware DQN MAC scheduling

Code, trained models and results for the paper

> G. Alrawchy and H. S. Al-Raweshidy, "Semantic-priority-Aware DQN MAC Scheduling: An Evidence-Driven Architectural
> Refinement Under Congestion", *IET Networks* (under review).

A base station serves N users in a single-cell downlink. Each user has a critical and a routine queue. In every slot the
scheduler picks one user and a transmit power. The DQN scheduler observes the queue lengths of both classes and the
channel. Its reward penalises lost critical and routine packets separately, is scaled to the number of users and
charges a price for transmit energy.

## Contents

```
code/spa_dqn.py             simulator, rule-based schedulers, central and shared Q-networks, training, command line
scripts/run_rules.py        rule-based schedulers on the test episodes          -> results/rules/
scripts/evaluate_models.py  stored models at P_low, with empty queues excluded, service gaps, power choices
                                                                                 -> results/derived/
scripts/make_tables.py      every table of the paper and the Supporting Information -> TABLES.md
scripts/fig2_qvalues.py     Fig. 2                                               -> figures/
scripts/figs_benchmark.py   Figs. 4, 5 and 6                                     -> figures/
results/dqn/<config>/       per trained model: a JSON file (settings, training curve, test results) and its weights
results/rules/              test results of the rule-based schedulers
results/derived/            output of scripts/evaluate_models.py
TABLES.md                   output of scripts/make_tables.py
SHA256SUMS                  checksums of the files in results/
```

## Requirements

Python 3.9 or later with numpy, scipy, matplotlib and pillow (`pip install -r requirements.txt`). No GPU is needed.
The scripts have been run with Python 3.9 and 3.13.

## Checking a stored model

```
python code/spa_dqn.py evaluate results/dqn/dqn_proposed/dqn_proposed_N16_s1.json
```

The command runs the model on the 20 test episodes and compares the result with the one stored in the JSON file, to
a relative tolerance of 1e-9. Of the 800 stored models, 798 agree. The other two were trained on Windows
(`shared_capped_L0.7`, seed 7, and `shared_6levels_capped_L0.7`, seed 5). On Linux they differ in the fourth
significant digit, for example a critical loss of 21.671% against the stored 21.670%. No value in the paper changes.

## Rebuilding the tables and figures

```
python scripts/run_rules.py          # about 10 min
python scripts/evaluate_models.py    # about 15 min
python scripts/make_tables.py
python scripts/fig2_qvalues.py
python scripts/figs_benchmark.py
```

## About the code

The experiments were run during the study with several versions of the simulator, each adding an option such as the
shared per-user network or the capped rate model. `code/spa_dqn.py` joins them in one file:

- options that no experiment in the paper uses were removed;
- the default settings are those of the proposed scheduler (energy price, discount factor 0.9, exploration time
  constant 50,000 steps), so that `train` without options trains it;
- the `evaluate` command and the service-gap measurements of `scripts/evaluate_models.py` were added.

Every stored model and every rule result was evaluated again with this file. The results are those reported in the
paper, apart from the two models described above.

## Training

The proposed scheduler (N = 16, Load = 0.9):

```
python code/spa_dqn.py train --n 16 --name dqn_proposed --seed 1
```

The shared per-user network and the capped rate model:

```
python code/spa_dqn.py train --n 16 --name shared --seed 1 --shared_hidden 64 --set state_mode=LIGHT_AGE
python code/spa_dqn.py train --n 16 --name capped --seed 1 \
    --set load=0.5 mcs_cap=7.4063 dist_mode=uniform_area bsr_delay=3 bsr_quant=4 state_mode=LIGHT_AGE
```

Every setting of a stored model is in its JSON file (`cfg` and `args`). Each configuration was trained with seeds 1
to 10. Test episodes use seeds 42, 52, ..., 232, and validation episodes seeds 9000, 9010, ..., 9040.

## Configurations

| Folder | Paper | Setting |
|---|---|---|
| dqn_proposed | Tables II, V, VI, VIII | proposed scheduler, N = 4 to 32 |
| dqn_proposed_second_set | Table III | proposed scheduler, a second set of ten seeds |
| dqn_price_50 ... dqn_price_500 | Table III | energy price 50, 100, 400, 500 |
| dqn_trained_at_plow | Table II | trained and run at P_low |
| dqn_light_age | Section VI-D | LIGHT+AGE state, idealised rate model |
| ref_design, ref_* | Table IV, Fig. 2 | reference design (occupancy penalty, beta = 0.99) and its ablations |
| queue_penalty* | Section VI-B.1 | queue-occupancy penalty in place of drop penalties |
| starvation_* | Table V | starvation weight 0, 0.25, 4 |
| kcrit_*, knorm_*, beta_* | Table VI | reward values changed one at a time |
| whigh_* | Section IV-B | critical weight W_high |
| state_*_h256 | Table VII | LIGHT, FULL and EXTENDED states with 256 hidden units |
| capped_* | Tables X, S2, S5; Section VI-D | capped rate model |
| isolation_*_L0.35 | Section VI-H | the three changes of the capped rate model one at a time |
| shared, shared_capped_* | Tables II, III, VIII, X, S5 | shared per-user network |
| shared_6levels* | Table III, Section VI-H | shared per-user network with six power levels |

In the file names, `_L0.5` is the load, `N16` the number of users and `s1` the training seed.

## Licence

MIT (see LICENSE).
