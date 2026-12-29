# Language-Reasoning JEPA

Code of the paper *Language-Reasoning JEPA: A Latent World Model for Planning over
Language* by Filipe Laitenberger, Patrick Haller and Alan Akbik (ICLR 2027).

LR-JEPA represents a reasoning problem and the steps taken so far as one latent state.
A predictor imagines the state that follows after a reasoning step, and a planner
compares sequences of steps by their imagined states before it executes the first one.
The model has no text decoder in this loop, because the environment writes down the
consequence of an executed step and the encoder reads it.

The repository contains

- the generators of the two problem families, **FSA** (rule application) and
  **iGSM** (arithmetic modulo 23, following [Ye et al., 2025](#citation)), with their
  environments,
- the world model, all training objectives and the planners,
- the baselines of the paper, and
- the training configurations of the main results and the ablations.

The [trained checkpoints](#checkpoints) are available on
[Hugging Face](https://huggingface.co/flaitenberger/lr-jepa).

## Installation

Python 3.10 or newer and PyTorch 2.4 or newer are required.

```bash
pip install -e .            # library and command line programs
pip install -e ".[dev]"     # additionally pytest and ruff
pytest                      # runs on the CPU in less than a minute
```

All programs use the GPU when one is available and accept `--device cpu`
(`device=cpu` for the training of the world model).

## Problem generators

Training samples new problems on the fly, so no data set has to be prepared. The
following commands write problems to a file.

```bash
# FSA: proofs through 6 to 10 layers (trained lengths) and 11 to 16 layers (longer)
python -m lrjepa.data.generate --data fsa --steps 6 10  --n-episodes 1000 --out fsa.jsonl
python -m lrjepa.data.generate --data fsa --steps 11 16 --n-episodes 1000 --out fsa_long.jsonl

# iGSM: 3 to 9 necessary operations (trained lengths) and larger graphs
python -m lrjepa.data.generate --data igsm --n-episodes 1000 --out igsm.jsonl
python -m lrjepa.data.generate --data igsm --steps 10 16 --n-vars 20 32 --n-episodes 1000 --out igsm_long.jsonl
```

Each line is one problem with the fields `prompt` (list of sentences), `actions` (all
actions of the problem), `n_necessary` (length of the shortest solution), `solution`
(a shortest solution as a list of `action`, `consequence` and the `feasible_actions` at
this step) and `answer`.

| Option | FSA | iGSM |
|---|---|---|
| `--steps LOW HIGH` | proof layers, where `L` layers need `2L - 1` steps | necessary operations |
| `--branching-factor N` | rules per state | |
| `--side-facts N` | rules per layer that do not help the proof | |
| `--n-vars LOW HIGH` | | number of variables in the graph |
| `--leaf-prob P` | | probability that a variable is a constant |
| `--problem-seed S` | seed of the problems | seed of the problems |

Both ends of a range are included. Many operations need many variables, so the iGSM
generator raises an error when it cannot reach the requested number of steps with the
given `--n-vars`.

The same problems are available in Python:

```python
import random

from lrjepa.data.fsa_env import FSADataset, build_fsa_vocab
from lrjepa.data.igsm_env import IGSMDataset, build_igsm_vocab

dataset = FSADataset(build_fsa_vocab(), size=1000, seed=97, depth_range=(6, 10))
# dataset = IGSMDataset(build_igsm_vocab(), size=1000, seed=97, steps_range=(3, 9))

problem, _ = dataset.problem(0)
print(" ".join(problem.prompt_sentences))

env = problem.make_env()
while not env.solved:
    action = random.choice(env.feasible_actions())
    print(env.action_text(action), "->", env.step(action))
```

`problem.necessary` is the set of actions on the shortest solution, and
`problem.action_order` lists all actions, feasible or not. `env.clone()` copies the state.
`examples/one_step_lookahead.py` shows how the parts fit together.

## Training

```bash
python -m lrjepa.training.train experiment=fsa_lrjepa seed=0
```

The configuration is composed with [Hydra](https://hydra.cc) from `configs/`, and every
value can be changed on the command line. A run writes `config.yaml`, `metrics.csv`,
`best.pt` (lowest validation loss) and `last.pt` to `runs/<experiment>-s<seed>`. The paper
evaluates `last.pt` of every FSA world model and of the iGSM world models without a
ranking head. It evaluates `best.pt` of `igsm_ranking` and of the language models.

| `experiment=` | Model |
|---|---|
| `fsa_lrjepa`, `igsm_lrjepa` | world model trained with latent prediction and SIGReg only, used for planning by goal distance |
| `fsa_lrjepa_td`, `igsm_lrjepa_td` | the same objective with a jointly trained temporal-difference (TD) energy head |
| `fsa_no_sigreg`, `igsm_no_sigreg` | world model without SIGReg |
| `fsa_no_prediction`, `igsm_no_prediction` | world model without latent prediction |
| `fsa_ranking`, `igsm_ranking` | earlier world model with an EMA target encoder, VICReg, auxiliary decoders and a ranking head |
| `fsa_ranking_dense` | `fsa_ranking` with all 19 positions of a trajectory and 26 candidate actions per position, the batch layout described in the paper (no published checkpoint uses it) |

## Planning

```bash
# TD head, iterative cross-entropy method, four imagined steps, longer FSA problems
python -m lrjepa.planning.evaluate --ckpt runs/fsa_lrjepa_td-s0/last.pt \
    --search icem --depth 4 --steps 11 16 --n-episodes 100 --out results/fsa_td_d4.json

# TD head, sampled walks with lookahead scores, four imagined steps, longer iGSM problems
python -m lrjepa.planning.evaluate --ckpt runs/igsm_lrjepa_td-s0/last.pt \
    --search walks --aggregate lookahead --population 256 --depth 4 \
    --steps 17 24 --n-vars 32 48 --n-episodes 100 --problem-seed 4242 --out results/igsm_td_d4.json

# distance to the goal state, one imagined step, iGSM at the trained lengths
python -m lrjepa.planning.evaluate --ckpt runs/igsm_lrjepa-s0/last.pt \
    --scorer goal_distance --search icem --out results/igsm_goal_distance.json

# ranking head, beam search
python -m lrjepa.planning.evaluate --ckpt runs/fsa_ranking-s0/last.pt \
    --search beam --depth 4 --steps 11 16 --n-episodes 100 --out results/fsa_ranking_d4.json
```

The result file contains a summary and every episode for the planner, for a policy that
chooses feasible actions at random and for a policy that takes the first feasible
action. `accuracy_at_budget` is the fraction of all problems solved within the given
multiple of the necessary number of steps, and an episode ends after four times this
number. Planners and reference policies choose from a shuffled list of feasible actions.

The comparison of search depths on iGSM uses `--search walks --aggregate lookahead`. The
planner samples up to `--population` random sequences of feasible actions, which contain
every feasible first action at least once, and shortens them to the length of the shortest
one. The score of every imagined state is standardized across the sequences at the same
depth. The cost of a sequence is the standardized score after its first action plus a
weighted mean of the scores at the later depths, with weights that decrease by the factor
`--discount` (0.8) per step, and the planner executes the first action of the sequence with
the lowest cost. The feasible actions along a sequence are read from the environment. This
rule was selected among several variants on problems of the same evaluation set.

### Planning with and without the predictor

`examples/one_step_lookahead.py` scores each feasible first action twice, once with the
state that the predictor imagines and once with the encoded true consequence, which
needs the environment instead of the predictor.

```bash
python examples/one_step_lookahead.py --ckpt runs/fsa_lrjepa_td-s0/last.pt --n-episodes 5
```

The energy head sees imagined endpoints during training. Scores of encoded consequences
are therefore outside its training distribution, and a fair comparison without the
predictor should train a head on encoded states. For language models this variant exists
as `--with-consequences` below.

## Checkpoints

The Hugging Face repository [`flaitenberger/lr-jepa`](https://huggingface.co/flaitenberger/lr-jepa)
contains 124 checkpoints (7.2 GB), one file `<name>-s<seed>.pt` per model and seed. The file
`SHA256SUMS` lists their checksums.

```bash
pip install huggingface_hub
# one file
hf download flaitenberger/lr-jepa fsa_lrjepa_td-s0.pt --local-dir checkpoints
# all seeds of one model
hf download flaitenberger/lr-jepa --include 'fsa_lrjepa_td-*' --local-dir checkpoints

python -m lrjepa.planning.evaluate --ckpt checkpoints/fsa_lrjepa_td-s0.pt \
    --search icem --depth 4 --steps 11 16 --n-episodes 100 --out results/fsa_td_d4.json
```

| Files | Seeds | Model |
|---|---|---|
| `fsa_lrjepa`, `igsm_lrjepa` | 7, 3 | LR-JEPA for planning by goal distance |
| `fsa_lrjepa_td`, `igsm_lrjepa_td` | 3 | LR-JEPA with the TD head |
| `fsa_no_sigreg`, `igsm_no_sigreg`, `fsa_no_prediction`, `igsm_no_prediction` | 3 | ablations of LR-JEPA |
| `fsa_td_on_frozen_lrjepa`, `fsa_td_on_frozen_random` | 3 | TD head on a frozen trained or random world model |
| `fsa_ranking`, `igsm_ranking` | 6, 3 | world model with the ranking head |
| `fsa_ranking_20m`, `_50m`, `_90m` | 3 | larger models with the ranking head |
| `fsa_ranking_<change>` | 3 | ablations of the ranking head |
| `fsa_lm`, `igsm_lm`, `fsa_lm_20m`, `_50m`, `_90m` | 3 | token-level language models |
| `fsa_semantic_world_model` | 3 | semantic world model |

The language models are evaluated with `python -m lrjepa.baselines.token_lm eval` and the
semantic world model with `python -m lrjepa.baselines.semantic_world_model eval`. All other
files belong to `lrjepa.planning.evaluate`. In Python,

```python
from lrjepa.training.build import load_checkpoint

model, vocab, cfg = load_checkpoint("checkpoints/fsa_lrjepa_td-s0.pt")
```

Each file stores the weights, the configuration and the number of training steps. The files
have been converted from the format of the original training code, and their weights are
unchanged. Several runs, among them all runs of `fsa_ranking` and its variants, ended
at a limit on the training time, so their number of steps can be smaller than the configured
maximum. The three files of
`fsa_td_on_frozen_lrjepa` start from `fsa_lrjepa` of seeds 0, 1 and 2 and share the seed of
the head, whereas those of `fsa_td_on_frozen_random` share the random world model and differ
in the seed of the head. `fsa_ranking_frozen_world_model` starts from
`fsa_ranking_no_energy_head_training`.

Looped language models, language models trained on serialized counterfactuals, heads on
frozen language models and the sentence-level language model are not included. They can be
trained with the commands below.

## Baselines

```bash
# token-level language models: transformer, looped, looped_injected
python -m lrjepa.baselines.token_lm train --data fsa --model transformer --max-seconds 1900 --out runs/lm
python -m lrjepa.baselines.token_lm eval --ckpt runs/lm/best.pt --problem-seed 97 --out results/lm.json
python -m lrjepa.baselines.token_lm eval --ckpt runs/lm/best.pt --depth 4 --out results/lm_lookahead.json

# sentence-level language model, optionally with a looped state network
python -m lrjepa.baselines.sentence_lm train --data fsa --max-steps 40000 --out runs/sentence_lm
python -m lrjepa.baselines.sentence_lm eval --ckpt runs/sentence_lm/last.pt --out results/sentence_lm.json

# energy or state-value head on the states of a frozen language model
python -m lrjepa.baselines.frozen_lm_heads train --lm runs/lm/best.pt --head energy --out runs/lm_energy
python -m lrjepa.baselines.frozen_lm_heads eval --ckpt runs/lm_energy/head.pt --depth 4 --out results/lm_energy.json

# semantic world model
python -m lrjepa.baselines.semantic_world_model train --max-steps 40000 --out runs/swm
python -m lrjepa.baselines.semantic_world_model eval --ckpt runs/swm/last.pt --depth 4 --out results/swm.json
```

`--depth D` of the language model searches over `D` steps by likelihood.
`--with-consequences` lets the state-value head read the true consequence of each
candidate action. `--counterfactuals` trains the language model on the serialized
counterfactual rollouts that LR-JEPA sees. The problem options of the generators apply to
all `eval` commands, for example `--steps 11 16` for the longer FSA problems.

## Reproducing the paper

All results use several seeds (`seed=0`, `seed=1`, ...).

| Result | Training | Evaluation |
|---|---|---|
| Planning with the TD head by depth | `{fsa,igsm}_lrjepa_td` | `--depth 1`, `2`, `4`, `8` with `--search icem --steps 11 16` (FSA) or `--search walks --aggregate lookahead --population 256 --steps 17 24 --n-vars 32 48 --problem-seed 4242` (iGSM), `--n-episodes 100` |
| Planning by goal distance | `{fsa,igsm}_lrjepa`, `_no_sigreg`, `_no_prediction` | `--scorer goal_distance --search icem` |
| Ranking head | `fsa_ranking`, `igsm_ranking` | `--search beam --depth 4` |
| TD head on a frozen world model | `experiment=fsa_lrjepa_td init_from=runs/fsa_lrjepa-s0/last.pt freeze_backbone=true`, repeated for the world models of seeds 0, 1 and 2 with `seed=0` | as for the TD head |
| TD head on a random world model | `experiment=fsa_lrjepa_td freeze_backbone=true` | as for the TD head |
| Model sizes 20M, 50M, 90M | `experiment=fsa_ranking size=20m train.max_steps=null train.max_seconds=3600` (50M 5400 s, 90M 7200 s) | as for the ranking head |

The larger language models use `--d-model 384 --n-layers 8` (20M), `512` and `16` (50M),
and `768` and `13` (90M) with the same training times as the LR-JEPA models of their size.

The ablations change `experiment=fsa_ranking` by the following overrides.

| Ablation | Override |
|---|---|
| without hindsight ranking | `objective.hindsight_long_horizon_rank.weight=0` |
| without goal-swap ranking | `objective.mismatched_goal_rank.weight=0` |
| without horizon ranking | `objective.geo_horizon_rank.weight=0` |
| without feasibility ranking | `objective.energy_cf_feasibility_rank.weight=0` |
| without energy losses | the four overrides above and `objective.geo_advantage_mse.weight=1` |
| without any training of the energy head | the four overrides above and `objective.geo_advantage_mse.weight=0` |
| ranking head on the frozen world model | `init_from=<run without any training of the energy head>/last.pt freeze_backbone=true` |
| encoder and predictor frozen at random initialization | `freeze_backbone=true` |
| encoder frozen at random initialization | `model.encoder_mode=frozen` |
| quasimetric energy head | `model.energy_head_kind=quasimetric` |
| MLP predictor | `model.predictor_kind=mlp` |
| without latent prediction | `objective.latent_pred.weight=0` |
| without reconstruction of counterfactual states | `objective.counterfactual_state.weight=0` |
| without both | `objective.latent_pred.weight=0 objective.counterfactual_state.weight=0` |
| without VICReg | `objective.vicreg.weight=0` |
| SIGReg instead of VICReg | `objective.vicreg.weight=0 objective.sigreg.weight=1` |
| without language model head | `objective.intent_prior_lm.weight=0` |
| without action decoder | `objective.observed_action_ldad.weight=0` |

### Settings that differ from the text of the paper

The configurations follow the runs behind the reported numbers. They differ from the
description in the paper in the following points.

- `fsa_lrjepa*` uses batches of 38 problems with one position per problem and 6 infeasible,
  2 redundant and 2 rollout counterfactuals. The dense batches that the paper describes
  are those of `fsa_ranking_dense`.
- The published token-level language models use learned absolute positions, while the
  training command defaults to rotary embeddings. The loader reads the kind from the file.
- `igsm_lrjepa*` uses batches of 8 and a SIGReg weight of 0.1.
- `fsa_lrjepa` trains for 3,000 steps, `fsa_lrjepa_td` and the two ablations for 1,600.
  `fsa_no_prediction` uses a SIGReg weight of 0.5.
- The FSA models of width 128 have about 2 million trainable parameters and the iGSM
  models of width 256 about 7 million. Models with an EMA encoder store a second copy.
- The longer iGSM problems have 10 to 16 necessary operations.
- During the search of the semantic world model, the feasible actions after an imagined
  step come from the environment.

### Example episodes

`examples/traces_pw128_id_ood.txt` contains complete episodes of LR-JEPA at depth 4 and of
the token-level language model on identical FSA problems of the trained and of longer lengths.

### Not included

The result files of the paper and the natural-language proof-of-concept experiment on web
text are not part of this repository.

## Layout

```
configs/            Hydra configurations (data, experiment, size)
examples/           one-step lookahead with and without the predictor, example episodes
lrjepa/data/        problem generators, environments, training trajectories
lrjepa/models/      encoder, predictor, energy heads, language models
lrjepa/objectives/  prediction, SIGReg and VICReg, ranking, TD and text losses
lrjepa/planning/    beam search, iterative cross-entropy method, evaluation
lrjepa/training/    training of the world model
lrjepa/baselines/   language models, frozen heads, semantic world model
tests/              generators, metric, training
```

## Citation

```bibtex
@inproceedings{laitenberger2027lrjepa,
  title     = {Language-Reasoning {JEPA}: A Latent World Model for Planning over Language},
  author    = {Laitenberger, Filipe and Haller, Patrick and Akbik, Alan},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

The iGSM problems follow the design of Ye et al., *Physics of Language Models: Part 2.1,
Grade-School Math and the Hidden Reasoning Process*. The generator in this repository is an
independent implementation. If you use the iGSM problems, please also cite

```bibtex
@inproceedings{ye2025physics,
  title     = {Physics of Language Models: Part 2.1, Grade-School Math and the Hidden Reasoning Process},
  author    = {Ye, Tian and Xu, Zicheng and Li, Yuanzhi and Allen-Zhu, Zeyuan},
  booktitle = {International Conference on Learning Representations},
  year      = {2025}
}
```

The code is released under the MIT license.
