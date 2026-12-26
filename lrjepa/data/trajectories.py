"""Training trajectories shared by both domains.

A *problem* object describes one task instance and creates environments.  A
subclass of :class:`TrajectoryDataset` only has to implement ``problem``; this
module then

1. samples a correct solution (optionally with a few redundant steps),
2. picks an anchor state on it, and
3. attaches counterfactual actions at that state: feasible ones, infeasible
   ones (premises still missing) and redundant ones (already executed), each
   with its observed consequence and, for horizons above one, with random
   feasible continuations.

The problem interface is ``prompt_sentences``, ``params`` (all actions),
``action_order`` (all actions in a fixed order), ``necessary`` (actions of the
shortest solution), ``query``, ``answer``, ``values``, ``op_label(action)`` and
``make_env()``.  The
environment interface is ``feasible_actions()``, ``action_text(action)``,
``step(action)``, ``step_or_invalid(action)``, ``clone()``, ``solved``,
``resolved``, and ``remaining_necessary()``.
"""

from __future__ import annotations

import random

from torch.utils.data import Dataset

from lrjepa.data.vocab import Vocab


class TrajectoryDataset(Dataset):
    """Solutions with counterfactual actions, as lists of token ids.

    Every item is a deterministic function of ``(seed, index)``.

    Args:
        op_range: minimum and maximum number of necessary steps.
        distractor_prob, max_distractors: redundant but valid steps mixed into
            the sampled solution.
        geo_rank_k: number of feasible counterfactual actions at the anchor.
        geo_rank_horizons: horizons (in actions) from which the rollout length
            of an item is drawn; ``geo_rank_horizon`` is used if this is empty.
        geo_rank_rollouts: random continuations per candidate action.
        geo_rank_rollout_for_h1: also emit (one-step) rollouts at horizon one.
        invalid_counterfactual_k: infeasible actions at the anchor.
        invalid_counterfactual_unresolved_only: exclude already executed
            actions from the infeasible ones.
        invalid_counterfactual_resolved_k: already executed actions at the
            anchor.
        rollout_counterfactual_k: infeasible and already executed actions at
            every later state of the random continuations.
        rollout_solution_prob: probability that a continuation follows the
            shortest solution instead of a random feasible action.
        depth_uniform_anchors: draw the anchor uniformly in steps-to-go
            instead of uniformly in the position on the trajectory.
        anchors_necessary_only: move the anchor to a necessary step.
        hindsight_long_rollout, hindsight_long_max: additional random feasible
            rollouts from the anchor with a horizon up to the remaining
            trajectory length, optionally capped.
        all_action_supervision: emit the text of every action and its
            feasibility at every step.
    """

    #: Text observed after an action that cannot be executed.
    INVALID_OUTCOME: str

    def __init__(
        self,
        vocab: Vocab,
        size: int,
        seed: int,
        op_range: tuple = (3, 15),
        distractor_prob: float = 0.15,
        max_distractors: int = 2,
        geo_rank_k: int = 0,
        geo_rank_horizon: int = 1,
        geo_rank_horizons=None,
        geo_rank_rollouts: int = 1,
        geo_rank_rollout_for_h1: bool = False,
        invalid_counterfactual_k: int = 0,
        invalid_counterfactual_unresolved_only: bool = False,
        invalid_counterfactual_resolved_k: int = 0,
        rollout_counterfactual_k: int = 0,
        rollout_solution_prob: float = 0.0,
        depth_uniform_anchors: bool = False,
        anchors_necessary_only: bool = False,
        hindsight_long_rollout: bool = False,
        hindsight_long_max: int | None = None,
        all_action_supervision: bool = False,
    ):
        if not 0.0 <= rollout_solution_prob <= 1.0:
            raise ValueError(
                f"rollout_solution_prob must be in [0, 1]: {rollout_solution_prob}"
            )
        self.vocab = vocab
        self.size = size
        self.seed = seed
        self.op_range = tuple(op_range)
        self.distractor_prob = distractor_prob
        self.max_distractors = max_distractors
        self.geo_rank_k = geo_rank_k
        self.geo_rank_horizon = max(1, int(geo_rank_horizon))
        self.geo_rank_horizons = tuple(
            max(1, int(h)) for h in (geo_rank_horizons or [])
        )
        self.geo_rank_rollouts = max(1, int(geo_rank_rollouts))
        self.geo_rank_rollout_for_h1 = bool(geo_rank_rollout_for_h1)
        self.invalid_counterfactual_k = max(0, int(invalid_counterfactual_k))
        self.invalid_counterfactual_unresolved_only = bool(
            invalid_counterfactual_unresolved_only
        )
        self.invalid_counterfactual_resolved_k = max(
            0, int(invalid_counterfactual_resolved_k)
        )
        self.rollout_counterfactual_k = max(0, int(rollout_counterfactual_k))
        self.rollout_solution_prob = float(rollout_solution_prob)
        self.depth_uniform_anchors = bool(depth_uniform_anchors)
        self.anchors_necessary_only = bool(anchors_necessary_only)
        self.hindsight_long_rollout = bool(hindsight_long_rollout)
        self.hindsight_long_max = (
            None if hindsight_long_max is None else max(1, int(hindsight_long_max))
        )
        self.all_action_supervision = bool(all_action_supervision)

    def __len__(self) -> int:
        return self.size

    def problem(self, index: int):
        """Return ``(problem, rng)`` for one item."""
        raise NotImplementedError

    def prompt(self, fp, rng: random.Random) -> list[str]:
        """Prompt sentences of one item."""
        return fp.prompt_sentences

    # ------------------------------------------------------------------
    def __getitem__(self, index: int) -> dict:
        fp, rng = self.problem(index)
        encode = self.vocab.encode
        horizon = self.geo_rank_horizon
        if self.geo_rank_horizons:
            # Separate random stream: the horizon does not change the trajectory.
            horizon = random.Random(f"{self.seed}:{index}:ga-horizon").choice(
                self.geo_rank_horizons
            )

        env = fp.make_env()
        position = {action: i for i, action in enumerate(fp.params)}
        out: dict = {
            key: []
            for key in (
                "steps", "actions", "op", "value", "remaining", "resolved_n",
                "necessary", "var_idx",
            )
        }
        action_feasible: list[list[int]] = []
        trace: list = []
        n_redundant = 0
        while not env.solved:
            feasible = env.feasible_actions()
            if self.all_action_supervision:
                feasible_set = set(feasible)
                action_feasible.append(
                    [int(a in feasible_set) for a in fp.action_order]
                )
            needed = [a for a in feasible if a in fp.necessary]
            redundant = [a for a in feasible if a not in fp.necessary]
            take_redundant = (
                redundant
                and n_redundant < self.max_distractors
                and rng.random() < self.distractor_prob
            )
            action = rng.choice(redundant if take_redundant else needed)
            trace.append(action)
            n_redundant += int(action not in fp.necessary)
            out["actions"].append(encode(env.action_text(action)))
            out["steps"].append(encode(env.step(action)))
            out["op"].append(fp.op_label(action))
            out["value"].append(fp.values[action])
            out["remaining"].append(env.remaining_necessary())
            out["resolved_n"].append(len(env.resolved))
            out["necessary"].append(int(action in fp.necessary))
            out["var_idx"].append(min(position[action], 11))

        prompt = [encode(sentence) for sentence in self.prompt(fp, rng)]
        out.update(
            prompt=prompt,
            answer=fp.answer,
            n_necessary=len(fp.necessary),
            n_vars=len(fp.params),
            index=index,
            query_idx=min(position[fp.query], 11),
            ancestors=sorted(min(position[a], 11) for a in fp.necessary),
        )
        if self.all_action_supervision:
            start = fp.make_env()
            out["action_candidate_tokens"] = [
                encode(start.action_text(a)) for a in fp.action_order
            ]
            out["action_feasible"] = action_feasible
        if self.geo_rank_k and len(trace) > 1:
            out.update(self._counterfactuals(fp, trace, out["steps"], horizon, rng, index))
        return out

    # ------------------------------------------------------------------
    def _counterfactuals(self, fp, trace, steps, horizon, rng, index) -> dict:
        """Candidate actions, consequences and rollouts at one anchor state."""
        encode = self.vocab.encode
        if self.depth_uniform_anchors:
            # Uniform in steps-to-go up to the generator's maximum; larger
            # draws are clamped to the start of this trajectory.
            cap = self.op_range[1] + self.max_distractors
            to_go = 1 + rng.randrange(max(cap, 1))
            t_star = len(trace) - min(to_go, len(trace))
        else:
            t_star = rng.randrange(len(trace))
        if self.anchors_necessary_only and trace[t_star] not in fp.necessary:
            # The next necessary step of the trajectory, or else the previous.
            later = [i for i in range(t_star, len(trace))
                     if trace[i] in fp.necessary]
            earlier = [i for i in range(t_star) if trace[i] in fp.necessary]
            t_star = later[0] if later else earlier[-1]
        env = fp.make_env()
        for action in trace[:t_star]:
            env.step(action)
        executed = trace[t_star]

        feasible = env.feasible_actions()
        alternatives = [a for a in feasible if a != executed]
        rng.shuffle(alternatives)
        alternatives = alternatives[: self.geo_rank_k]
        infeasible = [
            a for a in fp.action_order
            if a != executed
            and a not in feasible
            and not (
                self.invalid_counterfactual_unresolved_only and a in env.resolved
            )
        ]
        rng.shuffle(infeasible)
        alternatives.extend(infeasible[: self.invalid_counterfactual_k])
        if self.invalid_counterfactual_resolved_k:
            resolved = [
                a for a in fp.action_order
                if a in env.resolved and a not in alternatives
            ]
            rng.shuffle(resolved)
            alternatives.extend(resolved[: self.invalid_counterfactual_resolved_k])
        if not alternatives:
            return {}

        ga = {
            "ga_t": t_star,
            "ga_horizon": horizon,
            "ga_alt_actions": [encode(env.action_text(a)) for a in alternatives],
            "ga_alt_steps": [
                encode(env.clone().step_or_invalid(a)) for a in alternatives
            ],
        }
        if horizon > 1 or self.geo_rank_rollout_for_h1:
            keys = ["ga_rollout_steps", "ga_rollout_actions"]
            if self.rollout_counterfactual_k:
                keys += ["ga_rollout_cf_actions", "ga_rollout_cf_kinds"]
            for key in keys:
                ga[key] = []
            for candidate in (executed, *alternatives):
                rollouts = [
                    self._rollout(fp, env, candidate, steps[:t_star], horizon, rng)
                    for _ in range(self.geo_rank_rollouts)
                ]
                for i, key in enumerate(keys):
                    ga[key].append([r[i] for r in rollouts])
        if self.hindsight_long_rollout:
            ga.update(self._hindsight_rollouts(env, len(trace) - t_star, index))
        return ga

    def _rollout(self, fp, env, candidate, history, horizon, rng):
        """One continuation of ``horizon`` actions starting with ``candidate``.

        Returns the observed steps (history included), the action phrases, and
        the infeasible (kind 1) or already executed (kind 2) actions offered
        before every later action.
        """
        encode = self.vocab.encode
        roll_env = env.clone()
        actions = [encode(env.action_text(candidate))]
        observed = [*history, encode(roll_env.step_or_invalid(candidate))]
        cf_actions: list = [[]]
        cf_kinds: list = [[]]
        for _ in range(1, horizon):
            if roll_env.solved:
                break
            feasible = roll_env.feasible_actions()
            if not feasible:
                break
            if self.rollout_counterfactual_k:
                k = self.rollout_counterfactual_k
                feasible_set = set(feasible)
                premature = [
                    a for a in fp.action_order
                    if a not in feasible_set and a not in roll_env.resolved
                ]
                resolved = [a for a in fp.action_order if a in roll_env.resolved]
                rng.shuffle(premature)
                rng.shuffle(resolved)
                half = (k + 1) // 2
                premature, resolved = premature[:half], resolved[:half]
                cf_actions.append(
                    [encode(roll_env.action_text(a)) for a in (premature + resolved)[:k]]
                )
                cf_kinds.append(([1] * len(premature) + [2] * len(resolved))[:k])
            action = None
            if (
                self.rollout_solution_prob > 0.0
                and rng.random() < self.rollout_solution_prob
            ):
                on_path = [a for a in feasible if a in fp.necessary]
                if on_path:
                    action = on_path[rng.randrange(len(on_path))]
            if action is None:
                action = feasible[rng.randrange(len(feasible))]
            actions.append(encode(roll_env.action_text(action)))
            observed.append(encode(roll_env.step(action)))
        return observed, actions, cf_actions, cf_kinds

    def _hindsight_rollouts(self, env, remaining, index) -> dict:
        """Random feasible rollouts up to the remaining trajectory length."""
        rng = random.Random(f"{self.seed}:{index}:hl")
        if self.hindsight_long_max is not None:
            remaining = min(remaining, self.hindsight_long_max)
        horizon = 1 + rng.randrange(max(remaining, 1))
        rollouts = []
        for _ in range(self.geo_rank_rollouts):
            roll_env = env.clone()
            sequence = []
            for _ in range(horizon):
                feasible = [] if roll_env.solved else roll_env.feasible_actions()
                if not feasible:
                    break
                action = feasible[rng.randrange(len(feasible))]
                sequence.append(self.vocab.encode(roll_env.action_text(action)))
                roll_env.step(action)
            rollouts.append(sequence)
        return {"ga_hl_h": horizon, "ga_hl_actions": rollouts}
