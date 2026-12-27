"""Model predictive planning in the latent space of a trained world model.

At every step the planner encodes the reasoning so far, encodes the text of the
candidate actions, imagines the consequences of action sequences with the
latent predictor, and executes the first action of the best sequence.  The
environment then appends the true consequence to the text and planning starts
again.

The first action of a sequence is chosen among the feasible actions.  In beam
search and iCEM, later actions come from all actions of the problem that have not
been executed, since their feasibility after imagined steps is unknown to the
planner.  The search ``walks`` samples sequences in which every action is feasible
after the preceding ones, and it reads this feasibility from the environment.
"""

from __future__ import annotations

import math
import random

import torch
import torch.nn.functional as F

from .compute import ComputeCounter
from .episodes import episode_record, step_limit

SCORERS = ("energy", "goal_distance")
SEARCHES = ("beam", "icem", "walks")
AGGREGATES = ("mean_prefix", "endpoint", "lookahead")
CHUNK = 4096


def goal_distance(states: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
    """Mean absolute difference of the normalised states [N, D] to the closest
    of the goals [G, D].

    The predictor is trained on normalised targets, so predicted and encoded
    states are comparable after layer normalisation only.
    """
    states = F.layer_norm(states.float(), states.shape[-1:])
    goals = F.layer_norm(goals.float(), goals.shape[-1:])
    return (states.unsqueeze(1) - goals.unsqueeze(0)).abs().mean(-1).amin(1)


class Planner:
    """Latent planner with beam search or iCEM.

    Args:
        scorer: ``energy`` uses the learned energy head.  ``goal_distance``
            uses the distance of the imagined endpoint to the encoded state in
            which the target has just been derived, so the planner is told how
            a solution ends.
        depth: number of imagined steps.
        aggregate: score of a sequence under the energy head, either the mean
            energy over all imagined states or the energy of the last one.
            ``lookahead`` standardises the scores of every depth across all
            sequences and adds the discounted mean over the later depths to
            the score of the first step.  It also applies to
            ``goal_distance``, which otherwise uses the endpoint only.
        discount: weight ratio of successive depths under ``lookahead``.
        beam_size: beams that are extended at every depth.
        branch: continuations that are kept per beam.
        population, iterations, elite_frac, momentum, smoothing, keep_elites:
            iCEM settings.  Sequences are sampled from a categorical
            distribution over the first action and a Markov chain over the
            later ones, both of which are refitted to the elites.
            ``population`` is also the number of random walks.
        cap_mult: an episode ends after this multiple of the necessary steps.
    """

    def __init__(self, model, vocab, device, max_len: int,
                 scorer: str = "energy", search: str = "beam", depth: int = 1,
                 aggregate: str = "mean_prefix",
                 beam_size: int = 64, branch: int = 4,
                 population: int = 128, iterations: int = 3,
                 elite_frac: float = 0.1, momentum: float = 0.3,
                 smoothing: float = 0.05, keep_elites: float = 0.3,
                 cap_mult: float = 4.0, discount: float = 0.8):
        for value, allowed in ((scorer, SCORERS), (search, SEARCHES),
                               (aggregate, AGGREGATES)):
            if value not in allowed:
                raise ValueError(f"{value!r} is not one of {allowed}")
        if depth < 1:
            raise ValueError("depth must be at least 1")
        if aggregate == "lookahead" and search == "icem":
            raise ValueError("lookahead scores are relative to one set of "
                             "sequences and cannot be compared across iterations")
        self.model = model.eval()
        self.vocab = vocab
        self.device = device
        self.max_len = int(max_len)
        self.scorer = scorer
        self.search = search
        self.depth = int(depth)
        self.aggregate = aggregate
        self.beam_size = int(beam_size)
        self.branch = max(int(branch), 1)
        self.population = int(population)
        self.iterations = int(iterations)
        self.elite_frac = float(elite_frac)
        self.momentum = float(momentum)
        self.smoothing = float(smoothing)
        self.keep_elites = float(keep_elites)
        self.cap_mult = float(cap_mult)
        self.discount = float(discount)
        self.counter = ComputeCounter()
        self._elites: list[list] = []

    # -------------------------------------------------------------- encoding
    def _encode(self, histories: list[list[int]]) -> torch.Tensor:
        """State after the last token of every history."""
        histories = [h[-self.max_len:] for h in histories]
        last = torch.tensor([len(h) - 1 for h in histories], device=self.device)
        tokens = torch.full((len(histories), int(last.max()) + 1),
                            self.vocab.pad_id, dtype=torch.long)
        for row, history in zip(tokens, histories):
            row[: len(history)] = torch.tensor(history)
        hidden = self.model.encode(tokens.to(self.device))
        self.counter.backbone(*tokens.shape)
        return hidden[torch.arange(len(histories), device=self.device), last]

    def _encode_actions(self, history: list[int],
                        phrases: list[list[int]]) -> torch.Tensor:
        """Every phrase is read directly after the history and does not see the
        other phrases, so one pass encodes all of them."""
        context = history[-self.max_len:]
        self.counter.backbone(1, len(context) + sum(map(len, phrases)))
        return self.model.encode_candidates_in_context(
            context, phrases, self.device)

    def _encode_goals(self, problem, history: list[int]) -> torch.Tensor:
        return self._encode([
            history + self.vocab.encode(action) + self.vocab.encode(outcome)
            for action, outcome in problem.solving_steps()
        ])

    # --------------------------------------------------------------- scoring
    def _score(self, sequences: list[list], ctx: dict) -> torch.Tensor:
        """Score of every action sequence (lower is better).

        ``None`` entries, which appear when no action is left, keep the state.
        """
        scores = torch.cat([
            self._score_chunk(sequences[i: i + CHUNK], ctx)
            for i in range(0, len(sequences), CHUNK)
        ])
        return self._lookahead(scores) if scores.ndim == 2 else scores

    def _lookahead(self, scores: torch.Tensor) -> torch.Tensor:
        """Combines the scores [N, H] of all imagined states of N sequences."""
        scores = scores.float()
        if len(scores) > 1:
            scores = (scores - scores.mean(0)) / (scores.std(0) + 1e-6)
        weights = self.discount ** torch.arange(
            scores.shape[1] - 1, device=scores.device, dtype=scores.dtype)
        return scores[:, 0] + (scores[:, 1:] * weights).sum(1) / weights.sum()

    def _score_chunk(self, sequences: list[list], ctx: dict) -> torch.Tensor:
        state, initial, codes = ctx["state"], ctx["states"][0], ctx["codes"]
        n, depth = len(sequences), len(sequences[0])
        actions = torch.zeros(n, depth, state.shape[-1], dtype=state.dtype,
                              device=self.device)
        mask = torch.zeros(n, depth, dtype=torch.bool, device=self.device)
        for i, sequence in enumerate(sequences):
            for h, action in enumerate(sequence):
                if action is not None:
                    actions[i, h] = codes[action]
                    mask[i, h] = True
        root = state.expand(n, -1)
        past = ()
        if self.model.predictor_kind == "causal":
            past = (
                torch.stack(ctx["states"]).expand(n, -1, -1),
                torch.stack(ctx["actions"]).expand(n, -1, -1)
                if ctx["actions"] else actions[:, :0],
            )
        endpoint, path = self.model.imagine(
            root, actions, mask, *past, return_prefixes=True)
        self.counter.latent(n, depth)
        lookahead = self.aggregate == "lookahead" and depth > 1
        if self.scorer == "goal_distance":
            if lookahead:
                return torch.stack([goal_distance(path[:, h], ctx["goals"])
                                    for h in range(1, depth + 1)], 1)
            return goal_distance(endpoint, ctx["goals"])
        initial = initial.expand(n, -1)
        if self.aggregate == "endpoint" or depth == 1:
            self.counter.energy_forwards += n
            return self.model.energy(root, endpoint, initial, float(depth))
        self.counter.energy_forwards += n * depth
        energies = torch.stack([
            self.model.energy(root, path[:, h], initial, float(h))
            for h in range(1, depth + 1)
        ], 1)
        return energies if lookahead else energies.mean(1)

    # ---------------------------------------------------------------- search
    def _continuations(self, sequence: list, pool: list, ctx: dict) -> list:
        """The actions that may follow ``sequence`` during the search."""
        return [a for a in pool if a not in sequence]

    def _beam(self, roots: list, pool: list, ctx: dict):
        """Every first action starts a beam.  At each depth the ``beam_size``
        best sequences are extended by all actions they do not contain yet, and
        the ``branch`` best continuations of each are kept."""
        sequences = [[root] for root in roots]
        scores = self._score(sequences, ctx)
        for _ in range(2, self.depth + 1):
            groups = []
            for i in torch.argsort(scores)[: self.beam_size].tolist():
                beam = sequences[i]
                rest = self._continuations(beam, pool, ctx)
                groups.append([beam + [a] for a in rest] or [beam + [None]])
            flat = self._score([q for group in groups for q in group], ctx)
            sequences, kept, start = [], [], 0
            for group in groups:
                group_scores = flat[start: start + len(group)]
                best = torch.argsort(group_scores)[: self.branch]
                sequences += [group[i] for i in best.tolist()]
                kept.append(group_scores[best])
                start += len(group)
            scores = torch.cat(kept)
        return sequences, scores

    def _icem(self, roots: list, pool: list, ctx: dict, rng: random.Random):
        """Categorical iCEM over sequences of distinct actions.

        The elites of the previous environment step, shifted by one action,
        join the first iteration.
        """
        actions = list(dict.fromkeys(roots + pool))
        index = {a: i for i, a in enumerate(actions)}
        n, root_set = len(actions), set(roots)
        first = [1.0 / len(roots) if a in root_set else 0.0 for a in actions]
        chain = [[1.0 / n] * n for _ in range(n)]

        def draw(weights, allowed):
            w = [max(weights[index[a]], 0.0) for a in allowed]
            total = sum(w)
            if total <= 0:
                return allowed[rng.randrange(len(allowed))]
            x, cumulative = rng.random() * total, 0.0
            for a, weight in zip(allowed, w):
                cumulative += weight
                if x <= cumulative:
                    return a
            return allowed[-1]

        def complete(prefix):
            sequence = list(prefix)
            while len(sequence) < self.depth:
                allowed = self._continuations(sequence, pool, ctx) \
                    if sequence else roots
                if not allowed:
                    sequence.append(None)
                elif not sequence:
                    sequence.append(draw(first, allowed))
                else:
                    sequence.append(draw(chain[index[sequence[-1]]], allowed))
            return sequence

        kept = [
            complete([a for a in q[1:] if a in index])
            for q in self._elites if len(q) > 1 and q[1] in root_set
        ][: max(1, int(self.keep_elites * self.population))]
        elites, elite_scores = [], None
        all_sequences, all_scores = [], []
        for _ in range(self.iterations):
            sampled = [complete([])
                       for _ in range(max(1, self.population - len(kept)))]
            sequences = [list(q) for q in
                         dict.fromkeys(tuple(q) for q in kept + sampled)]
            scores = self._score(sequences, ctx)
            all_sequences += sequences
            all_scores.append(scores)
            n_elites = max(2, math.ceil(self.elite_frac * len(sequences)))
            candidates = sequences + elites
            if elites:
                scores = torch.cat([scores, elite_scores])
            chosen, seen = [], set()
            for i in torch.argsort(scores).tolist():
                if tuple(candidates[i]) not in seen:
                    seen.add(tuple(candidates[i]))
                    chosen.append(i)
                if len(chosen) == n_elites:
                    break
            elites, elite_scores = [candidates[i] for i in chosen], scores[chosen]
            self._refit(first, chain, elites, index, root_set)
            kept = elites[: max(1, int(self.keep_elites * len(elites)))]
        self._elites = elites
        return all_sequences, torch.cat(all_scores)

    def _refit(self, first, chain, elites, index, root_set) -> None:
        """Moves both sampling distributions towards the elite frequencies."""
        m, eps, n = self.momentum, self.smoothing, len(index)
        for a, i in index.items():
            frequency = sum(q[0] == a for q in elites) / len(elites)
            uniform = (a in root_set) / len(root_set)
            first[i] = m * first[i] + (1 - m) * (
                (1 - eps) * frequency + eps * uniform)
        counts: dict = {}
        for q in elites:
            for a, b in zip(q, q[1:]):
                if a is not None and b is not None:
                    row = counts.setdefault(index[a], [0] * n)
                    row[index[b]] += 1
        for i, row in counts.items():
            total = sum(row)
            for j in range(n):
                chain[i][j] = m * chain[i][j] + (1 - m) * (
                    (1 - eps) * row[j] / total + eps / n)

    def _walks(self, roots: list, ctx: dict, rng: random.Random):
        """Random walks through the feasible actions.

        Every feasible first action starts at least one walk.  A walk ends when
        it reaches the goal, and all walks are cut to the length of the
        shortest one, so the length does not reveal which walk reached it.
        """
        extra = max(0, self.population - len(roots))
        sequences = []
        for first in roots + [rng.choice(roots) for _ in range(extra)]:
            env, walk = ctx["env"].clone(), [first]
            env.step(first)
            while len(walk) < self.depth and not env.solved:
                feasible = list(env.feasible_actions())
                if not feasible:
                    break
                walk.append(rng.choice(feasible))
                env.step(walk[-1])
            sequences.append(walk)
        length = min(map(len, sequences))
        sequences = [walk[:length] for walk in sequences]
        return sequences, self._score(sequences, ctx)

    # --------------------------------------------------------------- episode
    @torch.no_grad()
    def plan_episode(self, problem, seed: int) -> dict:
        """Solves one problem and returns the statistics of the episode."""
        rng = random.Random(seed)
        env = problem.make_env()
        encode = self.vocab.encode
        history = [t for s in problem.prompt_sentences for t in encode(s)]
        limit = step_limit(problem, self.cap_mult)
        self.counter.episodes += 1
        self._elites = []
        states, codes_taken = [self._encode([history])[0]], []
        steps = distractors = 0
        while not env.solved and steps < limit:
            roots = list(env.feasible_actions())
            if not roots:
                break
            rng.shuffle(roots)
            done = set(env.resolved)
            pool = [q for q in problem.action_order if q not in done]
            needed = roots if self.depth == 1 else \
                list(dict.fromkeys(roots + pool))
            codes = self._encode_actions(
                history, [encode(env.action_text(q)) for q in needed])
            ctx = {
                "env": env,
                "state": states[-1],
                "states": states,
                "actions": codes_taken,
                "codes": dict(zip(needed, codes)),
            }
            if self.scorer == "goal_distance":
                ctx["goals"] = self._encode_goals(problem, history)
            if self.search == "icem" and self.depth > 1:
                sequences, scores = self._icem(roots, pool, ctx, rng)
            elif self.search == "walks" and self.depth > 1:
                sequences, scores = self._walks(roots, ctx, rng)
            else:
                sequences, scores = self._beam(roots, pool, ctx)
            action = sequences[int(torch.argmin(scores))][0]
            self._elites = [q for q in self._elites if q[0] == action]
            distractors += int(action not in problem.necessary)
            history = history + encode(env.action_text(action))
            history = history + encode(env.step(action))
            codes_taken.append(ctx["codes"][action])
            states.append(self._encode([history])[0])
            steps += 1
        return episode_record(problem, env, steps, distractors)
