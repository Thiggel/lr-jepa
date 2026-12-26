"""Text environment and training dataset for FSA problems.

``problem(index)`` samples a new problem for every index, so a pass over
``train_size`` items never repeats a problem.  An action is the index of a rule
in ``problem.rules`` and its text is the sentence of the rule, for example
"If c3 is north and c3 is amber, then c4 is cobalt.".
"""

from __future__ import annotations

import random

from lrjepa.data.fsa import (
    INVALID_OUTCOME,
    MARKER_WORDS,
    STATE_WORDS,
    FsaProblem,
    expert_derivation,
    render_fact,
    sample_fsa_problem,
)
from lrjepa.data.trajectories import TrajectoryDataset
from lrjepa.data.vocab import Vocab


class FSAEnv:
    """Symbolic executor over an :class:`FsaProblem`."""

    def __init__(self, problem: "FSATextProblem", state=None, applied=None):
        self.fp = problem
        self.state = set(problem.p.initial) if state is None else set(state)
        self._applied: list[int] = [] if applied is None else list(applied)

    @property
    def resolved(self) -> list:
        """Rules with an already derived conclusion."""
        state = self.state
        return [
            q for q in self.fp.action_order
            if self.fp.p.rules[q].conclusion in state
        ]

    @property
    def resolved_set(self) -> set:
        return set(self.resolved)

    def clone(self) -> "FSAEnv":
        return FSAEnv(self.fp, self.state, self._applied)

    def feasible_actions(self) -> list:
        state = self.state
        return [
            q for q in self.fp.action_order
            if self.fp.p.rules[q].conclusion not in state
            and all(fact in state for fact in self.fp.p.rules[q].antecedents)
        ]

    def action_text(self, q) -> str:
        return self.fp.p.rules[q].text

    def step(self, q) -> str:
        rule = self.fp.p.rules[q]
        if rule.conclusion in self.state or not all(
            fact in self.state for fact in rule.antecedents
        ):
            raise ValueError(f"infeasible FSA action {q}: {rule.text}")
        self.state.add(rule.conclusion)
        self._applied.append(q)
        return render_fact(rule.conclusion)

    def step_or_invalid(self, q) -> str:
        rule = self.fp.p.rules[q]
        if rule.conclusion in self.state or not all(
            fact in self.state for fact in rule.antecedents
        ):
            return INVALID_OUTCOME
        return self.step(q)

    @property
    def solved(self) -> bool:
        return self.fp.p.target in self.state

    def remaining_necessary(self) -> int:
        state = self.state
        return sum(
            1 for q in self.fp.necessary
            if self.fp.p.rules[q].conclusion not in state
        )


class FSATextProblem:
    """One FSA problem as text, with its actions and shortest proof."""

    def __init__(self, p: FsaProblem):
        self.p = p
        goal = f"Prove that {render_fact(p.target)}"
        self.prompt_sentences = (
            [render_fact(fact) for fact in sorted(p.initial)]
            + [rule.text for rule in p.rules]
            + [goal]
        )
        self.params = list(range(len(p.rules)))
        self.action_order = list(self.params)
        # Rule sentences double as action phrases; they must be distinct.
        texts = {rule.text for rule in p.rules}
        if len(texts) != len(p.rules):
            raise ValueError(f"duplicate rule text in {p.problem_id}")
        expert = expert_derivation(p)
        by_id = {rule.rule_id: q for q, rule in enumerate(p.rules)}
        self.expert_order = [by_id[app.rule.rule_id] for app in expert]
        self.necessary = set(self.expert_order)
        self.query = self.expert_order[-1]
        self.answer = p.answer
        self.values = {q: 0 for q in self.params}

    def make_env(self) -> FSAEnv:
        return FSAEnv(self)

    def solving_steps(self) -> list[tuple[str, str]]:
        """Actions that derive the target, each with its consequence."""
        outcome = render_fact(self.p.target)
        return [(self.p.rules[q].text, outcome) for q in self.action_order
                if self.p.rules[q].conclusion == self.p.target]

    def op_label(self, q) -> int:
        return 0


class _ForcedFirstRandrange(random.Random):
    """Random stream with a prescribed result for the first ``randrange`` call.

    ``TrajectoryDataset`` draws the anchor position with its first
    ``randrange`` call, so this class places the anchor.  The other draws use
    ``choice`` and ``shuffle`` and stay unaffected.
    """

    def __init__(self, seed_key, forced: int):
        super().__init__(seed_key)
        self._forced = int(forced)
        self._used = False

    def randrange(self, *args, **kwargs):
        if not self._used:
            self._used = True
            return self._forced
        return super().randrange(*args, **kwargs)


class FSADataset(TrajectoryDataset):
    """Training trajectories over freshly sampled FSA problems.

    A problem has ``depth_range`` layers, and its shortest proof through L
    layers takes 2L - 1 rule applications.

    With ``anchors_per_problem = 0`` every item draws one random anchor on its
    trajectory.  A value A > 0 enumerates the anchors: item i belongs to problem
    i // A and its anchor is step (i % A) modulo the proof length, so every step
    of every trajectory receives counterfactual actions.  This mode requires
    ``depth_uniform_anchors=False``.
    """

    INVALID_OUTCOME = INVALID_OUTCOME

    def __init__(self, vocab: Vocab, size: int, seed: int,
                 depth_range=(6, 10), branching_factor: int = 4,
                 side_facts_per_step: int = 2,
                 anchors_per_problem: int = 0, **kwargs):
        self.anchors_per_problem = int(anchors_per_problem)
        if self.anchors_per_problem and kwargs.get("depth_uniform_anchors"):
            raise ValueError(
                "dense anchors require depth_uniform_anchors=False "
                "(the anchor must be the first random draw)"
            )
        d_lo, d_hi = int(depth_range[0]), int(depth_range[1])
        if d_lo < 1 or d_hi < d_lo:
            raise ValueError(f"bad depth_range {depth_range}")
        self.depth_range = (d_lo, d_hi)
        self.branching_factor = int(branching_factor)
        self.side_facts_per_step = int(side_facts_per_step)
        kwargs.setdefault("max_distractors", 0)
        super().__init__(
            vocab, size, seed,
            op_range=(2 * d_lo - 1, 2 * d_hi - 1),
            distractor_prob=kwargs.pop("distractor_prob", 0.0),
            **kwargs,
        )

    def problem(self, index: int):
        anchor = None
        if self.anchors_per_problem:
            index, anchor = divmod(int(index), self.anchors_per_problem)
        depth_rng = random.Random(f"{self.seed}:{index}:fsa-depth")
        depth = depth_rng.randint(*self.depth_range)
        p = sample_fsa_problem(
            seed=int(self.seed), index=int(index), depth=depth,
            branching_factor=self.branching_factor,
            side_facts_per_step=self.side_facts_per_step,
        )
        fp = FSATextProblem(p)
        if anchor is None:
            return fp, random.Random(f"{self.seed}:{index}:t")
        # Proof length is 2*depth - 1 (state + marker per layer).
        forced_t = anchor % len(fp.expert_order)
        return fp, _ForcedFirstRandrange(f"{self.seed}:{index}:t", forced_t)


def build_fsa_vocab(depth_cap: int = 64) -> Vocab:
    """Closed-form vocabulary for the FSA renderer (whitespace tokens).

    Every sentence the domain renders is built from state/marker words
    (bare, comma- and period-suffixed), constants ``c0..c{depth_cap}``,
    ``-side`` words, and a fixed template lexicon; no scanning needed.
    """
    words: set[str] = set()
    bases = list(STATE_WORDS) + list(MARKER_WORDS) + [
        f"{w}-side" for w in STATE_WORDS
    ]
    for base in bases:
        words.update({base, f"{base},", f"{base}."})
    words.update(f"c{i}" for i in range(depth_cap + 1))
    words.update("If then and is not does Prove that prove: apply rule: "
                 "using facts: ; .".split())
    words.update(INVALID_OUTCOME.split())
    return Vocab(sorted(words))
