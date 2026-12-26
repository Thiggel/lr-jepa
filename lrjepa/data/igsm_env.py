"""Text environment and training dataset for iGSM problems.

An action is the index of a variable; executing it resolves the variable and
renders a sentence with its value.  A variable is feasible once its parents are
resolved.
"""

from __future__ import annotations

import random

from lrjepa.data.igsm import (
    CONST_OP,
    OPS,
    TEMPLATE_WORDS,
    Problem,
    action_phrase,
    prompt_sentences,
    sample_problem,
    step_sentence,
)
from lrjepa.data.trajectories import TrajectoryDataset
from lrjepa.data.vocab import Vocab

INVALID_OUTCOME = "The proposed action is invalid and the state is unchanged ."

OP_LABELS = {CONST_OP: 0, **{op: i + 1 for i, op in enumerate(OPS)}}

DEFAULT_ADJECTIVES = [
    "red", "blue", "green", "yellow", "purple", "orange", "silver", "golden",
    "small", "large", "old", "new", "round", "square", "heavy", "light",
    "shiny", "dark", "soft", "hard",
]
DEFAULT_NOUNS = [
    "apples", "keys", "pens", "boxes", "books", "coins", "cups", "hats",
    "stones", "cards", "shells", "beads", "nails", "ropes", "jars", "bells",
    "lamps", "forks", "tiles", "knots",
]

# Tokens that no sentence uses.  They keep the token ids equal to those of the
# checkpoints trained for the paper.
RESERVED_WORDS = [
    "delete", "insert", "replace", "recompute", "step", "after", "at",
    "start", ":",
]
RESERVED_OUTCOME_WORDS = "problem can no longer be solved".split()


class IGSMEnv:
    """Symbolic executor over an :class:`~lrjepa.data.igsm.Problem`."""

    def __init__(self, problem: "IGSMProblem", resolved=()):
        self.fp = problem
        self.p = problem.p
        self.resolved: list[int] = list(resolved)

    @property
    def resolved_set(self) -> set[int]:
        return set(self.resolved)

    def clone(self) -> "IGSMEnv":
        return IGSMEnv(self.fp, self.resolved)

    def feasible_actions(self) -> list[int]:
        """Unresolved variables with resolved parents."""
        done = self.resolved_set
        return [
            v.idx for v in self.p.vars
            if v.idx not in done and all(parent in done for parent in v.parents)
        ]

    def action_text(self, q: int) -> str:
        return action_phrase(self.p, q)

    def step(self, q: int) -> str:
        if q not in self.feasible_actions():
            raise ValueError(f"infeasible action {q}")
        self.resolved.append(q)
        return step_sentence(self.p, q)

    def step_or_invalid(self, q: int) -> str:
        """Execute any action; an infeasible one leaves the state unchanged."""
        if q not in self.feasible_actions():
            return INVALID_OUTCOME
        return self.step(q)

    @property
    def solved(self) -> bool:
        return self.p.query in self.resolved_set

    def remaining_necessary(self) -> int:
        """Number of unresolved ancestors of the query, query included."""
        return len(self.p.query_ancestors - self.resolved_set)


class IGSMProblem:
    """One iGSM problem as text, with its actions and necessary steps.

    ``key`` seeds the order in which the prompt lists the definitions.
    """

    def __init__(self, p: Problem, key: str = ""):
        self.p = p
        self.prompt_sentences = prompt_sentences(
            p, random.Random(f"stylized-flat-prompt:{key}")
        )
        self.params = [v.idx for v in p.vars]
        self.action_order = list(self.params)
        self.necessary = set(p.query_ancestors)
        self.query = p.query
        self.answer = p.answer
        self.values = p.values

    def make_env(self) -> IGSMEnv:
        return IGSMEnv(self)

    def solving_steps(self) -> list[tuple[str, str]]:
        """The action that computes the query, with its consequence."""
        q = self.p.query
        return [(action_phrase(self.p, q), step_sentence(self.p, q))]

    def op_label(self, q: int) -> int:
        return OP_LABELS[self.p.vars[q].op]


class IGSMDataset(TrajectoryDataset):
    """Training trajectories over freshly sampled iGSM problems.

    Args:
        modulus: all values are integers modulo this number.
        n_vars_range: minimum and maximum number of variables.
        leaf_prob: probability that a variable is a constant.
        steps_range: minimum and maximum number of necessary steps.
        strict_steps_range: raise if ``sample_max_tries`` samples miss
            ``steps_range`` instead of using the last one.
    """

    INVALID_OUTCOME = INVALID_OUTCOME

    def __init__(self, vocab: Vocab, size: int, seed: int,
                 modulus: int = 23, n_vars_range=(6, 12),
                 leaf_prob: float = 0.35, steps_range=(3, 9),
                 adjectives=None, nouns=None, strict_steps_range: bool = False,
                 sample_max_tries: int = 50, **kwargs):
        self.modulus = int(modulus)
        self.n_vars_range = tuple(n_vars_range)
        self.leaf_prob = float(leaf_prob)
        self.steps_range = tuple(steps_range)
        self.adjectives = list(adjectives or DEFAULT_ADJECTIVES)
        self.nouns = list(nouns or DEFAULT_NOUNS)
        self.strict_steps_range = bool(strict_steps_range)
        self.sample_max_tries = int(sample_max_tries)
        super().__init__(vocab, size, seed, op_range=self.steps_range, **kwargs)

    def problem(self, index: int):
        key = f"{self.seed}:{index}"
        rng = random.Random(key)
        p = sample_problem(
            rng, self.adjectives, self.nouns, self.modulus, self.n_vars_range,
            self.leaf_prob, self.steps_range, max_tries=self.sample_max_tries,
            strict_steps_range=self.strict_steps_range,
        )
        return IGSMProblem(p, key=key), rng

    def prompt(self, fp: IGSMProblem, rng: random.Random) -> list[str]:
        return prompt_sentences(fp.p, rng)


def build_igsm_vocab(modulus: int = 23, adjectives=None, nouns=None) -> Vocab:
    """Closed-form vocabulary of the iGSM sentences (whitespace tokens)."""
    tokens = (
        TEMPLATE_WORDS + RESERVED_WORDS
        + list(adjectives or DEFAULT_ADJECTIVES) + list(nouns or DEFAULT_NOUNS)
        + [str(i) for i in range(modulus)]
    )
    extra = set(INVALID_OUTCOME.split()) | set(RESERVED_OUTCOME_WORDS)
    return Vocab(tokens + sorted(extra - set(tokens)))
