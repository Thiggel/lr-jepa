"""FSA: length-controlled logical-deduction problems with branching rule chains.

Each problem is a finite-state automaton unrolled over ``depth`` layers:

* constants ``c0 .. cD`` are the positions along the chain;
* ``c0`` is given a *state* word and a *marker* word;
* every layer has ``K`` locally plausible transitions of the form
  ``marker(c_t) & state(c_t) -> state'(c_{t+1})``, each followed by
  ``state'(c_{t+1}) -> marker'(c_{t+1})``;
* exactly one of the ``K`` transitions can be derived from the facts known at
  that point, while the others are textually coherent dead ends;
* ``side_facts_per_step`` adds rules that are applicable but lie off the proof,
  so that several valid actions compete at every step.

The shortest proof has ``2D - 1`` rule applications (``D`` states and ``D - 1``
markers), and every later marker and state depends on every earlier one.
``depth`` is the only length parameter, and state words are reused at distinct
constants, so problems of any length are well formed.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

# A fact is (subject, relation, object, polarity), e.g. ("c3", "is", "amber", "+").
Fact = tuple[str, ...]

STATE_WORDS: tuple[str, ...] = (
    "amber", "cobalt", "ivory", "olive", "ruby", "slate", "coral", "lime",
    "pearl", "teal", "maple", "cedar", "hazel", "birch", "juniper", "willow",
    "laurel", "orchid", "violet", "poppy", "elm", "granite", "harbor", "meadow",
)
MARKER_WORDS: tuple[str, ...] = (
    "north", "south", "east", "west", "open", "closed", "bright", "dim",
)
# States and markers together use at most 26 distinct symbols per problem.
MAX_STATE_SYMBOLS = 26
INVALID_OUTCOME = "The proposed inference is invalid and no fact is added ."


def render_fact(fact: Fact) -> str:
    subject, _, obj, _ = fact
    return f"{subject} is {obj}."


@dataclass(frozen=True)
class ProofRule:
    rule_id: str
    text: str
    antecedents: tuple[Fact, ...]
    conclusion: Fact


@dataclass(frozen=True)
class RuleApplication:
    rule: ProofRule
    premises: tuple[Fact, ...]
    conclusion: Fact


@dataclass(frozen=True)
class FsaProblem:
    problem_id: str
    depth: int
    branching_factor: int
    initial: frozenset[Fact]
    rules: tuple[ProofRule, ...]
    target: Fact
    answer: str
    path_states: tuple[str, ...]
    path_markers: tuple[str, ...]

    @property
    def constants(self) -> tuple[str, ...]:
        return tuple(f"c{index}" for index in range(self.depth + 1))


def _atom(constant: str, word: str) -> Fact:
    return (constant, "is", word, "+")


def _rule_text(antecedents: tuple[Fact, ...], conclusion: Fact) -> str:
    clauses = " and ".join(
        f"{fact[0]} is {fact[2]}" for fact in antecedents
    )
    return f"If {clauses}, then {conclusion[0]} is {conclusion[2]}."


def problem_rng(seed: int, index: int) -> random.Random:
    """Deterministic random stream of problem ``index`` under ``seed``."""
    digest = hashlib.sha256(f"{seed}|{index}".encode()).hexdigest()
    return random.Random(int(digest[:16], 16))


def sample_fsa_problem(
    seed: int,
    index: int,
    depth: int,
    branching_factor: int = 4,
    side_facts_per_step: int = 0,
) -> FsaProblem:
    """Sample one problem whose proof passes through ``depth`` layers.

    ``branching_factor`` is the number of parallel transitions per layer and
    ``side_facts_per_step`` the number of applicable rules per layer that do
    not lie on the proof.  With zero side facts exactly one rule is applicable
    at every point of the proof.
    """
    if depth < 1:
        raise ValueError("depth must be >= 1")
    if branching_factor < 2:
        raise ValueError("branching_factor must be >= 2")
    rng = problem_rng(seed, index)
    constants = [f"c{i}" for i in range(depth + 1)]
    max_state_symbols = min(
        len(STATE_WORDS), MAX_STATE_SYMBOLS - branching_factor
    )
    if branching_factor + 1 > max_state_symbols:
        raise ValueError("branching_factor exceeds the available state words")
    num_state_symbols = min(
        max(depth + 1, branching_factor + 1), max_state_symbols
    )
    states = rng.sample(STATE_WORDS, num_state_symbols)
    markers = list(MARKER_WORDS[:branching_factor])

    initial_state = rng.choice(states)
    non_initial = [state for state in states if state != initial_state]
    rng.shuffle(non_initial)
    if len(non_initial) < branching_factor:
        raise ValueError("not enough non-initial states for branch uniqueness")
    initial_markers = markers.copy()
    rng.shuffle(initial_markers)

    for _attempt in range(200):
        branch_states = [[initial_state] for _ in range(branching_factor)]
        branch_markers = [[initial_markers[i]] for i in range(branching_factor)]
        used: set[tuple[str, str]] = set()
        ok = True
        for layer in range(depth):
            destination = constants[layer + 1]
            candidates = [
                state for state in non_initial
                if (state, destination) not in used
            ]
            rng.shuffle(candidates)
            if len(candidates) < branching_factor:
                ok = False
                break
            layer_states = candidates[:branching_factor]
            layer_markers = rng.sample(markers, branching_factor)
            pairs = list(zip(layer_states, layer_markers, strict=True))
            rng.shuffle(pairs)
            for branch, (state, marker) in enumerate(pairs):
                branch_states[branch].append(state)
                branch_markers[branch].append(marker)
                used.add((state, destination))
        if ok:
            break
    else:
        raise RuntimeError("failed to build collision-free FSA trajectories")

    initial = frozenset({
        _atom(constants[0], initial_state),
        _atom(constants[0], branch_markers[0][0]),
    })
    rules: list[ProofRule] = []

    def add_rule(antecedents: tuple[Fact, ...], conclusion: Fact) -> None:
        rules.append(ProofRule(
            rule_id=f"r{len(rules) + 1}",
            text=_rule_text(antecedents, conclusion),
            antecedents=antecedents,
            conclusion=conclusion,
        ))

    side_words = [
        word for word in STATE_WORDS if word not in states
    ] or list(STATE_WORDS)
    for step in range(depth):
        source, destination = constants[step], constants[step + 1]
        order = list(range(branching_factor))
        rng.shuffle(order)
        for branch in order:
            antecedents = (
                _atom(source, branch_markers[branch][step]),
                _atom(source, branch_states[branch][step]),
            )
            add_rule(antecedents, _atom(destination, branch_states[branch][step + 1]))
            add_rule(
                (_atom(destination, branch_states[branch][step + 1]),),
                _atom(destination, branch_markers[branch][step + 1]),
            )
        for extra in range(side_facts_per_step):
            word = f"{side_words[(step + extra) % len(side_words)]}-side"
            add_rule(
                (_atom(source, branch_states[0][step]),),
                _atom(source, word),
            )

    target = _atom(constants[depth], branch_states[0][depth])
    return FsaProblem(
        problem_id=f"s{seed}-d{depth}-k{branching_factor}-i{index}",
        depth=depth,
        branching_factor=branching_factor,
        initial=initial,
        rules=tuple(rules),
        target=target,
        answer=branch_states[0][depth],
        path_states=tuple(branch_states[0]),
        path_markers=tuple(branch_markers[0]),
    )


def canonical_identity(problem: FsaProblem) -> str:
    """Content identity of a problem, independent of its sampling index."""
    payload = "\n".join(
        [f"depth={problem.depth}", f"k={problem.branching_factor}"]
        + sorted(render_fact(fact) for fact in problem.initial)
        + sorted(rule.text for rule in problem.rules)
        + [render_fact(problem.target)]
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _ground_application(rule: ProofRule) -> RuleApplication:
    return RuleApplication(rule, rule.antecedents, rule.conclusion)


def ground_applications(
    state: frozenset[Fact], rules: tuple[ProofRule, ...],
) -> tuple[RuleApplication, ...]:
    """Rules whose premises are known and whose conclusion is not."""
    return tuple(
        _ground_application(rule) for rule in rules
        if rule.conclusion not in state
        and all(fact in state for fact in rule.antecedents)
    )


def _layer_index(fact: Fact) -> int:
    return int(fact[0][1:])


def expert_derivation(problem: FsaProblem) -> tuple[RuleApplication, ...]:
    """Forward-chain to the target; the FSA theory forces a unique chain."""
    state = problem.initial
    derivation: list[RuleApplication] = []
    for _ in range(4 * problem.depth + 4):
        if problem.target in state:
            return tuple(derivation)
        available = ground_applications(state, problem.rules)
        if not available:
            break
        chosen = None
        for application in available:
            if _layer_index(application.conclusion) >= max(
                (_layer_index(fact) for fact in state), default=0
            ):
                chosen = application
                break
        chosen = chosen or available[0]
        derivation.append(chosen)
        state = state | {chosen.conclusion}
    raise RuntimeError(f"FSA problem {problem.problem_id} did not reach its target")
