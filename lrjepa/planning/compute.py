"""Counts of the network evaluations that a policy performs."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class ComputeCounter:
    """Passive accumulator shared by the planners and the language models.

    Attributes:
        backbone_forwards: sequences passed through a token transformer (the
            JEPA encoder or a language model).
        backbone_token_positions: tokens in these sequences, summed.
        generated_tokens: tokens produced by autoregressive decoding.
        latent_forwards: action sequences rolled out by the predictor.
        latent_slots: predicted latent steps, summed over these sequences.
        energy_forwards: evaluations of the energy head.
        episodes: number of episodes.
    """

    backbone_forwards: int = 0
    backbone_token_positions: int = 0
    generated_tokens: int = 0
    latent_forwards: int = 0
    latent_slots: int = 0
    energy_forwards: int = 0
    episodes: int = 0

    def backbone(self, batch: int, length: int, generated: int = 0) -> None:
        self.backbone_forwards += int(batch)
        self.backbone_token_positions += int(batch) * int(length)
        self.generated_tokens += int(generated)

    def latent(self, batch: int, steps: int = 1) -> None:
        self.latent_forwards += int(batch)
        self.latent_slots += int(batch) * int(steps)

    def report(self) -> dict:
        totals = asdict(self)
        n = max(self.episodes, 1)
        return {
            "totals": totals,
            "per_episode": {k: v / n for k, v in totals.items() if k != "episodes"},
        }
