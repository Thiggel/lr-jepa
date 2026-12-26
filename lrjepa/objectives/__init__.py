"""Training objectives."""

from lrjepa.objectives.base import (
    CompositeObjective,
    Objective,
    latent_distance,
    masked_mean,
)
from lrjepa.objectives.prediction import (
    CFRolloutDynamics,
    CounterfactualStatePrediction,
    LatentPrediction,
    LatentRolloutPrediction,
)
from lrjepa.objectives.ranking import (
    EnergyCFFeasibilityRank,
    GeoAdvantageRegression,
    GeoHorizonRank,
    HindsightLongHorizonRank,
    MismatchedGoalRank,
)
from lrjepa.objectives.regularizers import SIGReg, VICReg
from lrjepa.objectives.td import TDValueEnergy
from lrjepa.objectives.text import IntentPriorLM, ObservedActionLDAD

__all__ = [
    "CFRolloutDynamics",
    "CompositeObjective",
    "CounterfactualStatePrediction",
    "EnergyCFFeasibilityRank",
    "GeoAdvantageRegression",
    "GeoHorizonRank",
    "HindsightLongHorizonRank",
    "IntentPriorLM",
    "LatentPrediction",
    "LatentRolloutPrediction",
    "MismatchedGoalRank",
    "Objective",
    "ObservedActionLDAD",
    "SIGReg",
    "TDValueEnergy",
    "VICReg",
    "latent_distance",
    "masked_mean",
]
