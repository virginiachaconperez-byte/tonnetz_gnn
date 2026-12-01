"""Build the predictor selected by an experiment configuration."""

from tonnetz_gnn.config import BaselineConfig
from tonnetz_gnn.models.gru import GRUChordPredictor
from tonnetz_gnn.models.tonnetz import TonnetzChordPredictor


def build_model(
    config: BaselineConfig, num_classes: int, input_features: int,
) -> GRUChordPredictor:
    if config.architecture == "gru":
        return GRUChordPredictor(config.hidden_size, num_classes, input_features)
    return TonnetzChordPredictor(
        config.hidden_size, num_classes, len(config.chord_types),
        config.node_hidden_size, message_passing=config.architecture == "tonnetz_gru",
    )
