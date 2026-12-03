"""Build the predictor selected by an experiment configuration."""

from tonnetz_gnn.config import BaselineConfig
from tonnetz_gnn.models.equivariant import EquivariantChordPredictor
from tonnetz_gnn.models.gru import ChordPredictor, GRUChordPredictor
from tonnetz_gnn.models.tonnetz import TonnetzChordPredictor


def build_model(
    config: BaselineConfig, num_classes: int, input_features: int,
) -> ChordPredictor:
    if config.architecture == "gru":
        return GRUChordPredictor(config.hidden_size, num_classes, input_features)
    if config.architecture == "equivariant":
        return EquivariantChordPredictor(
            config.hidden_size, len(config.chord_types), config.node_hidden_size,
            config.graph_intervals,
        )
    return TonnetzChordPredictor(
        config.hidden_size, num_classes, len(config.chord_types),
        config.node_hidden_size, message_passing=config.architecture == "tonnetz_gru",
    )
