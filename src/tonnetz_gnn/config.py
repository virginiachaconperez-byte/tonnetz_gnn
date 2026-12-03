"""Load and record experiment settings."""

from pathlib import Path
import tomllib
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tonnetz_gnn.artifacts import save_json


class ExperimentConfig(BaseModel):
    """Required settings, with strict types and no unknown fields."""

    model_config = ConfigDict(extra="forbid", strict=True)

    dataset_path: str = Field(min_length=1, pattern=r"\S")
    piece: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_-]+$")
    seed: int = Field(ge=0)
    context_length: int = Field(gt=0)


# A score file name, optionally inside one subcorpus folder: K279-1 or
# chopin_mazurkas/BI16-1. Names cannot start with a dot, so ".." is refused.
Piece = Annotated[str, Field(pattern=r"^(?:[a-z0-9_]+/)?[A-Za-z0-9_][A-Za-z0-9_.()-]*$")]
ChordType = Annotated[str, Field(min_length=1, pattern=r"\S")]
GraphIntervals = list[Annotated[int, Field(ge=1, le=6)]]


def _sonata(piece: str) -> str:
    return piece.rsplit("-", 1)[0]


def _require_unique_types(chord_types: list[str]) -> None:
    if len(chord_types) != len(set(chord_types)):
        raise ValueError("Chord types must be unique")


class BaselineConfig(BaseModel):
    """Settings for one CPU GRU experiment, with whole-sonata splits."""

    model_config = ConfigDict(extra="forbid", strict=True)

    dataset_path: str = Field(min_length=1, pattern=r"\S")
    train_pieces: list[Piece] = Field(min_length=1)
    validation_pieces: list[Piece] = Field(min_length=1)
    test_pieces: list[Piece] = Field(min_length=1)
    chord_types: list[ChordType] = Field(min_length=1)
    input_representation: Literal["notes", "chords"] = "notes"
    transpose_training: bool = False
    architecture: Literal["gru", "tonnetz_gru", "node_gru", "equivariant"] = "gru"
    node_hidden_size: int = Field(default=4, gt=0)
    # Semitone steps joining pitch classes in the equivariant model's graph;
    # [3, 4, 5] is the Tonnetz (5 up is also 7 down, a fifth).
    graph_intervals: GraphIntervals = [3, 4, 5]
    seed: int = Field(ge=0)
    context_length: int = Field(gt=0)
    hidden_size: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    learning_rate: float = Field(gt=0, allow_inf_nan=False)
    epochs: int = Field(gt=0)

    @property
    def splits(self) -> dict[str, list[str]]:
        return {
            "train": self.train_pieces,
            "validation": self.validation_pieces,
            "test": self.test_pieces,
        }

    @model_validator(mode="after")
    def validate_splits(self) -> Self:
        pieces = [piece for split in self.splits.values() for piece in split]
        if len(pieces) != len(set(pieces)):
            raise ValueError("Each piece must appear exactly once")

        sonata_groups = [{_sonata(piece) for piece in split} for split in self.splits.values()]
        sonatas = [sonata for group in sonata_groups for sonata in group]
        if len(sonatas) != len(set(sonatas)):
            raise ValueError("Keep all movements of one sonata in the same split")

        _require_unique_types(self.chord_types)
        if len(self.graph_intervals) != len(set(self.graph_intervals)):
            raise ValueError("Graph intervals must be unique")

        if self.transpose_training and self.input_representation != "chords":
            raise ValueError("Training transposition requires chord inputs")
        if self.architecture != "gru" and self.input_representation != "chords":
            raise ValueError("Node encoders require chord inputs")
        return self


class FoldPlan(BaseModel):
    """Whole-sonata validation folds and the test pieces kept out of all of them."""

    model_config = ConfigDict(extra="forbid", strict=True)

    test_pieces: list[Piece] = Field(min_length=1)
    chord_types: list[ChordType] = Field(min_length=1)
    # Corpus folder for every fold; otherwise each model config's own.
    dataset_path: str | None = Field(default=None, min_length=1, pattern=r"\S")
    folds: list[Annotated[list[Piece], Field(min_length=1)]] = Field(min_length=2)

    @model_validator(mode="after")
    def validate_folds(self) -> Self:
        groups = [*self.folds, self.test_pieces]
        pieces = [piece for group in groups for piece in group]
        if len(pieces) != len(set(pieces)):
            raise ValueError("Each piece must appear exactly once")
        sonatas = [sonata for group in groups for sonata in {_sonata(piece) for piece in group}]
        if len(sonatas) != len(set(sonatas)):
            raise ValueError("Each sonata must appear in exactly one fold or the test pieces")
        _require_unique_types(self.chord_types)
        return self


class GraphPlan(BaseModel):
    """Equivariant-model variants that differ only in their pitch-class graph."""

    model_config = ConfigDict(extra="forbid", strict=True)

    base: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    paired: list[str] = Field(min_length=2, max_length=2)
    graphs: dict[str, GraphIntervals] = Field(min_length=2)

    @model_validator(mode="after")
    def validate_pair(self) -> Self:
        if self.paired[0] == self.paired[1] or not set(self.paired) <= set(self.graphs):
            raise ValueError("The paired comparison needs two different listed graphs")
        return self


def load_graph_plan(path: Path) -> GraphPlan:
    return _load_toml(path, GraphPlan)


def _load_toml[Settings: BaseModel](path: Path, model: type[Settings]) -> Settings:
    """Read a TOML file and validate its settings."""
    with path.open("rb") as source:
        return model.model_validate(tomllib.load(source))


def load_fold_plan(path: Path) -> FoldPlan:
    return _load_toml(path, FoldPlan)


def load_config(path: Path) -> ExperimentConfig:
    return _load_toml(path, ExperimentConfig)


def load_baseline_config(path: Path) -> BaselineConfig:
    return _load_toml(path, BaselineConfig)


def save_config(config: ExperimentConfig, path: Path) -> None:
    """Save a validated JSON snapshot without overwriting an existing file."""
    save_json(config.model_dump(mode="json"), path)
