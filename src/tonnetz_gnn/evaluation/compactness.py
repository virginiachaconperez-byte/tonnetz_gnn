"""How close together the most important pitch classes of an explanation lie on a graph.

For each example, the three sounding pitch classes with the highest scores
are compared with every other choice of three sounding pitch classes. The
mid-rank is the share of those choices that are strictly closer, plus half of
those at the same distance: 0.5 is what a random choice gives on average, and
lower means more compact. Averaging over every choice gives the exact value
of the random null, so no random draws are needed for it.
"""

from itertools import combinations

import torch

from tonnetz_gnn.data.tonnetz import PITCH_CLASSES, _moves_from

GRAPHS = {"tonnetz": (3, 4, 5), "fifths": (5,), "chromatic": (1,)}
TOP = 3
TRIPLES = torch.tensor(list(combinations(range(PITCH_CLASSES), TOP)))
PAIRS = list(combinations(range(TOP), 2))


def distance_matrix(steps: tuple[int, ...]) -> torch.Tensor:
    """Fewest steps between pitch classes on the graph joining them by the given intervals."""
    graph = {
        pitch: tuple((pitch + sign * step) % PITCH_CLASSES for step in steps for sign in (1, -1))
        for pitch in range(PITCH_CLASSES)
    }
    return torch.tensor(
        [[_moves_from(graph, start)[end] for end in range(PITCH_CLASSES)] for start in graph],
        dtype=torch.float,
    )


def _triad(triples: torch.Tensor) -> torch.Tensor:
    """Major or minor triads: the triangles of the Tonnetz."""
    profiles = torch.zeros(len(triples), PITCH_CLASSES, dtype=torch.bool)
    profiles.scatter_(1, triples, True)
    found = torch.zeros(len(triples), dtype=torch.bool)
    for third in (3, 4):
        template = torch.zeros(PITCH_CLASSES, dtype=torch.bool)
        template[[0, third, 7]] = True
        for root in range(PITCH_CLASSES):
            found |= (profiles == template.roll(root)).all(dim=1)
    return found


def _measures(triples: torch.Tensor, distances: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean pairwise distance, and whether the three pitch classes form a connected subgraph."""
    pairwise = torch.stack([distances[triples[:, a], triples[:, b]] for a, b in PAIRS], dim=1)
    # Three nodes are connected exactly when at least two of their three pairs are adjacent.
    return pairwise.mean(dim=1), (pairwise == 1).sum(dim=1) >= 2


def top_pitch_classes(scores: torch.Tensor, sounding: torch.Tensor) -> torch.Tensor:
    """Indices of the TOP highest-scoring sounding pitch classes, in ascending order."""
    return scores.masked_fill(~sounding, -torch.inf).topk(TOP, dim=1).indices.sort(dim=1).values


def compactness(selected: torch.Tensor, sounding: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-example measures of the selected triples and their exact random null.

    ``selected`` holds TOP pitch classes per example, ``sounding`` a (N, 12)
    mask with at least TOP + 1 pitch classes per example.
    """
    if (sounding.sum(dim=1) <= TOP).any():
        raise ValueError(f"Every example needs more than {TOP} sounding pitch classes")
    # (N, 220): which of all triples lie within the sounding pitch classes.
    allowed = sounding[:, TRIPLES].all(dim=2).float()
    choices = allowed.sum(dim=1)
    results = {}
    for name, steps in GRAPHS.items():
        distances = distance_matrix(steps)
        every_mean, every_connected = _measures(TRIPLES, distances)
        chosen_mean, chosen_connected = _measures(selected, distances)
        closer = (every_mean[None] < chosen_mean[:, None]).float()
        tied = (every_mean[None] == chosen_mean[:, None]).float()
        results[f"{name}_mid_rank"] = ((closer + tied / 2) * allowed).sum(dim=1) / choices

        results[f"{name}_distance"] = chosen_mean
        results[f"{name}_distance_null"] = allowed @ every_mean / choices
        results[f"{name}_connected"] = chosen_connected.float()
        results[f"{name}_connected_null"] = allowed @ every_connected.float() / choices
    results["triad"] = _triad(selected).float()
    results["triad_null"] = allowed @ _triad(TRIPLES).float() / choices
    return results
