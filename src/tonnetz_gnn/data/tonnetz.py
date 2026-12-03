"""Pitch-class graph of the classical Tonnetz.

Reference: Catanzaro (2011), Generalized Tonnetze, Introduction.
https://arxiv.org/abs/1612.03519
"""

from collections import deque
import math

PITCH_CLASSES = 12


def build_tonnetz() -> dict[int, tuple[int, ...]]:
    """Return an undirected Tonnetz as a dictionary of sorted neighbours.

    Nodes are the twelve chromatic pitch classes, from 0 (C) to 11 (B).
    Octaves and enharmonic spellings share nodes. Connections represent
    minor thirds, major thirds and perfect fifths in either direction.
    """
    intervals = (-7, -4, -3, 3, 4, 7)
    return {
        pitch_class: tuple(
            sorted((pitch_class + interval) % PITCH_CLASSES for interval in intervals)
        )
        for pitch_class in range(PITCH_CLASSES)
    }


# Minor-triad root minus major-triad root for the parallel, relative and
# leading-tone exchange moves: C-c, C-a and C-e.
PLR_OFFSETS = {"P": 0, "R": 9, "L": 4}


def build_dual_tonnetz() -> dict[tuple[int, str], tuple[tuple[int, str], ...]]:
    """Return the 24 major and minor triads joined by P, R and L moves.

    Triads are (root, "M") or (root, "m"); each one has three neighbours, and
    the graph is the dual of the pitch-class Tonnetz.
    """
    neighbours = {(root, kind): [] for root in range(PITCH_CLASSES) for kind in ("M", "m")}
    for root in range(PITCH_CLASSES):
        for offset in PLR_OFFSETS.values():
            minor = ((root + offset) % PITCH_CLASSES, "m")
            neighbours[(root, "M")].append(minor)
            neighbours[minor].append((root, "M"))
    return {triad: tuple(sorted(found)) for triad, found in neighbours.items()}


def dual_distances() -> dict[tuple[int, str], dict[tuple[int, str], int]]:
    """Fewest P, R and L moves between every pair of triads."""
    graph = build_dual_tonnetz()
    return {start: _moves_from(graph, start) for start in graph}


def _moves_from(graph: dict, start: tuple[int, str]) -> dict[tuple[int, str], int]:
    """Breadth-first search: fewest moves from one triad to every other."""
    found = {start: 0}
    queue = deque([start])
    while queue:
        triad = queue.popleft()
        for neighbour in graph[triad]:
            if neighbour not in found:
                found[neighbour] = found[triad] + 1
                queue.append(neighbour)
    return found


# Harte, Sandler and Gasser (2006): each pitch class becomes a point on three
# circles, of fifths, minor thirds and major thirds, the last at half radius.
CENTROID_CIRCLES = ((7 / 6, 1.0), (3 / 2, 1.0), (2 / 3, 0.5))


def tonal_centroid(profile: list[float]) -> list[float]:
    """Six-dimensional tonal centroid of a twelve-value pitch-class profile."""
    total = sum(profile)
    if total == 0:
        return [0.0] * 6
    centroid = []
    for turns, radius in CENTROID_CIRCLES:
        for wave in (math.sin, math.cos):
            centroid.append(sum(
                radius * wave(pitch * turns * math.pi) * weight for pitch, weight in enumerate(profile)
            ) / total)
    return centroid
