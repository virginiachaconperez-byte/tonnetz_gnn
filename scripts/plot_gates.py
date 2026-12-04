"""Draw the learned gate of every semitone step, per corpus and task, as TikZ.

One panel per task; rows are corpora in historical order, columns the steps
1-11 semitones up. Each cell is the mean gate over folds (seed means first),
shaded on one blue ramp from the validated reference palette, light for a
closed gate and dark for an open one.
"""

import argparse
import json
from pathlib import Path

from tonnetz_gnn.artifacts import save_text
from tonnetz_gnn.cli import error_message

CORPORA = {"bach": "Bach", "mozart": "Mozart", "beethoven": "Beethoven",
           "chopin": "Chopin", "liszt": "Liszt", "grieg": "Grieg"}
TASKS = {"recognition": "Reconocimiento de acordes", "next-chord": "Siguiente acorde"}
INTERVALS = ["2m", "2M", "3m", "3M", "4J", "4A", "5J", "6m", "6M", "7m", "7M"]
# Sequential blue ramp, steps 100 to 700 of references/palette.md in the dataviz skill.
RAMP = ["CCE3FD", "B6D5F8", "9DC8F7", "84B9F3", "6AABF1", "519CED", "338CED",
        "257DE0", "2370CD", "1B64BE", "1757AC", "0F4A96", "0E3D7E"]
CELL = 0.42
GAP = 0.03  # surface gap between neighbouring cells
PANEL_GAP = 1.2


def _ramp_index(gate: float) -> int:
    return round(min(max(gate, 0.0), 1.0) * (len(RAMP) - 1))


def _label(x: float, y: float, text: str, style: str) -> str:
    return f"\\node[{style}] at ({x:.3f},{y:.3f}) {{{text}}};"


def _panel(profiles: dict, penalty: str, left: float, title: str) -> list[str]:
    rows = len(CORPORA)
    middle = left + len(INTERVALS) * CELL / 2
    lines = [_label(middle, rows * CELL + 0.1, title, "font=\\small, anchor=south")]
    for row, corpus in enumerate(CORPORA):
        y = (rows - 1 - row) * CELL
        if left == 0:
            lines.append(_label(-0.05, y + CELL / 2, CORPORA[corpus], "font=\\scriptsize, anchor=east"))
        gates = profiles[corpus][penalty]["gates"]
        for column in range(len(INTERVALS)):
            x = left + column * CELL
            color = f"gate{_ramp_index(gates[str(column + 1)]['mean'])}"
            lines.append(
                f"\\fill[{color}, rounded corners=0.5pt] ({x + GAP:.3f},{y + GAP:.3f}) "
                f"rectangle ({x + CELL - GAP:.3f},{y + CELL - GAP:.3f});"
            )
    for column, name in enumerate(INTERVALS):
        x = left + (column + 0.5) * CELL
        lines.append(_label(x, -0.02, column + 1, "font=\\tiny, anchor=north"))
        lines.append(_label(x, -0.25, name, "font=\\tiny, anchor=north, text=black!60"))
    return lines


def _legend(left: float) -> list[str]:
    height = len(CORPORA) * CELL
    step = height / len(RAMP)
    lines = [_label(left, height + 0.1, "Puerta", "font=\\scriptsize, anchor=south west")]
    for index in range(len(RAMP)):
        corner = f"({left:.3f},{index * step:.3f}) rectangle ({left + 0.2:.3f},{(index + 1) * step:.3f})"
        lines.append(f"\\fill[gate{index}] {corner};")
    for value in (0, 0.5, 1):
        decimal_comma = f"{value:g}".replace(".", "{,}")
        middle = (_ramp_index(value) + 0.5) * step  # centre of the cell that shows this gate
        lines.append(_label(left + 0.22, middle, decimal_comma, "font=\\tiny, anchor=west"))
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True, help="learned_graph.py summary.json")
    parser.add_argument("--penalty", default="0.01")
    parser.add_argument("--output", type=Path, required=True, help="New .tex file.")
    args = parser.parse_args()
    try:
        profiles = json.loads(args.summary.read_text())["profiles"]
        width = len(INTERVALS) * CELL
        lines = [f"\\definecolor{{gate{index}}}{{HTML}}{{{value}}}" for index, value in enumerate(RAMP)]
        lines.append("\\begin{tikzpicture}")
        for number, (task, title) in enumerate(TASKS.items()):
            lines += _panel(profiles[task], args.penalty, number * (width + PANEL_GAP), title)
        lines += _legend(len(TASKS) * width + (len(TASKS) - 1) * PANEL_GAP + 0.3)
        axis = "Semitonos hacia arriba e intervalo"
        lines.append(_label(width + PANEL_GAP / 2, -0.55, axis, "font=\\scriptsize, anchor=north"))
        lines.append("\\end{tikzpicture}")
        save_text("\n".join(lines) + "\n", args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.error(error_message(error))
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
