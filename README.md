# Tonnetz GNN

A project studying whether harmonic relationships represented by the Tonnetz
can improve next-chord prediction with graph neural networks. It also evaluates
explanations of the model's predictions.

The project is in early development. It can read score notes and prepare them
as timed signals on the Tonnetz, with tests. Chord-target alignment, prediction
models and explanation experiments are not implemented yet.

## Installation

Requires Git and Python 3.12.

Clone the repository:

```sh
git clone https://github.com/virginiachaconperez-byte/tonnetz_gnn.git TonnetzGNN
cd TonnetzGNN
```

On macOS or Linux:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -c "import tonnetz_gnn; print(tonnetz_gnn.__file__)"
```

On Windows, using PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -c "import tonnetz_gnn; print(tonnetz_gnn.__file__)"
```

The last command should print the path to `src/tonnetz_gnn/__init__.py`.

## Configuration

`configs/pilot.toml` records the dataset location, piece, seed and context length.
The example context length is provisional until prediction windows are defined.

From the project root, after installation, on macOS or Linux:

```sh
python scripts/validate_config.py --config configs/pilot.toml --output outputs/pilot/config.json
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/validate_config.py --config configs/pilot.toml --output outputs/pilot/config.json
```

This validates the settings and saves a JSON snapshot. Existing snapshots are
not overwritten; use a new output filename for another run.

## Note inspection

Download the pilot dataset using the [dataset instructions](data/README.md),
then read the first piece's notes and timing.

On macOS or Linux:

```sh
python scripts/inspect_notes.py --notes data/raw/dcml-mozart/notes/K279-1.notes.tsv
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/inspect_notes.py --notes data/raw/dcml-mozart/notes/K279-1.notes.tsv
```

The command reports note counts and score timing.

## Data preparation

After downloading the dataset, prepare the piece selected in `configs/pilot.toml`.

On macOS or Linux:

```sh
python scripts/prepare_data.py --config configs/pilot.toml --output data/processed/K279-1.json
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_data.py --config configs/pilot.toml --output data/processed/K279-1.json
```

The JSON contains the configuration, Tonnetz graph and timed node activity.
States follow note starts and ends. Grace notes are retained as snapshots with
duration 0. See [representation details](data/README.md) for the timing convention.
Source files are unchanged, and an existing output is not overwritten.

## Tests

From the project root, after installation, on macOS or Linux:

```sh
python -m unittest discover -s tests -v
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

GitHub Actions runs these tests on Windows with Python 3.12 after each push.
Results appear in the repository's **Actions** tab, where the workflow can
also be started manually.

## Repository structure

```text
TonnetzGNN/
├── README.md
├── .gitignore
├── .github/
│   └── workflows/
│       └── windows-tests.yml
├── .vscode/
│   └── settings.json
├── pyproject.toml
├── configs/
│   └── pilot.toml
├── scripts/
│   ├── inspect_notes.py
│   ├── prepare_data.py
│   └── validate_config.py
├── docs/
│   ├── proposal-en.md
│   └── proposal-es.md
├── src/
│   └── tonnetz_gnn/
│       ├── __init__.py
│       ├── config.py
│       └── data/
│           ├── __init__.py
│           ├── notes.py
│           ├── states.py
│           └── tonnetz.py
├── tests/
│   ├── test_config.py
│   ├── test_notes.py
│   ├── test_prepare_data.py
│   └── test_tonnetz.py
├── data/
│   └── README.md
├── outputs/
└── report/
    ├── README.md
    ├── main.tex
    ├── metadata.tex
    ├── references.bib
    ├── .latexmkrc
    ├── TeXiS/
    ├── frontmatter/
    ├── figures/
    └── sections/
```

## Data

The first pilot uses the DCML Annotated Mozart Sonatas corpus.
Dataset files are not included in this repository. See
[dataset instructions](data/README.md) for download steps, file locations,
and licensing information.

## Documentation

- [Project proposal in English](docs/proposal-en.md)
- [Project proposal in Spanish](docs/proposal-es.md)
- [Report sources and build instructions](report/README.md)

## License

A code license has not been selected. Dataset licensing is separate.
