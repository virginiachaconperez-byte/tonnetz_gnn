"""Learn which semitone steps a transposition-equivariant model needs.

Fixed before the first real run (only a one-epoch smoke test came before).
Models (src/tonnetz_gnn/models/gated.py): every pitch class reads the pitch
classes 1-11 semitones up through its own weights, each direction scaled by a
gate in [0, 1] shared by all layers; the loss is the batch-mean cross-entropy
plus PENALTY times the sum of the gates. Gates start at 0.5 and are clipped to
[0, 1] after every update. Self and step weight matrices have a fixed norm so
the weights cannot grow to let the gates shrink.
Tasks: chord recognition from the notes sounding during each chord (the data
of scripts/recognition.py; two graph layers, 16 units) and next-chord
prediction from up to eight earlier chord labels (configs/equivariant.toml
sizes). Corpora and their whole-work folds: Mozart (configs/folds-all-
movements.toml) and, from the Distant Listening Corpus, J. S. Bach (English
and French suites, solo works), Beethoven sonatas, Chopin mazurkas, Liszt
Pelerinage and Grieg Lyric Pieces (configs/folds-<name>.toml). Each fold is
held out once; seeds 1-5; Adam, learning rate 0.001, batches of 32; the epoch
with the lowest validation log loss is kept. Mozart trains 60 epochs; the
other corpora train round(60 * Mozart training size / their training size)
epochs, so every run makes about the same number of updates. The main
penalty is 0.01 (a gate must lower the log loss by 0.01 nats per example to
stay open); 0.001 and 0.1 are the sensitivity check. A gate of at least 0.1
counts as kept. Directions: steps 5 and 7 are the fifths (a fifth down and
up), 3, 4, 8 and 9 the thirds, 2 and 10 the major second and minor seventh.
Gate means average seeds within each fold, then folds. "The largest gates are
S" means the smallest mean gate in S is strictly above every other mean gate,
so ties count against the hypothesis.
Hypotheses, main penalty:
  H1a in Mozart next-chord prediction the two largest mean gates are 5 and 7;
  H1b in Mozart chord recognition the six largest mean gates are 2, 3, 4, 8,
      9 and 10 (the other corpora are reported, not tested);
  H1c in each task separately, Liszt and Grieg both keep more third gates per
      run on average than Mozart and Bach.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import math
from pathlib import Path
import statistics

import torch
from torch.nn import functional

# shortcut: private helper of scripts/recognition.py (needs scripts/ on the path);
# move it to tonnetz_gnn.data.recognition once the parallel branches are merged.
from recognition import _examples as recognition_examples
from tonnetz_gnn.artifacts import save_json
from tonnetz_gnn.cli import error_message
from tonnetz_gnn.config import BaselineConfig, load_baseline_config, load_fold_plan
from tonnetz_gnn.data.preparation import prepare_piece
from tonnetz_gnn.evaluation.metrics import prediction_metrics
from tonnetz_gnn.evaluation.summary import per_fold
from tonnetz_gnn.models.gated import STEPS, GatedChordPredictor, GatedGraphRecognizer
from tonnetz_gnn.training.data import encode_split

SEEDS = (1, 2, 3, 4, 5)
PENALTIES = (0.01, 0.001, 0.1)  # the first is the main one
MOZART_EPOCHS = 60
# Mean training examples per Mozart fold, counted before any run.
MOZART_TRAIN = {"recognition": 10967, "next-chord": 10336}
BATCH = 32
LEARNING_RATE = 0.001
RECOGNITION_HIDDEN = 16
KEPT = 0.1
FIFTHS, THIRDS, SECONDS = (5, 7), (3, 4, 8, 9), (2, 10)
CORPORA = {
    "mozart": "folds-all-movements",
    "bach": "folds-bach",
    "beethoven": "folds-beethoven",
    "chopin": "folds-chopin",
    "liszt": "folds-liszt",
    "grieg": "folds-grieg",
}
TASKS = ("recognition", "next-chord")


def _recognition_folds(plan, base: BaselineConfig) -> list[tuple]:
    corpus = Path(plan.dataset_path or base.dataset_path)
    folds = [recognition_examples(corpus, pieces, plan.chord_types) for pieces in plan.folds]
    return [((fold["nodes"],), fold["targets"]) for fold in folds]


def _next_chord_folds(plan, base: BaselineConfig) -> list[tuple]:
    base = {**base.model_dump(), "dataset_path": plan.dataset_path or base.dataset_path}
    prepared = {
        piece: prepare_piece(Path(base["dataset_path"]), piece, base["context_length"], "chords")
        for fold in plan.folds for piece in fold
    }
    folds = []
    for held_out in plan.folds:
        config = BaselineConfig.model_validate({
            **base,
            "train_pieces": [piece for fold in plan.folds if fold != held_out for piece in fold],
            "validation_pieces": held_out,
            "test_pieces": plan.test_pieces,
            "chord_types": plan.chord_types,
        })
        split = encode_split(
            {"splits": {"validation": [prepared[piece] for piece in held_out]}},
            "validation", config,
        )
        # Pad every fold to the full context so folds can be concatenated.
        missing = config.context_length - split.inputs.shape[1]
        inputs = functional.pad(split.inputs, (0, 0, 0, missing))
        folds.append(((inputs, split.lengths), split.targets))
    return folds


def _join(folds: list[tuple]) -> tuple:
    inputs = tuple(torch.cat(parts) for parts in zip(*(fold[0] for fold in folds), strict=True))
    return inputs, torch.cat([targets for _, targets in folds])


def _build(job: dict) -> torch.nn.Module:
    if job["task"] == "recognition":
        return GatedGraphRecognizer(job["type_count"], RECOGNITION_HIDDEN)
    return GatedChordPredictor(job["hidden"], job["type_count"], job["node_hidden"])


def _train_epoch(network, optimizer, train: tuple, penalty: float) -> None:
    inputs, targets = train
    network.train()
    for rows in torch.randperm(len(targets)).split(BATCH):
        optimizer.zero_grad()
        logits = network(*(part[rows] for part in inputs))
        loss = functional.cross_entropy(logits, targets[rows])
        (loss + penalty * network.gate_penalty()).backward()
        optimizer.step()
        network.clamp_gates()


@torch.no_grad()
def _validation_loss(network, validation: tuple) -> float:
    inputs, targets = validation
    network.eval()
    return functional.cross_entropy(network(*inputs), targets).item()


def _fit(job: dict, seed: int) -> dict:
    torch.manual_seed(seed)
    network = _build(job)
    optimizer = torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)
    best_loss, best, best_epoch = math.inf, None, 0

    for epoch in range(1, job["epochs"] + 1):
        _train_epoch(network, optimizer, job["train"], job["penalty"])
        loss = _validation_loss(network, job["validation"])
        if loss < best_loss:
            best_loss, best, best_epoch = loss, deepcopy(network.state_dict()), epoch

    if best is None:
        raise ValueError(f"No finite validation loss: {job['task']} {job['corpus']} seed {seed}")
    network.load_state_dict(best)
    network.eval()
    inputs, targets = job["validation"]
    with torch.no_grad():
        metrics = prediction_metrics(network(*inputs), targets)
    return {
        "gates": dict(zip(map(str, STEPS), network.gates.tolist(), strict=True)),
        "accuracy": metrics["accuracy"],
        "log_loss": metrics["log_loss"],
        "best_epoch": best_epoch,
    }


def _run_job(job: dict) -> dict:
    torch.set_num_threads(1)
    result = {str(seed): _fit(job, seed) for seed in SEEDS}
    record = {key: job[key] for key in ("task", "corpus", "fold", "penalty", "epochs")}
    save_json(record | {"seeds": result}, job["output"])
    return result


def _third_gates_kept(run: dict) -> int:
    return sum(run["gates"][str(step)] >= KEPT for step in THIRDS)


def _profile(folds: list[dict]) -> dict:
    """Seed means per fold, then across folds, for every gate and score."""
    def across(value) -> dict:
        return per_fold([statistics.mean(value(run) for run in fold.values()) for fold in folds])

    gates = {str(step): across(lambda run, step=step: run["gates"][str(step)]) for step in STEPS}
    ranked = sorted(STEPS, key=lambda step: -gates[str(step)]["mean"])
    return {
        "gates": gates,
        "ranked_steps": ranked,
        "third_gates_kept": across(_third_gates_kept),
        "gates_kept": across(lambda run: sum(gate >= KEPT for gate in run["gates"].values())),
        "accuracy": across(lambda run: run["accuracy"]),
        "log_loss": across(lambda run: run["log_loss"]),
    }


def _largest(profile: dict, steps: tuple) -> bool:
    means = {step: profile["gates"][str(step)]["mean"] for step in STEPS}
    return min(means[step] for step in steps) > max(
        mean for step, mean in means.items() if step not in steps
    )


def _hypotheses(profiles: dict) -> dict:
    """Test each hypothesis whose task and corpora were run."""
    penalty = str(PENALTIES[0])
    main = {
        (task, name): penalties[penalty]
        for task, corpora in profiles.items()
        for name, penalties in corpora.items()
        if penalty in penalties
    }
    checks = {}
    if ("next-chord", "mozart") in main:
        checks["H1a"] = _largest(main["next-chord", "mozart"], FIFTHS)
    if ("recognition", "mozart") in main:
        checks["H1b"] = _largest(main["recognition", "mozart"], THIRDS + SECONDS)
    for task in profiles:
        names = ("liszt", "grieg", "mozart", "bach")
        if all((task, name) in main for name in names):
            kept = [main[task, name]["third_gates_kept"]["mean"] for name in names]
            checks[f"H1c {task}"] = min(kept[:2]) > max(kept[2:])
    return checks


FOLD_LOADERS = {
    "recognition": _recognition_folds,
    "next-chord": _next_chord_folds,
}


def _corpus_jobs(task: str, name: str, args, base: BaselineConfig) -> list[dict]:
    """One job per penalty and held-out fold; each job trains every seed."""
    plan = load_fold_plan(args.configs / f"{CORPORA[name]}.toml")
    folds = FOLD_LOADERS[task](plan, base)
    splits = [
        (_join([fold for index, fold in enumerate(folds) if index != held]), folds[held])
        for held in range(len(folds))
    ]
    train_size = statistics.mean(len(train[1]) for train, _ in splits)
    epochs = args.epochs or round(MOZART_EPOCHS * MOZART_TRAIN[task] / train_size)
    print(f"{task} {name}: {epochs} epochs, {len(splits)} folds", flush=True)

    jobs = []
    for penalty in map(float, args.penalties.split(",")):
        for number, (train, validation) in enumerate(splits, start=1):
            output = args.output / task / name / f"penalty-{penalty}" / f"fold-{number}.json"
            jobs.append({
                "task": task, "corpus": name, "fold": number, "penalty": penalty,
                "epochs": epochs, "type_count": len(plan.chord_types),
                "hidden": base.hidden_size, "node_hidden": base.node_hidden_size,
                "train": train, "validation": validation, "output": output,
            })
    return jobs


def _profiles(jobs: list[dict], results: list[dict]) -> dict:
    """Profiles by task, corpus and penalty."""
    grouped: dict = {}
    for job, result in zip(jobs, results, strict=True):
        key = (job["task"], job["corpus"], str(job["penalty"]))
        grouped.setdefault(key, {"epochs": job["epochs"], "folds": []})["folds"].append(result)

    profiles = defaultdict(lambda: defaultdict(dict))
    for (task, name, penalty), group in grouped.items():
        profiles[task][name][penalty] = {"epochs": group["epochs"], **_profile(group["folds"])}
    return profiles


def _print_report(report: dict) -> None:
    for task, corpora in report["profiles"].items():
        for name, penalties in corpora.items():
            for penalty, profile in penalties.items():
                gates = " ".join(f"{profile['gates'][str(step)]['mean']:.2f}" for step in STEPS)
                accuracy = profile["accuracy"]["mean"]
                print(f"{task:11} {name:9} {penalty:6} acc {accuracy:.3f}  gates {gates}")
    print(report["checks"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New results directory.")
    parser.add_argument("--configs", type=Path, default=Path("configs"))
    parser.add_argument("--corpora", default=",".join(CORPORA), help="Comma-separated names.")
    parser.add_argument("--tasks", default=",".join(TASKS), help="Comma-separated tasks.")
    parser.add_argument("--penalties", default=",".join(map(str, PENALTIES)))
    parser.add_argument("--epochs", type=int, help="Override the epoch rule (smoke tests only).")
    parser.add_argument("--jobs", type=int, default=4, help="Parallel processes.")
    args = parser.parse_args()

    try:
        corpora, tasks = args.corpora.split(","), args.tasks.split(",")
        unknown = set(corpora) - set(CORPORA) | set(tasks) - set(TASKS)
        if unknown:
            raise ValueError(f"Unknown corpora or tasks: {', '.join(sorted(unknown))}")
        args.output.mkdir(parents=True, exist_ok=False)
        base = load_baseline_config(args.configs / "equivariant.toml")
        jobs = [
            job
            for task in tasks
            for name in corpora
            for job in _corpus_jobs(task, name, args, base)
        ]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(_run_job, jobs))
        profiles = _profiles(jobs, results)
        report = {
            "settings": __doc__.split("Hypotheses")[0].strip(),
            "hypotheses": __doc__.split("Hypotheses, main penalty:")[1].strip(),
            "seeds": list(SEEDS),
            "kept_threshold": KEPT,
            "profiles": profiles,
            "checks": _hypotheses(profiles),
        }
        save_json(report, args.output / "summary.json")
    except (OSError, ValueError, KeyError) as error:
        parser.error(error_message(error))

    _print_report(report)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
