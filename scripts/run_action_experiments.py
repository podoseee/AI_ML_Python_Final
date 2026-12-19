"""Reproduce the action-classification experiments and evaluate the held-out videos."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from p2_create_dataset import ROOT, SEED, SEQ_LENGTH, STRIDE, split_video_paths
from p3_train_mlp import train_mlp
from p4_predict import create_sequences, load_model, model_motion, predict_windows


@dataclass(frozen=True)
class Clip:
    path: Path
    label: str

    @property
    def name(self):
        return f"{self.label}/{self.path.name}"

    def windows(self, coordinates):
        return create_sequences(model_motion(self.path, coordinates))


def load_development_split(data_root):
    folders = sorted({path.parent for path in data_root.glob("*/*.npz")})
    if not folders:
        raise ValueError(f"No labeled NPZ files found in {data_root}.")
    rng = np.random.default_rng(SEED)
    train, validation = [], []
    for folder in folders:
        train_files, val_files = split_video_paths(sorted(folder.glob("*.npz")), rng)
        train.extend(Clip(path, folder.name) for path in train_files)
        validation.extend(Clip(path, folder.name) for path in val_files)
    return train, validation, {folder.name: i for i, folder in enumerate(folders)}


def window_arrays(clips, coordinates, labels):
    groups = [clip.windows(coordinates) for clip in clips]
    y = np.repeat([labels[clip.label] for clip in clips], [len(group) for group in groups])
    return np.concatenate(groups), y


def evaluate(model, clips, coordinates, labels):
    names = list(labels)
    confusion = np.zeros((len(names), len(names)), dtype=int)
    clip_results = []
    for clip in clips:
        probabilities = predict_windows(model, clip.windows(coordinates))
        actual = labels[clip.label]
        clip_probabilities = probabilities.mean(axis=0)
        predicted = int(clip_probabilities.argmax())
        confusion[actual, predicted] += 1
        wrong = []
        for i, guess in enumerate(probabilities.argmax(axis=1)):
            if guess != actual:
                wrong.append({
                    "start_frame": i * STRIDE,
                    "end_frame": i * STRIDE + SEQ_LENGTH - 1,
                    "predicted": names[guess],
                    "confidence": float(probabilities[i, guess]),
                })
        clip_results.append({
            "file": clip.name,
            "actual": clip.label,
            "predicted": names[predicted],
            "confidence": float(clip_probabilities[predicted]),
            "n_windows": len(probabilities),
            "correct_windows": len(probabilities) - len(wrong),
            "wrong_windows": wrong,
        })
    return {
        "video_correct": int(confusion.trace()),
        "videos": len(clips),
        "window_correct": sum(row["correct_windows"] for row in clip_results),
        "windows": sum(row["n_windows"] for row in clip_results),
        "confusion_matrix": confusion.tolist(),
        "clips": clip_results,
    }


def run_trial(name, coordinates, balanced, train, validation, labels, checkpoints, results):
    x_train, y_train = window_arrays(train, coordinates, labels)
    x_val, y_val = window_arrays(validation, coordinates, labels)
    counts = np.bincount(y_train, minlength=len(labels))
    weights = y_train.size / (len(labels) * counts) if balanced else None
    model_path = checkpoints / f"{name}.pth"
    print(f"\n--- {name} | train windows per class: {counts.tolist()} ---", flush=True)
    history = train_mlp(x_train, y_train, x_val, y_val, model_path, len(labels), weights)
    pd.DataFrame(history).to_csv(results / f"{name}_epochs.csv", index=False)
    model = load_model(model_path, len(labels), torch.device("cpu"))
    return {
        "name": name,
        "coordinates": coordinates,
        "class_weights": None if weights is None else dict(zip(labels, weights.tolist())),
        "best_epoch": max(history, key=lambda row: row["validation_accuracy"])["epoch"],
        "validation": evaluate(model, validation, coordinates, labels),
    }


def score(trial):
    validation = trial["validation"]
    return validation["video_correct"] / validation["videos"], validation["window_correct"] / validation["windows"]


def write_plots(results, experiments, test, labels):
    display = {"arms_up": "Arms up", "knee_lift": "Knee lift", "side_step": "Side step"}
    names = [display.get(name, name) for name in labels]
    matrix = np.asarray(test["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.5, 4.4), layout="constrained")
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, matrix.max()))
    for (i, j), count in np.ndenumerate(matrix):
        ax.text(j, i, str(count), ha="center", va="center",
                color="white" if count > matrix.max() / 2 else "#1b3951", fontsize=16)
    ax.set(xticks=range(len(names)), yticks=range(len(names)), xticklabels=names,
           yticklabels=names, xlabel="Predicted action", ylabel="True action",
           title=f'Held-out videos: {test["video_correct"]}/{test["videos"]} correct')
    fig.savefig(results / "confusion_matrix.png", dpi=170)
    plt.close(fig)

    labels_display = ["Raw baseline", "Ground correction", "Balanced loss"]
    scores = np.asarray([score(row) for row in experiments]) * 100
    fig, ax = plt.subplots(figsize=(7.4, 4), layout="constrained")
    x = np.arange(len(experiments))
    for offset, i, name, color in [(-.18, 0, "Per video", "#086eac"), (.18, 1, "Per window", "#39a798")]:
        bars = ax.bar(x + offset, scores[:, i], width=.34, label=name, color=color)
        ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set(ylim=(0, 117), xticks=x, xticklabels=labels_display,
           ylabel="Validation accuracy (%)", title="Same validation videos for every run")
    ax.legend(loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(results / "validation_comparison.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT, help="Output root for results, checkpoints and labels.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    results, checkpoints = args.output / "results", args.output / "checkpoints"
    results.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)

    train, validation, labels = load_development_split(ROOT / "data" / "raw_keypoints")
    _, y_train = window_arrays(train, "raw", labels)
    window_counts = dict(zip(labels, np.bincount(y_train, minlength=len(labels)).tolist()))

    raw = run_trial("baseline_raw", "raw", False, train, validation, labels, checkpoints, results)
    ground = run_trial("ground_correction", "ground", False, train, validation, labels, checkpoints, results)
    coordinate_choice = max((raw, ground), key=score)
    balanced = run_trial("balanced_loss", coordinate_choice["coordinates"], True,
                         train, validation, labels, checkpoints, results)
    experiments = [raw, ground, balanced]
    selected = max(experiments, key=score)
    model_path = checkpoints / "final_mlp.pth"
    shutil.copyfile(checkpoints / f'{selected["name"]}.pth', model_path)
    model_info = {"selected": selected["name"], "coordinates": selected["coordinates"]}
    model_path.with_suffix(".json").write_text(json.dumps(model_info, indent=2) + "\n", encoding="utf-8")
    dataset = args.output / "data" / "dataset"
    dataset.mkdir(parents=True, exist_ok=True)
    (dataset / "labels.json").write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")

    # Test labels and inputs are read only after the validation-based choice.
    test = [Clip(path, path.parent.name) for path in sorted((ROOT / "data" / "test_keypoints").glob("*/*.npz"))]
    if {clip.label for clip in test} != set(labels):
        raise ValueError("The held-out set must contain each development class.")
    if {clip.name for clip in train + validation} & {clip.name for clip in test}:
        raise ValueError("A file name is shared by the development and test sets.")
    model = load_model(model_path, len(labels), torch.device("cpu"))
    test_results = evaluate(model, test, selected["coordinates"], labels)
    report = {
        "labels": labels,
        "split": {name: [clip.name for clip in clips] for name, clips in
                  (("train", train), ("validation", validation), ("test", test))},
        "training_windows": window_counts,
        "experiments": experiments,
        "final_model": model_info,
        "test": test_results,
    }
    (results / "experiment_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary = [{"experiment": row["name"], "coordinates": row["coordinates"],
                "class_weights": row["class_weights"] is not None, "best_epoch": row["best_epoch"],
                "validation_videos_correct": row["validation"]["video_correct"],
                "validation_videos": row["validation"]["videos"],
                "validation_windows_correct": row["validation"]["window_correct"],
                "validation_windows": row["validation"]["windows"]} for row in experiments]
    pd.DataFrame(summary).to_csv(results / "validation_summary.csv", index=False)
    write_plots(results, experiments, test_results, labels)
    print(f'\nSelected on validation: {selected["name"]}')
    print(f'Held-out videos: {test_results["video_correct"]}/{test_results["videos"]} correct')
    print(f"Report: {results / 'experiment_results.json'}")


if __name__ == "__main__":
    main()
