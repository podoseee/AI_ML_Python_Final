from pathlib import Path
import argparse
import json
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from p1_2_post_processing import create_height_corrected_target, export_unity_csv
from p2_create_dataset import create_sequences as build_sequences, load_raw_keypoints
from p3_train_mlp import ActionMLP

MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
INPUT_PATH = ROOT / "data" / "test_keypoints" / "forehand" / "Fonseca_side_view_practice_session.npz"


def create_sequences(motion):
    """Convert (T, 33, 3) to (N, 30, 99)."""
    sequences = build_sequences(motion)
    if not sequences:
        raise ValueError("Video is shorter than 30 detected frames.")
    return np.asarray(sequences, dtype=np.float32)


def model_motion(keypoint_path, coordinates):
    motion = load_raw_keypoints(keypoint_path)
    if coordinates == "ground":
        motion = create_height_corrected_target(motion)
    return motion


def load_model(model_path, num_classes, device):
    model = ActionMLP(num_classes=num_classes).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    return model


def predict_windows(model, sequences):
    device = next(model.parameters()).device
    with torch.inference_mode():
        x = torch.as_tensor(sequences, dtype=torch.float32, device=device)
        return torch.softmax(model(x), dim=1).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description="Classify one motion keypoint file.")
    parser.add_argument("input", type=Path, nargs="?", default=INPUT_PATH)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--labels", type=Path, default=LABEL_PATH)
    parser.add_argument("--no-view", action="store_true", help="Print and export the prediction without Viser.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    id_to_label = {value: label for label, value in labels.items()}
    model = load_model(args.model, len(labels), device)

    coordinates = "raw"
    model_info = args.model.with_suffix(".json")
    if model_info.is_file():
        coordinates = json.loads(model_info.read_text(encoding="utf-8"))["coordinates"]

    motion = model_motion(args.input, coordinates)
    sequences = create_sequences(motion)
    probabilities = predict_windows(model, sequences).mean(axis=0)
    predicted_id = int(probabilities.argmax())
    predicted_label = id_to_label[predicted_id]

    print(f"\nInput: {args.input.name}")
    print(f"Frames: {len(motion)}")
    print(f"Sequences: {len(sequences)}")
    print("\nPrediction probabilities:")
    for i, probability in enumerate(probabilities):
        print(f"  {id_to_label[i]}: {probability:.4f}")
    print(f"\nPredicted action: {predicted_label}")

    output_path = ROOT / "data" / "output" / f"{args.input.stem}_{predicted_label}.csv"
    export_unity_csv(motion, output_path)

    if args.no_view:
        return

    from utils.viser_test import PoseViser

    vis = PoseViser(fps=30)
    vis.server.gui.add_text("Predicted Action", initial_value=predicted_label, disabled=True)
    vis.server.gui.add_number("Confidence", initial_value=float(probabilities[predicted_id]), disabled=True)
    vis.play_sequence(motion)


if __name__ == "__main__":
    main()
