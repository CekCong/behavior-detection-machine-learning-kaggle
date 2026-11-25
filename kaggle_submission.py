from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch


def competition_dir() -> Path:
    candidates = [
        Path("/kaggle/input/competitions/cmi-detect-behavior-with-sensor-data"),
        Path("/kaggle/input/cmi-detect-behavior-with-sensor-data"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Could not find the CMI competition input directory")


COMPETITION_DIR = competition_dir()
sys.path.insert(0, str(COMPETITION_DIR))

from phase_query_sensor_model import (
    BUNDLE_FORMAT_VERSION,
    CACHE_VERSION,
    CLASSES,
    FINE_CLASSES,
    MODEL_ARTIFACT_PREFIX,
    MODEL_FAMILY,
    NON_TARGET_OUTPUT,
    STATIC,
    THM,
    TOF,
    _process,
    build_model,
    components_to_gesture_probabilities,
    decode,
    fuse_joint_probabilities,
    predict_probabilities,
    probabilities_to_components,
    unique_assignment,
)
from kaggle_evaluation.cmi_inference_server import CMIInferenceServer


def find_bundle(sensor_mode: str) -> Path | None:
    variable = f"CMI_{sensor_mode.upper()}_MODEL_PATH"
    requested = os.environ.get(variable)
    if requested:
        path = Path(requested)
        if not path.is_file():
            raise FileNotFoundError(f"{variable} points to a missing model file: {path}")
        return path
    candidates = [
        Path(f"/kaggle/working/artifacts_phase_query/{MODEL_ARTIFACT_PREFIX}_{sensor_mode}_5fold.pt"),
        *sorted(Path("/kaggle/input").glob(f"**/{MODEL_ARTIFACT_PREFIX}_{sensor_mode}_5fold.pt")),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def inference_decoder(bundle: dict) -> tuple[dict, float]:
    """Use the decoder selected from out-of-fold predictions during training."""
    decoder = bundle.get("decoder")
    if not isinstance(decoder, dict) or "threshold" not in decoder:
        raise ValueError("Bundle is missing its OOF decoder threshold")
    return decoder, float(decoder["threshold"])


class BundleRunner:
    def __init__(self, path: Path, device: torch.device, expected_sensor_mode: str | None = None):
        self.path, self.device = path, device


        self.bundle = dict(torch.load(path, map_location="cpu", weights_only=False))
        if (
            self.bundle.get("format_version") != BUNDLE_FORMAT_VERSION
            or self.bundle.get("model_family") != MODEL_FAMILY
            or self.bundle.get("cache_version") != CACHE_VERSION
        ):
            raise ValueError(
                f"{path} is not a current hierarchical sensor bundle; "
                "retrain it with phase_query_sensor_model.py"
            )
        if expected_sensor_mode is not None and self.bundle.get("sensor_mode") != expected_sensor_mode:
            raise ValueError(f"Expected a {expected_sensor_mode} bundle at {path}")
        if not self.bundle.get("models"):
            raise ValueError(f"{path} contains no trained fold models")
        architecture = self.bundle.get("architecture", {})
        self.joint_combinations = tuple(
            tuple(str(value) for value in combination)
            for combination in self.bundle.get("joint_combinations", ())
        )
        self.joint_decoder = self.bundle.get("joint_decoder")
        joint_classes = int(architecture.get("joint_classes", 0))
        if joint_classes:
            if joint_classes != 102 or len(self.joint_combinations) != 102:
                raise ValueError(
                    f"{path} must contain the expected 102 joint classes and combinations"
                )
            if (
                len(set(self.joint_combinations)) != 102
                or any(len(combination) != 3 for combination in self.joint_combinations)
            ):
                raise ValueError(f"{path} contains invalid or duplicate joint combinations")
            if not isinstance(self.joint_decoder, dict):
                raise ValueError(f"{path} is missing its joint decoder configuration")
            joint_log_weight = float(self.joint_decoder.get("joint_log_weight", np.nan))
            if not np.isfinite(joint_log_weight) or not 0.0 <= joint_log_weight <= 1.0:
                raise ValueError(f"{path} contains an invalid joint_log_weight")
            online_unique_assignment = bool(
                self.joint_decoder.get("online_unique_assignment", False)
            )
        else:
            online_unique_assignment = False
        self.use_joint_assignment = bool(joint_classes and online_unique_assignment)
        self.models = []
        saved_models = self.bundle.pop("models")
        for saved in saved_models:
            model = build_model(self.bundle["feature_spec"], architecture)
            model.load_state_dict(saved["state"])
            model = model.to(device)
            model.eval()
            self.models.append((model, saved["scalers"]))
        del saved_models
        self.decoder, self.threshold = inference_decoder(self.bundle)
        print(
            f"Loaded {len(self.models)} {self.bundle['sensor_mode']} models from {path} "
            f"(OOF={self.bundle['score']['score']:.4f}, decoder=bundle, "
            f"threshold={self.threshold}, joint_constraint={self.use_joint_assignment})"
        )

    def predict_details(self, sequence, demographics) -> dict:
        """Return the ordinary prediction plus probabilities for joint assignment."""
        demos = demographics.to_pandas().set_index("subject")[STATIC]
        x, mask, static, subject, _sequence_id, _y, _fine_y, _orientation_y, _behavior_y = _process(
            sequence.to_pandas(), demos, int(self.bundle["max_len"]), False, self.bundle["sensor_mode"]
        )[0]
        total_main = np.zeros((1, len(CLASSES)), dtype="float32")
        total_fine = np.zeros((1, len(FINE_CLASSES)), dtype="float32")
        total_joint = (
            np.zeros((1, len(self.joint_combinations)), dtype="float32")
            if self.use_joint_assignment else None
        )
        for model, scaler in self.models:
            scaled_x = ((x[None] - scaler["mean"]) / scaler["std"]).astype("float32")
            scaled_x[:, ~mask] = 0.0
            scaled_static = ((static[None] - scaler["static_mean"]) / scaler["static_std"]).astype("float32")
            probabilities = predict_probabilities(
                model, scaled_x, mask[None], scaled_static, 1, self.device,
                include_joint=self.use_joint_assignment,
            )
            main, fine = probabilities[:2]
            total_main += main
            total_fine += fine
            if total_joint is not None:
                total_joint += probabilities[2]


        count = len(self.models)
        target, conditional = probabilities_to_components(
            total_main / count, total_fine / count, self.decoder,
        )
        gesture_probability = components_to_gesture_probabilities(target, conditional)
        fallback_prediction = int(decode(target, conditional, self.threshold)[0])
        joint_probability = None
        if total_joint is not None:
            averaged_joint = total_joint / count
            joint_probability = fuse_joint_probabilities(
                averaged_joint,
                gesture_probability,
                self.joint_combinations,
                float(self.joint_decoder["joint_log_weight"]),
            )[0]
        return {
            "subject": str(subject),
            "fallback_prediction": fallback_prediction,
            "joint_probability": joint_probability,
        }


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FULL_PATH = find_bundle("full")
if FULL_PATH is None:
    raise FileNotFoundError(f"Could not find {MODEL_ARTIFACT_PREFIX}_full_5fold.pt")
IMU_PATH = find_bundle("imu")
FULL_RUNNER = BundleRunner(FULL_PATH, DEVICE, "full")
if IMU_PATH is None:
    raise FileNotFoundError(f"Could not find {MODEL_ARTIFACT_PREFIX}_imu_5fold.pt; attach both model bundles")
IMU_RUNNER = BundleRunner(IMU_PATH, DEVICE, "imu")
if (
    FULL_RUNNER.use_joint_assignment and IMU_RUNNER.use_joint_assignment
    and FULL_RUNNER.joint_combinations != IMU_RUNNER.joint_combinations
):
    raise ValueError("Full and IMU bundles use different 102-class combination orders")
JOINT_COMBINATIONS = FULL_RUNNER.joint_combinations
USE_JOINT_ASSIGNMENT = (
    FULL_RUNNER.use_joint_assignment and IMU_RUNNER.use_joint_assignment
)
SUBJECT_JOINT_HISTORY: dict[str, list[np.ndarray]] = {}
ROUTED_IMU, ROUTED_FULL = 0, 0


def is_imu_only(sequence) -> bool:
    """True only when every thermal/ToF value is non-finite."""
    frame = sequence.to_pandas()
    auxiliary = frame[THM + TOF].to_numpy(dtype="float32", copy=False)
    return not np.isfinite(auxiliary).any()


def predict(test, demographics) -> str:
    global ROUTED_IMU, ROUTED_FULL
    if is_imu_only(test):
        ROUTED_IMU += 1
        details = IMU_RUNNER.predict_details(test, demographics)
    else:
        ROUTED_FULL += 1
        details = FULL_RUNNER.predict_details(test, demographics)
    prediction = int(details["fallback_prediction"])
    if USE_JOINT_ASSIGNMENT and details["joint_probability"] is not None:
        history = SUBJECT_JOINT_HISTORY.setdefault(details["subject"], [])
        history.append(details["joint_probability"])
        if len(history) <= len(JOINT_COMBINATIONS):
            joint_prediction = int(unique_assignment(np.stack(history, axis=0))[-1])


            return str(JOINT_COMBINATIONS[joint_prediction][0])
    label = CLASSES[prediction]
    return NON_TARGET_OUTPUT if label == "non_target" else label


inference_server = CMIInferenceServer(predict)
if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
    inference_server.serve()
else:
    inference_server.run_local_gateway((
        str(COMPETITION_DIR / "test.csv"),
        str(COMPETITION_DIR / "test_demographics.csv"),
    ))
    print(
        f"Local routing: {ROUTED_FULL} full, {ROUTED_IMU} IMU-only; "
        f"joint assignment: {USE_JOINT_ASSIGNMENT}; subjects: {len(SUBJECT_JOINT_HISTORY)}"
    )
