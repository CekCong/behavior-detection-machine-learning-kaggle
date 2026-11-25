from __future__ import annotations

import argparse
import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


TARGET = [
    "Above ear - pull hair", "Cheek - pinch skin", "Eyebrow - pull hair",
    "Eyelash - pull hair", "Forehead - pull hairline", "Forehead - scratch",
    "Neck - pinch skin", "Neck - scratch",
]
NON_TARGET = [
    "Write name on leg", "Wave hello", "Glasses on/off", "Text on phone",
    "Write name in air", "Feel around in tray and pull out an object",
    "Scratch knee/leg skin", "Pull air toward your face", "Drink from bottle/cup",
    "Pinch knee/leg skin",
]
FINE_CLASSES = TARGET + NON_TARGET
CLASSES = TARGET + ["non_target"]
NON_TARGET_OUTPUT = "Text on phone"
ORIENTATIONS = [
    "Seated Straight", "Seated Lean Non Dom - FACE DOWN", "Lie on Back",
    "Lie on Side - Non Dominant",
]
BEHAVIORS = [
    "Hand at target location", "Moves hand to target location", "Performs gesture",
    "Relaxes and moves hand to target location",
]
PHASE_TO_INDEX = {phase: index for index, phase in enumerate(BEHAVIORS)}
PHASE_IGNORE_INDEX = -100

IMU = ["acc_x", "acc_y", "acc_z", "rot_w", "rot_x", "rot_y", "rot_z"]
THM = [f"thm_{i}" for i in range(1, 6)]
TOF = [f"tof_{sensor}_v{pixel}" for sensor in range(1, 6) for pixel in range(64)]
STATIC = [
    "adult_child", "age", "sex", "handedness", "height_cm",
    "shoulder_to_wrist_cm", "elbow_to_wrist_cm",
]
DEMOGRAPHIC_FEATURES = STATIC + [
    "arm_to_height", "forearm_to_arm",
]


CACHE_VERSION = "phase_query_canonical_motion_joint_v13"
MODEL_FAMILY = "hierarchical-phase-query-sensor-network-v13-simple"
BUNDLE_FORMAT_VERSION = 17
MODEL_ARTIFACT_PREFIX = "phase_query_sensor"
DEFAULT_DECODER = {"main_weight": 0.50}
JOINT_ORDER_SEEDS = (17, 29, 43, 71, 101, 137, 191, 251)


MOTION_FEATURES = 35
ROTATION_VALID_INDEX = 24
POSITION_FEATURE_INDEX = MOTION_FEATURES
LINEAR_BODY_SLICE = slice(25, 28)
SMOOTH_LINEAR_WORLD_SLICE = slice(28, 31)
VELOCITY_SLICE = slice(31, 34)
VELOCITY_MAGNITUDE_INDEX = 34
ROTATION_DERIVED_FEATURES = (
    tuple(range(3, 12)) + (13,) + tuple(range(20, MOTION_FEATURES))
)
CONTINUOUS_MOTION_FEATURES = tuple(
    index for index in range(MOTION_FEATURES) if index != ROTATION_VALID_INDEX
)
MOTION_DYNAMIC_FEATURES = (
    tuple(range(14, 24)) + tuple(range(VELOCITY_SLICE.start, VELOCITY_SLICE.stop))
)


TOF_NO_RETURN_VALUE = 255.0
THM_MIN_VALID_C = 20.0
MISWORN_SUBJECTS = frozenset({"SUBJ_019262", "SUBJ_045235"})
BAD_SEQUENCE_IDS = frozenset({"SEQ_011975"})


REGIONS = ["above_ear", "cheek", "eyebrow", "eyelash", "forehead", "neck"]
ACTIONS = ["pull", "pinch", "scratch"]
CLASS_TO_REGION = (0, 1, 2, 3, 4, 4, 5, 5)
CLASS_TO_ACTION = (0, 1, 0, 0, 0, 2, 1, 2)


def feature_spec(sensor_mode: str) -> dict[str, int]:

    if sensor_mode == "imu":
        return {
            "imu": MOTION_FEATURES + 1, "thm": 0, "tof_value": 0, "tof_no_return": 0,
            "tof_missing": 0, "tof_summary": 0,
        }
    if sensor_mode != "full":
        raise ValueError("sensor_mode must be 'full' or 'imu'")


    return {
        "imu": MOTION_FEATURES + 1, "thm": 10, "tof_value": 320, "tof_no_return": 320,
        "tof_missing": 320, "tof_summary": 35,
    }


def metric(y_true: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    binary = f1_score(y_true != 8, pred != 8, zero_division=0)
    macro = f1_score(y_true, pred, labels=np.arange(9), average="macro", zero_division=0)
    return {"binary_f1": float(binary), "macro_f1": float(macro), "score": float((binary + macro) / 2)}


def target_identity_macro(y_true: np.ndarray, conditional: np.ndarray) -> float:

    selected = np.asarray(y_true) < len(TARGET)
    if not selected.any():
        return 0.0
    prediction = np.asarray(conditional)[selected].argmax(axis=1)
    return float(f1_score(
        np.asarray(y_true)[selected], prediction, labels=np.arange(len(TARGET)),
        average="macro", zero_division=0,
    ))


def demographic_features(values: np.ndarray) -> np.ndarray:

    values = np.nan_to_num(
        np.asarray(values, dtype="float32"), nan=0.0, posinf=0.0, neginf=0.0,
    )
    height = max(float(values[STATIC.index("height_cm")]), 1.0)
    arm = max(float(values[STATIC.index("shoulder_to_wrist_cm")]), 1.0)
    forearm = max(float(values[STATIC.index("elbow_to_wrist_cm")]), 0.0)


    ratios = np.asarray([arm / height, forearm / arm], dtype="float32")
    return np.concatenate([values, ratios]).astype("float32")


@dataclass
class Data:
    x: np.ndarray
    mask: np.ndarray
    static: np.ndarray
    subjects: np.ndarray
    sequence_ids: np.ndarray
    y: np.ndarray | None
    fine_y: np.ndarray | None
    orientation_y: np.ndarray | None
    behavior_y: np.ndarray | None
    spec: dict[str, int]
    sensor_mode: str


    joint_y: np.ndarray | None = None
    joint_classes: int = 0
    joint_combinations: tuple[tuple[str, str, str], ...] | None = None


def _masked_three_frame_mean(values: np.ndarray, valid: np.ndarray) -> np.ndarray:

    result = np.zeros_like(values, dtype="float32")
    count = np.zeros((len(values), 1), dtype="float32")
    for offset in (-1, 0, 1):
        destination_start = max(0, -offset)
        destination_end = min(len(values), len(values) - offset)
        source_start = destination_start + offset
        source_end = destination_end + offset
        if destination_start >= destination_end:
            continue
        observed = valid[source_start:source_end, None].astype("float32")
        result[destination_start:destination_end] += values[source_start:source_end] * observed
        count[destination_start:destination_end] += observed
    result /= np.maximum(count, 1.0)
    result[~valid] = 0.0
    return result.astype("float32")


def _leaky_velocity_proxy(linear_acceleration: np.ndarray, valid: np.ndarray) -> np.ndarray:

    velocity = np.zeros_like(linear_acceleration, dtype="float32")
    for index in range(1, len(linear_acceleration)):
        if valid[index] and valid[index - 1]:
            velocity[index] = (
                0.92 * velocity[index - 1]
                + 0.05 * (linear_acceleration[index] + linear_acceleration[index - 1])
            )
    return velocity


def _canonical_imu(raw: np.ndarray, handedness: float, misworn: bool = False) -> np.ndarray:

    raw_rotation = raw[:, 3:7]


    rotation_norm = np.linalg.norm(
        np.nan_to_num(raw_rotation, nan=0.0, posinf=0.0, neginf=0.0), axis=1, keepdims=True,
    )
    rotation_valid = (
        np.isfinite(raw_rotation).all(axis=1, keepdims=True) & (rotation_norm > 1e-6)
    ).astype("float32")
    imu = np.nan_to_num(raw.astype("float32", copy=True), nan=0.0, posinf=0.0, neginf=0.0)
    if misworn:


        imu[:, :2] *= -1.0
        qw, qx, qy, qz = (imu[:, index].copy() for index in range(3, 7))
        imu[:, 3] = -qz
        imu[:, 4] = qy
        imu[:, 5] = -qx
        imu[:, 6] = qw
    if np.isfinite(handedness) and int(handedness) == 0:
        imu[:, 0] *= -1.0
        imu[:, 5] *= -1.0
        imu[:, 6] *= -1.0

    q = imu[:, 3:7]
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    q = q / np.maximum(norms, 1e-6)
    valid_rotation = rotation_valid[:, 0].astype(bool)
    q[~valid_rotation] = np.array([1, 0, 0, 0], dtype="float32")
    for i in range(len(q)):
        if not valid_rotation[i]:
            continue
        if i == 0 or not valid_rotation[i - 1]:


            if q[i, np.argmax(np.abs(q[i]))] < 0:
                q[i] *= -1.0
        elif np.dot(q[i - 1], q[i]) < 0:
            q[i] *= -1.0
    imu[:, 3:7] = q

    acc = imu[:, :3]
    previous_acc = np.concatenate([acc[:1], acc[:-1]], axis=0)
    previous_delta = np.concatenate([(acc[:1] - previous_acc[:1]), (acc - previous_acc)[:-1]], axis=0)
    previous_q = np.concatenate([q[:1], q[:-1]], axis=0)
    acc_delta = acc - previous_acc
    acc_jerk = acc_delta - previous_delta
    q_dot = np.abs((q * previous_q).sum(axis=1)).clip(0.0, 1.0)
    angular_step = (2.0 * np.arccos(q_dot))[:, None].astype("float32")
    acc_magnitude = np.linalg.norm(acc, axis=1, keepdims=True)


    w, x, y, z = (q[:, i] for i in range(4))
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r10 = 2.0 * (x * y + w * z)
    r20 = 2.0 * (x * z - w * y)
    r01 = 2.0 * (x * y - w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r21 = 2.0 * (y * z + w * x)
    rotation_6d = np.stack([r00, r10, r20, r01, r11, r21], axis=1).astype("float32")
    rotation = np.stack([
        np.stack([r00, r01, 2.0 * (x * z + w * y)], axis=1),
        np.stack([r10, r11, 2.0 * (y * z - w * x)], axis=1),
        np.stack([r20, r21, 1.0 - 2.0 * (x * x + y * y)], axis=1),
    ], axis=1)
    world_acc = np.einsum("nij,nj->ni", rotation, acc)


    gravity_world = np.array([0.0, 0.0, 9.80665], dtype="float32")
    linear_acc = world_acc - gravity_world
    gravity_body = np.einsum("nji,j->ni", rotation, gravity_world)
    linear_body = acc - gravity_body

    pw, px, py, pz = (previous_q[:, i] for i in range(4))
    relative_vector = np.stack([
        -w * px + x * pw - y * pz + z * py,
        -w * py + x * pz + y * pw - z * px,
        -w * pz - x * py + y * px + z * pw,
    ], axis=1).astype("float32")
    angular_velocity = 2.0 * relative_vector


    invalid_rotation = ~valid_rotation
    rotation_6d[invalid_rotation] = 0.0
    linear_acc[invalid_rotation] = 0.0
    linear_body[invalid_rotation] = 0.0


    previous_valid = np.concatenate([np.zeros(1, dtype=bool), valid_rotation[:-1]])
    invalid_pair = ~(valid_rotation & previous_valid)
    angular_velocity[invalid_pair] = 0.0
    angular_step[invalid_pair] = 0.0
    smoothed_linear_acc = _masked_three_frame_mean(linear_acc, valid_rotation)
    velocity = _leaky_velocity_proxy(smoothed_linear_acc, valid_rotation)


    return np.concatenate([
        acc, rotation_6d, linear_acc, acc_magnitude,
        np.linalg.norm(linear_acc, axis=1, keepdims=True), acc_delta,
        acc_jerk, angular_velocity, angular_step, rotation_valid,
        linear_body, smoothed_linear_acc, velocity,
        np.linalg.norm(velocity, axis=1, keepdims=True),
    ], axis=1).astype("float32")


def _canonical_auxiliary(
    thm_raw: np.ndarray, tof_raw: np.ndarray, handedness: float, misworn: bool,
) -> tuple[np.ndarray, np.ndarray]:

    thermal = np.asarray(thm_raw, dtype="float32").copy()
    tof = np.asarray(tof_raw, dtype="float32").reshape(len(tof_raw), 5, 8, 8).copy()
    if misworn:


        tof[:] = np.nan
    if np.isfinite(handedness) and int(handedness) == 0:
        left_hand_permutation = [0, 1, 4, 3, 2]
        thermal = thermal[:, left_hand_permutation]
        tof = tof[:, left_hand_permutation, ::-1, :]
    return thermal, tof.reshape(len(tof), 320)


def thermal_features(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:

    raw = np.asarray(raw, dtype="float32")
    present = np.isfinite(raw) & (raw >= THM_MIN_VALID_C)
    count = present.sum(axis=0, keepdims=True)
    mean = np.where(present, raw, 0.0).sum(axis=0, keepdims=True) / np.maximum(count, 1)
    filled = np.where(present, raw, mean)


    filled[:, count[0] == 0] = 0.0
    return filled.astype("float32"), present.astype("float32")


def tof_features(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

    raw = raw.reshape(len(raw), 5, 64)
    finite = np.isfinite(raw)
    valid = finite & (raw >= 0)
    no_return = finite & (raw == -1)
    unavailable = ~(valid | no_return)
    values = np.where(valid, raw, np.where(no_return, TOF_NO_RETURN_VALUE, 0.0))
    values = values.astype("float32") / TOF_NO_RETURN_VALUE

    count = valid.sum(axis=2).astype("float32")
    safe = np.where(valid, raw, 0.0)
    mean = safe.sum(axis=2) / np.maximum(count, 1.0)
    std = np.sqrt((np.where(valid, raw - mean[:, :, None], 0.0) ** 2).sum(axis=2) / np.maximum(count, 1.0))
    minimum = np.where(valid, raw, np.inf).min(axis=2)
    maximum = np.where(valid, raw, -np.inf).max(axis=2)
    minimum[~np.isfinite(minimum)] = 0.0
    maximum[~np.isfinite(maximum)] = 0.0
    summary = np.stack([
        mean / TOF_NO_RETURN_VALUE, std / TOF_NO_RETURN_VALUE,
        minimum / TOF_NO_RETURN_VALUE, maximum / TOF_NO_RETURN_VALUE,
        valid.mean(axis=2), no_return.mean(axis=2), unavailable.mean(axis=2),
    ], axis=2).reshape(len(raw), 35).astype("float32")
    return (
        values.reshape(len(raw), 320), no_return.reshape(len(raw), 320).astype("float32"),
        unavailable.reshape(len(raw), 320).astype("float32"), summary,
    )


def _labels(group: pd.DataFrame, training: bool) -> tuple[int | None, int | None, int | None]:
    if not training:
        return None, None, None
    gesture = str(group.gesture.iloc[0])
    y = TARGET.index(gesture) if gesture in TARGET else 8
    fine = FINE_CLASSES.index(gesture)
    orientation = ORIENTATIONS.index(str(group.orientation.iloc[0]))
    return y, fine, orientation


def _training_sequence_is_usable(sequence_id: str, group: pd.DataFrame) -> bool:

    if str(sequence_id) in BAD_SEQUENCE_IDS:
        return False
    raw_gesture = group.gesture.iloc[0]
    raw_orientation = group.orientation.iloc[0]
    if pd.isna(raw_gesture) or pd.isna(raw_orientation) or group["behavior"].isna().any():
        return False
    gesture = str(raw_gesture)
    orientation = str(raw_orientation)
    if gesture not in FINE_CLASSES:
        raise ValueError(f"Unknown or missing gesture label in {sequence_id}: {gesture!r}")
    if orientation not in ORIENTATIONS:
        raise ValueError(f"Unknown or missing orientation label in {sequence_id}: {orientation!r}")
    behaviors = group["behavior"].astype(str).to_numpy()
    unknown = sorted(set(behaviors) - set(PHASE_TO_INDEX))
    if unknown:
        raise ValueError(f"Unknown behavior labels in {sequence_id}: {unknown}")
    return True


def _phase_labels(group: pd.DataFrame, keep: np.ndarray, max_len: int, training: bool) -> np.ndarray:

    phase_y = np.full(max_len, PHASE_IGNORE_INDEX, dtype="int64")
    if not training:
        return phase_y
    names = group["behavior"].astype(str).to_numpy()
    unknown = sorted(set(names) - set(PHASE_TO_INDEX))
    if unknown:
        raise ValueError(f"Unknown behavior phase labels: {unknown}")
    phase_y[:len(keep)] = np.asarray([PHASE_TO_INDEX[name] for name in names[keep]], dtype="int64")
    return phase_y


def _joint_targets(
    csv_path: Path, sequence_ids: np.ndarray,
) -> tuple[np.ndarray, tuple[tuple[str, str, str], ...]]:

    metadata = pd.read_csv(
        csv_path,
        usecols=["sequence_id", "sequence_counter", "gesture", "orientation", "behavior"],
        dtype={"sequence_counter": "int32"},
    )
    metadata = metadata.sort_values(["sequence_id", "sequence_counter"], kind="stable")
    first = metadata.drop_duplicates("sequence_id", keep="first")
    triples = list(zip(
        first["gesture"].astype(str), first["orientation"].astype(str), first["behavior"].astype(str),
    ))
    combinations = tuple(sorted(set(triples)))
    if len(combinations) != 102:
        raise ValueError(
            f"Expected 102 (gesture, orientation, initial behavior) combinations, got {len(combinations)}"
        )
    lookup = {triple: index for index, triple in enumerate(combinations)}
    by_sequence = dict(zip(first["sequence_id"].astype(str), triples))
    try:
        labels = np.asarray([lookup[by_sequence[str(sequence_id)]] for sequence_id in sequence_ids], dtype="int64")
    except KeyError as error:
        raise ValueError(f"No joint metadata for sequence {error.args[0]}") from error
    return labels, combinations


def _process(frame: pd.DataFrame, demos: pd.DataFrame, max_len: int, training: bool, sensor_mode: str) -> list:
    spec = feature_spec(sensor_mode)
    output = []
    for sid, group in frame.groupby("sequence_id", sort=False):
        group = group.sort_values("sequence_counter", kind="stable")
        sid = str(sid)
        if training and not _training_sequence_is_usable(sid, group):
            continue
        subject = str(group.subject.iloc[0])
        if subject not in demos.index:
            raise ValueError(f"No demographic row for subject {subject}")
        raw_demographics = demos.loc[subject].to_numpy("float32")
        demographics = demographic_features(raw_demographics)
        handedness = raw_demographics[STATIC.index("handedness")]
        misworn = subject in MISWORN_SUBJECTS


        imu = _canonical_imu(
            group[IMU].to_numpy("float32"), handedness, misworn=misworn,
        )
        counters = group.sequence_counter.to_numpy("float32")
        span = max(float(counters[-1] - counters[0]), 1.0)
        position = ((counters - counters[0]) / span)[:, None].astype("float32")
        imu = np.concatenate([imu, position], axis=1)
        if imu.shape[1] != spec["imu"]:
            raise RuntimeError(f"Expected {spec['imu']} IMU features, got {imu.shape[1]}")
        pieces = [imu]
        if sensor_mode == "full":
            thm_raw = group[THM].to_numpy("float32")
            tof_raw = group[TOF].to_numpy("float32")
            thm_raw, tof_raw = _canonical_auxiliary(thm_raw, tof_raw, handedness, misworn)


            auxiliary_present = np.isfinite(thm_raw).any() or np.isfinite(tof_raw).any()
            if training and not auxiliary_present:
                continue
            thm_value, thm_present = thermal_features(thm_raw)
            pieces.extend([thm_value, thm_present])
            tof_value, tof_no_return, tof_missing, tof_summary = tof_features(tof_raw)
            pieces.extend([tof_value, tof_no_return, tof_missing, tof_summary])
        seq = np.concatenate(pieces, axis=1)
        if seq.shape[1] != sum(spec.values()):
            raise RuntimeError(f"Expected {sum(spec.values())} total features, got {seq.shape[1]}")
        keep = np.arange(len(seq), dtype="int64")
        if len(seq) > max_len:


            keep = np.linspace(0, len(seq) - 1, max_len).round().astype("int64")
            seq = seq[keep]
        x = np.zeros((max_len, sum(spec.values())), dtype="float32")
        mask = np.zeros(max_len, dtype=bool)


        x[:len(seq)], mask[:len(seq)] = seq, True
        y, fine_y, orientation_y = _labels(group, training)
        phase_y = _phase_labels(group, keep, max_len, training)
        output.append((x, mask, demographics, subject, sid, y, fine_y, orientation_y, phase_y))
    return output


def load_sequences(csv_path: Path, demo_path: Path, max_len: int, training: bool, sensor_mode: str) -> Data:
    spec = feature_spec(sensor_mode)
    demos = pd.read_csv(demo_path).set_index("subject")[STATIC]
    columns = ["sequence_id", "sequence_counter", "subject", *IMU]
    if sensor_mode == "full":
        columns.extend([*THM, *TOF])
    if training:
        columns.extend(["gesture", "orientation", "behavior"])
    header = pd.read_csv(csv_path, nrows=0).columns
    missing = set(columns) - set(header)
    if missing:
        raise ValueError(f"Missing columns in {csv_path.name}: {sorted(missing)}")
    dtypes = {c: "float32" for c in [*IMU, *THM, *TOF]}
    dtypes["sequence_counter"] = "int32"
    records, tail = [], None
    print(f"Building {sensor_mode} tensors from {csv_path.name} ...")
    for chunk in pd.read_csv(csv_path, usecols=columns, dtype=dtypes, chunksize=10_000):
        current = pd.concat([tail, chunk], ignore_index=True) if tail is not None else chunk
        final_id = current.sequence_id.iloc[-1]
        complete, tail = current[current.sequence_id != final_id], current[current.sequence_id == final_id].copy()
        if not complete.empty:
            records.extend(_process(complete, demos, max_len, training, sensor_mode))
    if tail is not None and not tail.empty:
        records.extend(_process(tail, demos, max_len, training, sensor_mode))
    if not records:
        raise ValueError(f"No usable sequences found in {csv_path}")
    x, mask, static, subjects, sequence_ids, y, fine_y, orientation_y, behavior_y = zip(*records)
    sequence_ids_array = np.asarray(sequence_ids)
    joint_y, joint_combinations = (None, None)
    if training:
        joint_y, joint_combinations = _joint_targets(csv_path, sequence_ids_array)
    joint_classes = len(joint_combinations) if joint_combinations is not None else 0
    return Data(
        np.stack(x), np.stack(mask), np.stack(static), np.asarray(subjects), sequence_ids_array,
        np.asarray(y, dtype="int64") if training else None,
        np.asarray(fine_y, dtype="int64") if training else None,
        np.asarray(orientation_y, dtype="int64") if training else None,
        np.asarray(behavior_y, dtype="int64") if training else None,
        spec, sensor_mode, joint_y, joint_classes, joint_combinations,
    )


def cache_train(data_dir: Path, output_dir: Path, max_len: int, rebuild: bool, sensor_mode: str) -> Data:
    path = output_dir / f"phase_query_cache_{CACHE_VERSION}_{sensor_mode}_{max_len}.npz"
    if path.exists() and not rebuild:
        print(f"Loading {path}")
        with np.load(path, allow_pickle=False) as z:
            if "joint_y" in z and "joint_classes" in z and "joint_combinations" in z:
                combinations = tuple(tuple(row) for row in z["joint_combinations"].astype(str).tolist())
                return Data(
                    z["x"], z["mask"], z["static"], z["subjects"].astype(str), z["sequence_ids"].astype(str),
                    z["y"], z["fine_y"], z["orientation_y"], z["behavior_y"],
                    feature_spec(sensor_mode), sensor_mode, z["joint_y"], int(z["joint_classes"]), combinations,
                )
            print("Cached tensors lack 102-class joint metadata; rebuilding once.")
    data = load_sequences(data_dir / "train.csv", data_dir / "train_demographics.csv", max_len, True, sensor_mode)
    output_dir.mkdir(parents=True, exist_ok=True)


    temporary_path = path.with_name(f"{path.stem}.partial.npz")
    np.savez_compressed(
        temporary_path, x=data.x, mask=data.mask, static=data.static, subjects=data.subjects.astype("U"),
        sequence_ids=data.sequence_ids.astype("U"), y=data.y, fine_y=data.fine_y,
        orientation_y=data.orientation_y, behavior_y=data.behavior_y,
        joint_y=data.joint_y, joint_classes=np.asarray(data.joint_classes, dtype="int64"),
        joint_combinations=np.asarray(data.joint_combinations, dtype="U"),
    )
    temporary_path.replace(path)
    return data


def scalers(data: Data, indices: np.ndarray) -> dict[str, np.ndarray]:


    total = np.zeros(data.x.shape[-1], dtype="float64")
    total_square = np.zeros(data.x.shape[-1], dtype="float64")
    count = 0
    for start in range(0, len(indices), 128):
        rows = indices[start:start + 128]
        values = data.x[rows][data.mask[rows]].astype("float64", copy=False)
        total += values.sum(axis=0)
        total_square += np.square(values).sum(axis=0)
        count += len(values)
    mean = total / max(count, 1)
    variance = np.maximum(total_square / max(count, 1) - mean * mean, 1e-8)
    std = np.sqrt(variance).clip(1e-4)


    natural_scale = [ROTATION_VALID_INDEX, POSITION_FEATURE_INDEX]
    if data.spec["thm"]:
        thermal_start = data.spec["imu"]
        thermal_sensors = data.spec["thm"] // 2
        natural_scale.extend(range(thermal_start + thermal_sensors, thermal_start + data.spec["thm"]))
        tof_value_start = thermal_start + data.spec["thm"]


        natural_scale.extend(range(tof_value_start, tof_value_start + data.spec["tof_value"]))
        no_return_start = tof_value_start + data.spec["tof_value"]
        summary_start = no_return_start + data.spec["tof_no_return"] + data.spec["tof_missing"]
        natural_scale.extend(range(no_return_start, summary_start))
        for sensor in range(5):
            natural_scale.extend(summary_start + sensor * 7 + offset for offset in (4, 5, 6))
    mean[natural_scale] = 0.0
    std[natural_scale] = 1.0
    static_mean, static_std = data.static[indices].mean(axis=0), data.static[indices].std(axis=0).clip(1e-4)
    return {
        "mean": mean.astype("float32"), "std": std.astype("float32"),
        "static_mean": static_mean.astype("float32"), "static_std": static_std.astype("float32"),
    }


def scale(data: Data, scaler: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    x = ((data.x - scaler["mean"]) / scaler["std"]).astype("float32")
    x[~data.mask] = 0.0
    static = ((data.static - scaler["static_mean"]) / scaler["static_std"]).astype("float32")
    return x, static


def scale_subset(data: Data, indices: np.ndarray, scaler: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale only a validation/test subset, avoiding a second full-tensor copy."""
    mask = data.mask[indices]
    x = ((data.x[indices] - scaler["mean"]) / scaler["std"]).astype("float32")
    x[~mask] = 0.0
    static = ((data.static[indices] - scaler["static_mean"]) / scaler["static_std"]).astype("float32")
    return x, mask, static


def missing_full_raw(spec: dict[str, int]) -> np.ndarray:
    """Raw feature vector for a disconnected THM/ToF device."""
    raw = np.zeros(sum(spec.values()), dtype="float32")
    missing_start = spec["imu"] + spec["thm"] + spec["tof_value"] + spec["tof_no_return"]
    raw[missing_start:missing_start + spec["tof_missing"]] = 1.0
    start = missing_start + spec["tof_missing"]

    raw[start:].reshape(5, 7)[:, 6] = 1.0
    return raw


class SequenceDataset(Dataset):
    def __init__(
        self, x, mask, static, y, fine_y, orientation_y, behavior_y, joint_y, scaler, indices,
    ):


        self.x, self.mask, self.static = x, mask, static
        self.y, self.fine_y, self.orientation_y = y, fine_y, orientation_y
        self.behavior_y, self.joint_y = behavior_y, joint_y
        self.indices = np.asarray(indices)
        self.mean, self.std = scaler["mean"], scaler["std"]
        self.static_mean, self.static_std = scaler["static_mean"], scaler["static_std"]
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, i):
        index = self.indices[i]
        raw = self.x[index]
        x = ((raw - self.mean) / self.std).astype("float32")
        mask = self.mask[index]
        x[~mask] = 0.0
        static = ((self.static[index] - self.static_mean) / self.static_std).astype("float32")


        joint = -1 if self.joint_y is None else int(self.joint_y[index])
        return (
            torch.from_numpy(x), torch.from_numpy(mask), torch.from_numpy(static),
            torch.tensor(self.y[index], dtype=torch.long), torch.tensor(self.fine_y[index], dtype=torch.long),
            torch.tensor(self.orientation_y[index], dtype=torch.long), torch.tensor(self.behavior_y[index], dtype=torch.long),
            torch.tensor(joint, dtype=torch.long),
        )


DEFAULT_ARCHITECTURE = {


    "temporal_encoder": "hierarchical_phase_query_hybrid",
    "acceleration_channels": 40,
    "rotation_channels": 56,
    "angular_velocity_channels": 40,
    "linear_acceleration_channels": 40,
    "motion_context_channels": 48,
    "motion_fusion_channels": 160,
    "thermal_channels": 48,
    "tof_grid_channels": 32,
    "tof_sensor_channels": 48,
    "tof_fusion_channels": 160,
    "fusion_channels": 224,
    "branch_kernels": [3, 7, 15],
    "temporal_kernel": 15,
    "temporal_blocks": 2,
    "local_temporal_dilations": [1, 2, 4, 8],
    "attention_heads": 4,
    "ff_multiplier": 2,
    "static_channels": 64,
    "semantic_channels": 192,
    "representation_channels": 512,
    "phase_bins": 4,
    "phase_token_channels": 192,
    "identity_channels": 192,
    "identity_blocks": 1,
    "identity_heads": 4,
    "tof_pool_size": 4,
    "demographic_dropout": 0.35,
    "region_loss_weight": 0.08,
    "action_loss_weight": 0.06,
    "identity_loss_weight": 0.45,
    "aux_sensor_dropout": 0.01,
    "joint_classes": 0,
}


def architecture_config(saved: dict | None = None, joint_classes: int | None = None) -> dict:
    """Validate and complete the shape settings stored with a model bundle."""
    config = copy.deepcopy(DEFAULT_ARCHITECTURE)
    if saved:
        if saved.get("temporal_encoder") != DEFAULT_ARCHITECTURE["temporal_encoder"]:
            raise ValueError(f"Unsupported temporal encoder: {saved.get('temporal_encoder')!r}")
        for key in config:
            if key in saved:
                config[key] = saved[key]
    if joint_classes is not None:
        config["joint_classes"] = int(joint_classes)
    channel_keys = (
        "acceleration_channels", "rotation_channels", "angular_velocity_channels",
        "linear_acceleration_channels", "motion_context_channels", "motion_fusion_channels",
        "thermal_channels", "tof_grid_channels", "tof_sensor_channels", "tof_fusion_channels",
        "fusion_channels", "static_channels", "semantic_channels", "representation_channels",
        "phase_token_channels", "identity_channels",
    )
    integer_keys = (
        *channel_keys, "temporal_kernel", "temporal_blocks", "attention_heads",
        "ff_multiplier", "tof_pool_size", "phase_bins", "identity_blocks",
        "identity_heads", "joint_classes",
    )
    for key in integer_keys:
        config[key] = int(config[key])
    if min(config[key] for key in channel_keys) < 1:
        raise ValueError("All channel counts must be positive")
    config["branch_kernels"] = [int(value) for value in config["branch_kernels"]]
    if not config["branch_kernels"] or any(
        value < 1 or value % 2 == 0 for value in config["branch_kernels"]
    ):
        raise ValueError("branch_kernels must contain positive odd kernel sizes")
    if config["temporal_kernel"] < 1 or config["temporal_kernel"] % 2 == 0:
        raise ValueError("temporal_kernel must be a positive odd integer")
    if config["temporal_blocks"] < 1:
        raise ValueError("temporal_blocks must be positive")
    config["local_temporal_dilations"] = [int(value) for value in config["local_temporal_dilations"]]
    if not config["local_temporal_dilations"] or min(config["local_temporal_dilations"]) < 1:
        raise ValueError("local_temporal_dilations must contain positive values")
    if config["attention_heads"] < 1 or config["fusion_channels"] % config["attention_heads"]:
        raise ValueError("fusion_channels must be divisible by attention_heads")
    if config["tof_sensor_channels"] % config["attention_heads"]:
        raise ValueError("tof_sensor_channels must be divisible by attention_heads")
    if (
        config["identity_heads"] < 1
        or config["identity_channels"] % config["identity_heads"]
        or config["phase_token_channels"] % config["identity_heads"]
    ):
        raise ValueError(
            "identity_channels and phase_token_channels must be divisible by positive identity_heads"
        )
    if config["phase_bins"] < 2 or config["identity_blocks"] < 1:
        raise ValueError("phase_bins must be at least two and identity_blocks must be positive")
    if config["ff_multiplier"] < 1:
        raise ValueError("ff_multiplier must be positive")
    if config["tof_pool_size"] not in (1, 2, 4, 8):
        raise ValueError("tof_pool_size must be one of 1, 2, 4, or 8")
    for key in (
        "demographic_dropout", "region_loss_weight", "action_loss_weight",
        "identity_loss_weight",
        "aux_sensor_dropout",
    ):
        config[key] = float(config[key])
    for key in (
        "demographic_dropout", "aux_sensor_dropout",
    ):
        if not 0.0 <= config[key] <= 1.0:
            raise ValueError(f"{key} must be between 0 and 1")
    if min(config[key] for key in (
        "region_loss_weight", "action_loss_weight", "identity_loss_weight",
    )) < 0:
        raise ValueError("Auxiliary loss weights must be non-negative")
    if config["joint_classes"] < 0:
        raise ValueError("joint_classes must be non-negative")
    return config


def _channel_layer_norm(x: torch.Tensor, norm: nn.LayerNorm) -> torch.Tensor:

    return norm(x.transpose(1, 2)).transpose(1, 2)


def _hierarchical_main_logits(gate: torch.Tensor, identity: torch.Tensor) -> torch.Tensor:

    conditional = F.log_softmax(identity.float(), dim=1).to(identity.dtype)
    non_target = torch.zeros_like(gate).unsqueeze(1)
    return torch.cat([gate.unsqueeze(1) + conditional, non_target], dim=1)


def _hierarchical_fine_logits(
    gate: torch.Tensor, target_identity: torch.Tensor, non_target_identity: torch.Tensor,
) -> torch.Tensor:
    """Build the 18-way auxiliary head from two conditional specialists."""
    target = gate.unsqueeze(1) + F.log_softmax(target_identity.float(), dim=1).to(target_identity.dtype)
    non_target = F.log_softmax(non_target_identity.float(), dim=1).to(non_target_identity.dtype)
    return torch.cat([target, non_target], dim=1)


class MaskedTemporalStem(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, dropout: float = 0.05):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding)
        self.norm1 = nn.LayerNorm(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.LayerNorm(out_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        valid = mask.unsqueeze(1).to(dtype=x.dtype)
        h = F.gelu(_channel_layer_norm(self.conv1(x * valid), self.norm1)) * valid
        h = self.dropout(F.gelu(_channel_layer_norm(self.conv2(h), self.norm2))) * valid
        return h


class MaskedMultiScaleBlock(nn.Module):

    def __init__(self, channels: int, kernels: list[int], dropout: float = 0.12):
        super().__init__()
        self.depthwise = nn.ModuleList([
            nn.Conv1d(channels, channels, kernel, padding=kernel // 2, groups=channels)
            for kernel in kernels
        ])
        self.mix = nn.Conv1d(channels * len(kernels), channels, 1)
        self.norm = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)
        squeeze_channels = max(channels // 8, 12)
        self.channel_gate = nn.Sequential(
            nn.Linear(channels, squeeze_channels), nn.GELU(),
            nn.Linear(squeeze_channels, channels), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        valid = mask.unsqueeze(1).to(dtype=x.dtype)
        inputs = x * valid
        h = torch.cat([convolution(inputs) for convolution in self.depthwise], dim=1)
        h = self.drop(F.gelu(_channel_layer_norm(self.mix(h), self.norm))) * valid
        pooled = (h * valid).sum(dim=2) / valid.sum(dim=2).clamp_min(1.0)
        h = h * self.channel_gate(pooled).unsqueeze(-1)
        return F.gelu((x + h) * valid) * valid


def _group_count(channels: int, maximum: int = 8) -> int:

    for groups in range(min(maximum, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ConditionalFeatureNorm(nn.Module):

    def __init__(self, channels: int, demographic_channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.affine = nn.Linear(demographic_channels, 2 * channels)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, demographic: torch.Tensor) -> torch.Tensor:
        normalized = _channel_layer_norm(x, self.norm)
        gamma, beta = self.affine(demographic).chunk(2, dim=1)
        gamma = 0.20 * torch.tanh(gamma).unsqueeze(-1)
        beta = 0.20 * torch.tanh(beta).unsqueeze(-1)
        valid = mask.unsqueeze(1).to(dtype=x.dtype)
        return (normalized * (1.0 + gamma) + beta) * valid


class MaskedConformerBlock(nn.Module):

    def __init__(self, channels: int, heads: int, expansion: int, kernel_size: int, dropout: float = 0.12):
        super().__init__()
        hidden = channels * expansion
        self.ffn1_norm = nn.LayerNorm(channels)
        self.ffn1 = nn.Sequential(
            nn.Linear(channels, hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, channels), nn.Dropout(dropout),
        )
        self.attention_norm = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(
            channels, heads, dropout=dropout, batch_first=True,
        )
        self.attention_drop = nn.Dropout(dropout)
        self.convolution_norm = nn.LayerNorm(channels)
        self.pointwise_in = nn.Conv1d(channels, 2 * channels, 1)
        self.depthwise = nn.Conv1d(
            channels, channels, kernel_size, padding=kernel_size // 2, groups=channels,
        )
        self.depthwise_norm = nn.LayerNorm(channels)
        self.pointwise_out = nn.Conv1d(channels, channels, 1)
        self.convolution_drop = nn.Dropout(dropout)
        self.ffn2_norm = nn.LayerNorm(channels)
        self.ffn2 = nn.Sequential(
            nn.Linear(channels, hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, channels), nn.Dropout(dropout),
        )
        self.output_norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        valid = mask.unsqueeze(-1).to(dtype=x.dtype)
        x = (x + 0.5 * self.ffn1(self.ffn1_norm(x))) * valid
        normalized = self.attention_norm(x)
        attended, _ = self.attention(
            normalized, normalized, normalized, key_padding_mask=~mask.bool(), need_weights=False,
        )
        x = (x + self.attention_drop(attended)) * valid
        convolution = self.convolution_norm(x).transpose(1, 2)
        convolution = F.glu(self.pointwise_in(convolution), dim=1)
        convolution = self.depthwise(convolution * mask.unsqueeze(1).to(x.dtype))
        convolution = F.silu(_channel_layer_norm(convolution, self.depthwise_norm))
        convolution = self.convolution_drop(self.pointwise_out(convolution)).transpose(1, 2)
        x = (x + convolution) * valid
        x = (x + 0.5 * self.ffn2(self.ffn2_norm(x))) * valid
        return self.output_norm(x) * valid


class MaskedDilatedGatedBlock(nn.Module):

    def __init__(self, channels: int, dilation: int, dropout: float = 0.10):
        super().__init__()
        self.input_norm = nn.LayerNorm(channels)
        self.pointwise_in = nn.Conv1d(channels, 2 * channels, 1)
        self.depthwise = nn.Conv1d(
            channels, channels, 5, padding=2 * dilation, dilation=dilation, groups=channels,
        )
        self.depthwise_norm = nn.LayerNorm(channels)
        self.pointwise_out = nn.Conv1d(channels, channels, 1)
        self.dropout = nn.Dropout(dropout)
        self.residual_scale = nn.Parameter(torch.tensor(-0.50, dtype=torch.float32))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        valid = mask.unsqueeze(-1).to(x.dtype)
        h = (self.input_norm(x) * valid).transpose(1, 2)
        h = F.glu(self.pointwise_in(h), dim=1)
        h = self.depthwise(h * mask.unsqueeze(1).to(h.dtype))
        h = F.silu(_channel_layer_norm(h, self.depthwise_norm))
        h = self.dropout(self.pointwise_out(h).transpose(1, 2)) * valid
        return (x + self.residual_scale.sigmoid() * h) * valid


class SoftPhaseProgressPool(nn.Module):

    def __init__(self, input_channels: int, token_channels: int, bins: int):
        super().__init__()
        self.bins = int(bins)
        self.input_projection = nn.Sequential(
            nn.LayerNorm(input_channels), nn.Linear(input_channels, token_channels), nn.GELU(),
        )
        self.phase_embedding = nn.Parameter(torch.zeros(len(BEHAVIORS), token_channels))
        self.bin_embedding = nn.Parameter(torch.zeros(self.bins, token_channels))
        self.mass_projection = nn.Linear(1, token_channels)
        self.output_norm = nn.LayerNorm(token_channels)
        nn.init.normal_(self.phase_embedding, std=0.02)
        nn.init.normal_(self.bin_embedding, std=0.02)

    def forward(
        self, values: torch.Tensor, phase_logits: torch.Tensor, mask: torch.Tensor,
    ) -> torch.Tensor:
        projected = self.input_projection(values)
        valid = mask.unsqueeze(-1).to(torch.float32)
        probability = F.softmax(phase_logits.float(), dim=-1) * valid
        total = probability.sum(dim=1, keepdim=True).clamp_min(1e-6)
        progress = (probability.cumsum(dim=1) - 0.5 * probability) / total
        centres = (
            (torch.arange(self.bins, device=values.device, dtype=torch.float32) + 0.5)
            / float(self.bins)
        )
        width = 0.55 / float(self.bins)
        kernel = torch.exp(
            -0.5 * ((progress.unsqueeze(-1) - centres.view(1, 1, 1, -1)) / width).square()
        )
        weights = probability.unsqueeze(-1) * kernel
        denominator = weights.sum(dim=1).clamp_min(1e-6)
        pool_weights = weights.to(projected.dtype)
        tokens = torch.einsum("btpk,btd->bpkd", pool_weights, projected)
        tokens = tokens / denominator.unsqueeze(-1).to(tokens.dtype)
        valid_count = mask.sum(dim=1, keepdim=True).clamp_min(1).to(torch.float32)
        mass = (denominator / valid_count.unsqueeze(-1)).unsqueeze(-1).to(tokens.dtype)
        tokens = tokens + self.mass_projection(mass)
        tokens = tokens + self.phase_embedding[None, :, None, :] + self.bin_embedding[None, None, :, :]
        tokens = self.output_norm(tokens).reshape(len(values), len(BEHAVIORS) * self.bins, -1)
        return tokens


class PhaseQueryIdentityDecoder(nn.Module):

    def __init__(
        self, token_channels: int, representation_channels: int, demographic_channels: int,
        identity_channels: int, heads: int,
    ):
        super().__init__()
        self.token_projection = nn.Linear(token_channels, identity_channels)
        self.region_queries = nn.Parameter(torch.zeros(len(REGIONS), identity_channels))
        self.action_queries = nn.Parameter(torch.zeros(len(ACTIONS), identity_channels))
        self.class_residual = nn.Parameter(torch.zeros(len(TARGET), identity_channels))
        self.representation_condition = nn.Linear(representation_channels, identity_channels)
        self.demographic_condition = nn.Linear(demographic_channels, identity_channels)
        self.cross_attention = nn.MultiheadAttention(
            identity_channels, heads, dropout=0.10, batch_first=True,
        )
        self.query_norm = nn.LayerNorm(identity_channels)
        self.class_prototypes = nn.Parameter(torch.zeros(len(TARGET), identity_channels))
        self.class_bias = nn.Parameter(torch.zeros(len(TARGET)))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32))
        self.register_buffer(
            "class_to_region", torch.tensor(CLASS_TO_REGION, dtype=torch.long), persistent=False,
        )
        self.register_buffer(
            "class_to_action", torch.tensor(CLASS_TO_ACTION, dtype=torch.long), persistent=False,
        )
        for parameter in (
            self.region_queries, self.action_queries, self.class_residual,
            self.class_prototypes,
        ):
            nn.init.normal_(parameter, std=0.02)

    def forward(
        self, tokens: torch.Tensor, representation: torch.Tensor,
        demographic: torch.Tensor,
    ) -> torch.Tensor:
        memory = self.token_projection(tokens)
        base = (
            self.region_queries.index_select(0, self.class_to_region)
            + self.action_queries.index_select(0, self.class_to_action)
            + self.class_residual
        )
        condition = 0.20 * torch.tanh(self.representation_condition(representation))
        condition = condition + 0.10 * torch.tanh(self.demographic_condition(demographic))
        queries = base.unsqueeze(0) + condition.unsqueeze(1)
        contexts, _ = self.cross_attention(queries, memory, memory, need_weights=False)
        contexts = self.query_norm(contexts + queries)
        normalized_contexts = F.normalize(contexts.float(), dim=-1).to(contexts.dtype)
        prototypes = F.normalize(self.class_prototypes.float(), dim=-1).to(contexts.dtype)
        scale = self.logit_scale.exp().clamp(1.0, 30.0).to(contexts.dtype)
        base_logits = scale * (normalized_contexts * prototypes.unsqueeze(0)).sum(dim=-1)
        return base_logits + self.class_bias


class HierarchicalPhaseQuerySensorNetwork(nn.Module):

    def __init__(self, spec: dict[str, int], architecture: dict | None = None):
        super().__init__()
        self.spec = dict(spec)
        self.architecture = architecture_config(architecture)
        self.joint_classes = int(self.architecture["joint_classes"])
        self.has_full_sensors = bool(spec["thm"])
        acceleration_channels = self.architecture["acceleration_channels"]
        rotation_channels = self.architecture["rotation_channels"]
        angular_velocity_channels = self.architecture["angular_velocity_channels"]
        linear_acceleration_channels = self.architecture["linear_acceleration_channels"]
        motion_context_channels = self.architecture["motion_context_channels"]
        motion_fusion_channels = self.architecture["motion_fusion_channels"]
        thermal_channels = self.architecture["thermal_channels"]
        tof_grid_channels = self.architecture["tof_grid_channels"]
        tof_sensor_channels = self.architecture["tof_sensor_channels"]
        tof_fusion_channels = self.architecture["tof_fusion_channels"]
        fusion_channels = self.architecture["fusion_channels"]
        static_channels = self.architecture["static_channels"]
        semantic_channels = self.architecture["semantic_channels"]
        representation_channels = self.architecture["representation_channels"]
        branch_kernels = self.architecture["branch_kernels"]

        self.demographic_encoder = nn.Sequential(
            nn.LayerNorm(len(DEMOGRAPHIC_FEATURES)),
            nn.Linear(len(DEMOGRAPHIC_FEATURES), static_channels), nn.GELU(), nn.Dropout(0.10),
            nn.Linear(static_channels, static_channels), nn.GELU(),
        )
        self.demographic_dropout = float(self.architecture["demographic_dropout"])


        self.acceleration_stem = MaskedTemporalStem(3, acceleration_channels, kernel_size=5)
        self.rotation_stem = MaskedTemporalStem(6, rotation_channels, kernel_size=5)
        self.angular_velocity_stem = MaskedTemporalStem(3, angular_velocity_channels, kernel_size=3)
        self.linear_acceleration_stem = MaskedTemporalStem(6, linear_acceleration_channels, kernel_size=5)
        self.motion_context_stem = MaskedTemporalStem(18, motion_context_channels, kernel_size=3)
        branch_channels = [
            acceleration_channels, rotation_channels, angular_velocity_channels,
            linear_acceleration_channels, motion_context_channels,
        ]
        self.motion_fuse = MaskedTemporalStem(sum(branch_channels), motion_fusion_channels, kernel_size=1)
        self.motion_temporal = MaskedMultiScaleBlock(
            motion_fusion_channels, branch_kernels, dropout=0.08,
        )
        self.motion_condition = ConditionalFeatureNorm(motion_fusion_channels, static_channels)

        if self.has_full_sensors:


            self.thm_stem = MaskedTemporalStem(20, thermal_channels)
            self.thm_temporal = MaskedMultiScaleBlock(
                thermal_channels, branch_kernels, dropout=0.08,
            )
            self.thermal_condition = ConditionalFeatureNorm(thermal_channels, static_channels)


            self.tof_grid = nn.Sequential(
                nn.Conv2d(8, 24, 3, padding=1), nn.GroupNorm(_group_count(24), 24), nn.GELU(),
                nn.Conv2d(24, tof_grid_channels, 3, padding=1),
                nn.GroupNorm(_group_count(tof_grid_channels), tof_grid_channels), nn.GELU(),
                nn.Conv2d(tof_grid_channels, tof_grid_channels, 3, padding=1),
                nn.GroupNorm(_group_count(tof_grid_channels), tof_grid_channels), nn.GELU(),
            )
            pool_size = self.architecture["tof_pool_size"]
            self.tof_spatial_projection = nn.Sequential(
                nn.LayerNorm(tof_grid_channels * pool_size * pool_size),
                nn.Linear(tof_grid_channels * pool_size * pool_size, tof_sensor_channels), nn.GELU(),
            )
            self.tof_sensor_embedding = nn.Parameter(torch.zeros(5, tof_sensor_channels))
            nn.init.normal_(self.tof_sensor_embedding, std=0.02)
            self.tof_sensor_attention = nn.MultiheadAttention(
                tof_sensor_channels, self.architecture["attention_heads"],
                dropout=0.08, batch_first=True,
            )
            self.tof_sensor_attention_norm = nn.LayerNorm(tof_sensor_channels)
            self.tof_sensor_stems = nn.ModuleList([
                MaskedTemporalStem(tof_sensor_channels + 7, tof_sensor_channels)
                for _ in range(5)
            ])
            self.tof_sensor_temporal = MaskedMultiScaleBlock(
                tof_sensor_channels, branch_kernels, dropout=0.08,
            )
            self.tof_fuse = MaskedTemporalStem(5 * tof_sensor_channels, tof_fusion_channels, kernel_size=1)
            self.tof_temporal = MaskedMultiScaleBlock(
                tof_fusion_channels, branch_kernels, dropout=0.08,
            )
            self.tof_condition = ConditionalFeatureNorm(tof_fusion_channels, static_channels)
            self.full_fuse = MaskedTemporalStem(
                motion_fusion_channels + thermal_channels + tof_fusion_channels, fusion_channels, kernel_size=1,
            )
        else:
            self.imu_fuse = MaskedTemporalStem(motion_fusion_channels, fusion_channels, kernel_size=1)

        self.fusion_condition = ConditionalFeatureNorm(fusion_channels, static_channels)
        self.temporal_encoder = nn.ModuleList([
            MaskedConformerBlock(
                fusion_channels, self.architecture["attention_heads"], self.architecture["ff_multiplier"],
                self.architecture["temporal_kernel"],
            ) for _ in range(self.architecture["temporal_blocks"])
        ])
        self.local_temporal_encoder = nn.ModuleList([
            MaskedDilatedGatedBlock(fusion_channels, dilation)
            for dilation in self.architecture["local_temporal_dilations"]
        ])
        self.temporal_fusion_gate = nn.Sequential(
            nn.LayerNorm(2 * fusion_channels), nn.Linear(2 * fusion_channels, fusion_channels), nn.Sigmoid(),
        )
        self.temporal_output_norm = nn.LayerNorm(fusion_channels)
        self.behavior_head = nn.Sequential(
            nn.LayerNorm(fusion_channels), nn.Dropout(0.10), nn.Linear(fusion_channels, len(BEHAVIORS)),
        )
        self.global_attention = nn.Sequential(
            nn.Linear(fusion_channels, fusion_channels // 2), nn.Tanh(), nn.Linear(fusion_channels // 2, 1),
        )
        self.phase_attentions = nn.ModuleList([
            nn.Sequential(
                nn.Linear(fusion_channels, fusion_channels // 2), nn.Tanh(),
                nn.Linear(fusion_channels // 2, 1),
            ) for _ in BEHAVIORS
        ])
        self.phase_evidence_scale = nn.Parameter(torch.tensor(-0.85, dtype=torch.float32))
        phase_token_channels = self.architecture["phase_token_channels"]
        identity_channels = self.architecture["identity_channels"]
        self.phase_progress_pool = SoftPhaseProgressPool(
            fusion_channels + motion_fusion_channels,
            phase_token_channels, self.architecture["phase_bins"],
        )
        phase_layer = nn.TransformerEncoderLayer(
            d_model=phase_token_channels, nhead=self.architecture["identity_heads"],
            dim_feedforward=2 * phase_token_channels, dropout=0.10,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.phase_token_encoder = nn.TransformerEncoder(
            phase_layer, num_layers=self.architecture["identity_blocks"],
            norm=nn.LayerNorm(phase_token_channels),
        )

        region_inputs = 2 * fusion_channels + motion_fusion_channels + static_channels


        action_inputs = (
            fusion_channels + motion_fusion_channels + static_channels
            + 2 * len(MOTION_DYNAMIC_FEATURES)
        )
        if self.has_full_sensors:
            region_inputs += thermal_channels + tof_fusion_channels
            action_inputs += thermal_channels + tof_fusion_channels
        self.region_encoder = nn.Sequential(
            nn.LayerNorm(region_inputs), nn.Linear(region_inputs, semantic_channels),
            nn.GELU(), nn.Dropout(0.20),
        )
        self.action_encoder = nn.Sequential(
            nn.LayerNorm(action_inputs), nn.Linear(action_inputs, semantic_channels),
            nn.GELU(), nn.Dropout(0.20),
        )
        self.region_head = nn.Linear(semantic_channels, len(REGIONS))
        self.action_head = nn.Linear(semantic_channels, len(ACTIONS))


        representation_inputs = (
            7 * fusion_channels + 2 * semantic_channels + static_channels
            + 3 * len(BEHAVIORS)
        )
        self.representation = nn.Sequential(
            nn.LayerNorm(representation_inputs),
            nn.Linear(representation_inputs, representation_channels),
            nn.GELU(), nn.Dropout(0.30),
        )
        orientation_inputs = representation_channels + phase_token_channels
        self.orientation_head = nn.Sequential(
            nn.LayerNorm(orientation_inputs), nn.Linear(orientation_inputs, representation_channels // 2),
            nn.GELU(), nn.Dropout(0.15), nn.Linear(representation_channels // 2, len(ORIENTATIONS)),
        )
        self.target_identity_decoder = PhaseQueryIdentityDecoder(
            phase_token_channels, representation_channels, static_channels,
            identity_channels, self.architecture["identity_heads"],
        )
        self.fine_identity_projection = nn.Sequential(
            nn.LayerNorm(representation_channels), nn.Linear(representation_channels, identity_channels),
            nn.Dropout(0.20),
        )
        self.fine_identity_prototypes = nn.Parameter(torch.zeros(len(TARGET), identity_channels))
        nn.init.normal_(self.fine_identity_prototypes, std=0.02)
        self.fine_identity_scale = nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32))
        self.non_target_identity_head = nn.Sequential(
            nn.LayerNorm(representation_channels), nn.Linear(representation_channels, representation_channels // 2),
            nn.GELU(), nn.Dropout(0.20), nn.Linear(representation_channels // 2, len(NON_TARGET)),
        )


        self.main_gate_head = nn.Linear(representation_channels, 1)
        self.fine_gate_head = nn.Linear(representation_channels, 1)
        self.joint_head = (
            nn.Sequential(
                nn.LayerNorm(representation_channels + phase_token_channels + len(ORIENTATIONS)),
                nn.Linear(
                    representation_channels + phase_token_channels + len(ORIENTATIONS),
                    representation_channels,
                ),
                nn.GELU(), nn.Dropout(0.20), nn.Linear(representation_channels, self.joint_classes),
            ) if self.joint_classes else None
        )
    def _motion_features(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Encode physically meaningful IMU groups, then fuse them in time."""
        imu = x[:, :, :self.spec["imu"]]
        groups = [
            imu[:, :, :3],
            imu[:, :, 3:9],
            imu[:, :, 20:23],
            torch.cat([
                imu[:, :, 9:12], imu[:, :, LINEAR_BODY_SLICE],
            ], dim=-1),


            torch.cat([
                imu[:, :, 12:20], imu[:, :, 23:25], imu[:, :, 28:36],
            ], dim=-1),
        ]
        stems = [
            self.acceleration_stem, self.rotation_stem, self.angular_velocity_stem,
            self.linear_acceleration_stem, self.motion_context_stem,
        ]
        encoded = []
        for values, stem in zip(groups, stems):
            encoded.append(stem(values.transpose(1, 2), mask))
        fused = self.motion_fuse(torch.cat(encoded, dim=1), mask)
        return self.motion_temporal(fused, mask)

    @staticmethod
    def _early_reference(values: torch.Tensor, available: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:

        batch, steps = mask.shape
        lengths = mask.sum(dim=1).clamp_min(1)


        early_steps = ((lengths + 9) // 10).clamp_min(1)
        positions = torch.arange(steps, device=values.device).unsqueeze(0)
        early_frame = positions < early_steps.unsqueeze(1)
        extra = [1] * (values.ndim - 2)
        early_frame = early_frame.view(batch, steps, *extra).to(values.dtype)
        sequence_frame = mask.view(batch, steps, *extra).to(values.dtype)
        available = available.to(values.dtype) * sequence_frame
        early_available = available * early_frame
        early_count = early_available.sum(dim=1, keepdim=True)
        all_count = available.sum(dim=1, keepdim=True)
        early_mean = (values * early_available).sum(dim=1, keepdim=True) / early_count.clamp_min(1.0)
        all_mean = (values * available).sum(dim=1, keepdim=True) / all_count.clamp_min(1.0)
        return torch.where(early_count > 0, early_mean, all_mean)

    def _thermal_features(
        self, x: torch.Tensor, mask: torch.Tensor, start: int,
    ) -> tuple[torch.Tensor, int]:
        sensors = self.spec["thm"] // 2
        value = x[:, :, start:start + sensors]; start += sensors
        present = x[:, :, start:start + sensors].clamp(0.0, 1.0); start += sensors
        baseline = self._early_reference(value, present, mask)
        sequence_present = (
            (present > 0.5) & mask.unsqueeze(-1).bool()
        ).any(dim=1, keepdim=True).to(value.dtype)
        delta = (value - baseline) * sequence_present
        previous = torch.cat([value[:, :1], value[:, :-1]], dim=1)
        previous_present = torch.cat([present[:, :1], present[:, :-1]], dim=1)
        derivative = (value - previous) * present * previous_present
        features = torch.cat([value * sequence_present, delta, derivative, present], dim=-1)
        thermal = self.thm_stem(features.transpose(1, 2), mask)
        return self.thm_temporal(thermal, mask), start

    def _tof_features(self, x: torch.Tensor, mask: torch.Tensor, start: int) -> tuple[torch.Tensor, int]:
        batch, steps, _ = x.shape
        value = x[:, :, start:start + 320]; start += 320
        no_return = x[:, :, start:start + 320]; start += 320
        missing = x[:, :, start:start + 320]; start += 320
        summary = x[:, :, start:start + self.spec["tof_summary"]]; start += self.spec["tof_summary"]
        value = value.reshape(batch, steps, 5, 8, 8)
        no_return = no_return.reshape(batch, steps, 5, 8, 8)
        missing = missing.reshape(batch, steps, 5, 8, 8)
        available = (1.0 - missing).clamp(0.0, 1.0)
        pixel_valid = (1.0 - no_return - missing).clamp(0.0, 1.0)
        baseline = self._early_reference(value, available, mask)
        baseline_delta = (value - baseline) * available
        previous = torch.cat([value[:, :1], value[:, :-1]], dim=1)
        previous_available = torch.cat([available[:, :1], available[:, :-1]], dim=1)
        temporal_delta = (value - previous) * available * previous_available
        grids = torch.stack([
            value * available, baseline_delta, temporal_delta,
            no_return, missing, pixel_valid,
        ], dim=3).reshape(batch * steps, 5, 6, 8, 8)


        valid_frames = mask.reshape(-1).nonzero(as_tuple=False).flatten()
        valid_grids = grids.index_select(0, valid_frames).reshape(-1, 6, 8, 8)
        coordinate = torch.linspace(-1.0, 1.0, 8, device=x.device, dtype=x.dtype)
        yy, xx = torch.meshgrid(coordinate, coordinate, indexing="ij")
        coordinates = torch.stack([xx, yy], dim=0).unsqueeze(0).expand(len(valid_grids), -1, -1, -1)
        valid_grids = torch.cat([valid_grids, coordinates], dim=1)
        pool_size = self.architecture["tof_pool_size"]
        valid_spatial = F.adaptive_avg_pool2d(self.tof_grid(valid_grids), (pool_size, pool_size)).flatten(1)
        valid_embeddings = self.tof_spatial_projection(valid_spatial)
        grid_embeddings = valid_embeddings.new_zeros((batch * steps, 5, valid_embeddings.shape[-1]))
        grid_embeddings[valid_frames] = valid_embeddings.reshape(-1, 5, valid_embeddings.shape[-1])
        grids = grid_embeddings.reshape(batch, steps, 5, -1)
        sensor_tokens = grids.reshape(batch * steps, 5, -1) + self.tof_sensor_embedding.unsqueeze(0)
        normalized_tokens = self.tof_sensor_attention_norm(sensor_tokens)
        attended_tokens, _ = self.tof_sensor_attention(
            normalized_tokens, normalized_tokens, normalized_tokens, need_weights=False,
        )
        grids = (sensor_tokens + attended_tokens).reshape(batch, steps, 5, -1)
        grids = grids * mask[:, :, None, None].to(grids.dtype)
        summary = summary.reshape(batch, steps, 5, 7)
        per_sensor = []
        for sensor in range(5):
            spatial = grids[:, :, sensor, :]
            sensor_input = torch.cat([spatial, summary[:, :, sensor, :]], dim=-1)
            sensor_input = sensor_input * mask.unsqueeze(-1).to(dtype=sensor_input.dtype)
            sensor_features = self.tof_sensor_stems[sensor](sensor_input.transpose(1, 2), mask)
            per_sensor.append(self.tof_sensor_temporal(sensor_features, mask))
        tof = self.tof_fuse(torch.cat(per_sensor, dim=1), mask)
        return self.tof_temporal(tof, mask), start

    @staticmethod
    def _weighted_pool(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Pool [batch, channels, time] values with [batch, time] weights."""
        return (values * weights.unsqueeze(1).to(values.dtype)).sum(dim=2)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor, static: torch.Tensor,
        return_joint: bool = False, return_aux: bool = False,
    ):
        demographic = self.demographic_encoder(static)
        if self.training and self.demographic_dropout > 0.0:
            keep = (torch.rand(len(x), 1, device=x.device) >= self.demographic_dropout).to(demographic.dtype)
            demographic = demographic * keep

        offset = self.spec["imu"]
        imu = self._motion_features(x, mask)
        imu = self.motion_condition(imu, mask, demographic)
        if self.has_full_sensors:
            thm, offset = self._thermal_features(x, mask, offset)
            thm = self.thermal_condition(thm, mask, demographic)
            tof, offset = self._tof_features(x, mask, offset)
            tof = self.tof_condition(tof, mask, demographic)
            if offset != x.shape[-1]:
                raise RuntimeError(f"Full-sensor feature layout ended at {offset}, expected {x.shape[-1]}")
            h = self.full_fuse(torch.cat([imu, thm, tof], dim=1), mask)
        else:
            h = self.imu_fuse(imu, mask)
        h = self.fusion_condition(h, mask, demographic).transpose(1, 2)


        position = x[:, :, POSITION_FEATURE_INDEX].clamp(0.0, 1.0)
        valid = mask.unsqueeze(-1).to(h.dtype)
        h = h * valid
        temporal_input = h
        global_h = h
        for block in self.temporal_encoder:
            global_h = block(global_h, mask)
        local_h = temporal_input
        for block in self.local_temporal_encoder:
            local_h = block(local_h, mask)
        temporal_gate = self.temporal_fusion_gate(torch.cat([local_h, global_h], dim=-1))
        h = self.temporal_output_norm(
            temporal_gate * local_h + (1.0 - temporal_gate) * global_h
        ) * valid

        phase_logits = self.behavior_head(h) * valid
        phase_tokens = self.phase_progress_pool(
            torch.cat([h, imu.transpose(1, 2)], dim=-1), phase_logits, mask,
        )
        phase_tokens = self.phase_token_encoder(phase_tokens)
        phase_token_summary = phase_tokens.mean(dim=1)
        mask_bool = mask.bool()
        attention = self.global_attention(h).squeeze(-1)
        attention = attention.masked_fill(~mask_bool, -1e4).softmax(dim=1)
        attended = (h * attention.unsqueeze(-1)).sum(dim=1)
        mean = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        maximum = h.masked_fill(~mask_bool.unsqueeze(-1), -1e4).max(dim=1).values

        phase_log_probability = F.log_softmax(phase_logits.float(), dim=-1)


        phase_scale = 0.5 + self.phase_evidence_scale.sigmoid()
        phase_weights, phase_contexts = [], []
        for phase_index, scorer in enumerate(self.phase_attentions):
            score = scorer(h).squeeze(-1) + phase_scale * phase_log_probability[:, :, phase_index]
            weight = score.masked_fill(~mask_bool, -1e4).softmax(dim=1)
            phase_weights.append(weight)
            phase_contexts.append((h * weight.unsqueeze(-1).to(h.dtype)).sum(dim=1))
        movement_membership = (
            phase_log_probability[:, :, 1].exp() + phase_log_probability[:, :, 3].exp()
        ) * mask_bool.to(torch.float32)
        movement_weight = movement_membership / movement_membership.sum(dim=1, keepdim=True).clamp_min(1e-6)
        movement_context = (h.float() * movement_weight.unsqueeze(-1)).sum(dim=1).to(h.dtype)


        phase_probability = phase_log_probability.exp() * mask_bool.unsqueeze(-1).to(torch.float32)
        valid_count = mask_bool.sum(dim=1, keepdim=True).clamp_min(1).to(torch.float32)
        phase_mass = phase_probability.sum(dim=1) / valid_count
        phase_total = phase_probability.sum(dim=1).clamp_min(1e-6)
        temporal_position = position.float().unsqueeze(-1)
        phase_centre = (phase_probability * temporal_position).sum(dim=1) / phase_total
        phase_spread = torch.sqrt(
            (phase_probability * (temporal_position - phase_centre.unsqueeze(1)).square()).sum(dim=1)
            / phase_total + 1e-6
        )
        phase_statistics = torch.cat([phase_mass, phase_centre, phase_spread], dim=1).to(h.dtype)

        at_target_weight = phase_weights[0]
        gesture_weight = phase_weights[2]
        dynamic_index = torch.tensor(MOTION_DYNAMIC_FEATURES, device=x.device)
        motion_dynamic = x.index_select(2, dynamic_index)
        dynamic_rms = torch.sqrt(
            (motion_dynamic.square() * gesture_weight.unsqueeze(-1)).sum(dim=1) + 1e-6
        )
        previous_dynamic = torch.cat([motion_dynamic[:, :1], motion_dynamic[:, :-1]], dim=1)
        previous_frame_valid = torch.cat([
            torch.zeros_like(mask_bool[:, :1]), mask_bool[:, :-1],
        ], dim=1)
        reversal = torch.sigmoid(-3.0 * motion_dynamic * previous_dynamic)
        reversal = reversal * (mask_bool & previous_frame_valid).unsqueeze(-1).to(reversal.dtype)
        reversal_rate = (reversal * gesture_weight.unsqueeze(-1)).sum(dim=1)
        gesture_dynamics = torch.cat([dynamic_rms, reversal_rate], dim=1).to(h.dtype)
        region_parts = [
            phase_contexts[0], movement_context,
            self._weighted_pool(imu, at_target_weight), demographic,
        ]
        action_parts = [
            phase_contexts[2], self._weighted_pool(imu, gesture_weight),
            gesture_dynamics, demographic,
        ]
        if self.has_full_sensors:
            region_parts.extend([
                self._weighted_pool(thm, at_target_weight), self._weighted_pool(tof, at_target_weight),
            ])
            action_parts.extend([
                self._weighted_pool(thm, gesture_weight), self._weighted_pool(tof, gesture_weight),
            ])
        region_embedding = self.region_encoder(torch.cat(region_parts, dim=1))
        action_embedding = self.action_encoder(torch.cat(action_parts, dim=1))
        region_logits = self.region_head(region_embedding)
        action_logits = self.action_head(action_embedding)

        representation = self.representation(torch.cat([
            attended, mean, maximum, *phase_contexts,
            region_embedding, action_embedding, demographic, phase_statistics,
        ], dim=1))
        orientation_logits = self.orientation_head(torch.cat([representation, phase_token_summary], dim=1))
        target_identity = self.target_identity_decoder(
            phase_tokens, representation, demographic,
        )
        fine_embedding = F.normalize(
            self.fine_identity_projection(representation).float(), dim=1,
        ).to(representation.dtype)
        fine_prototypes = F.normalize(self.fine_identity_prototypes.float(), dim=1).to(representation.dtype)
        fine_scale = self.fine_identity_scale.exp().clamp(1.0, 30.0).to(representation.dtype)
        fine_target_identity = fine_scale * (fine_embedding @ fine_prototypes.transpose(0, 1))
        non_target_identity = self.non_target_identity_head(representation)
        main_logits = _hierarchical_main_logits(
            self.main_gate_head(representation).squeeze(1), target_identity,
        )
        fine_logits = _hierarchical_fine_logits(
            self.fine_gate_head(representation).squeeze(1),
            fine_target_identity, non_target_identity,
        )
        outputs = (main_logits, fine_logits, orientation_logits, phase_logits)


        joint_orientation = F.softmax(orientation_logits.float(), dim=1).detach().to(representation.dtype)
        joint_features = torch.cat([representation, phase_token_summary, joint_orientation], dim=1)
        joint_logits = self.joint_head(joint_features) if self.joint_head is not None else None
        if return_aux:
            auxiliary = {
                "joint": joint_logits,
                "region": region_logits,
                "action": action_logits,
                "identity": target_identity,
            }
            return (*outputs, auxiliary)
        if return_joint:
            return (*outputs, joint_logits)
        return outputs


def build_model(spec: dict[str, int], architecture: dict | None = None) -> HierarchicalPhaseQuerySensorNetwork:
    """Single construction path shared by training and both inference adapters."""
    return HierarchicalPhaseQuerySensorNetwork(spec, architecture_config(architecture))


def _main_weight(decoder: dict | None) -> float:
    decoder = decoder or DEFAULT_DECODER
    return float(decoder.get("main_weight", DEFAULT_DECODER["main_weight"]))


@torch.no_grad()
def predict_probabilities(model, x, mask, static, batch_size: int,
                          device: torch.device, include_joint: bool = False):

    model.eval()
    main_output, fine_output = [], []
    joint_output = []
    for start in range(0, len(x), batch_size):
        end = min(start + batch_size, len(x))
        outputs = model(
            torch.from_numpy(x[start:end]).to(device), torch.from_numpy(mask[start:end]).to(device),
            torch.from_numpy(static[start:end]).to(device),
            return_joint=include_joint,
        )
        main, fine, _orientation, _behavior = outputs[:4]
        main_output.append(main.softmax(dim=1).cpu().numpy())
        fine_output.append(fine.softmax(dim=1).cpu().numpy())
        if include_joint:
            if outputs[4] is None:
                raise ValueError("Joint probabilities requested from a model without a joint head")
            joint_output.append(outputs[4].softmax(dim=1).cpu().numpy())
    result = (np.concatenate(main_output), np.concatenate(fine_output))
    if include_joint:
        return (*result, np.concatenate(joint_output))
    return result


def probabilities_to_components(main: np.ndarray, fine: np.ndarray,
                                decoder: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    main_weight = _main_weight(decoder)
    fine_9 = np.concatenate([fine[:, :8], fine[:, 8:].sum(axis=1, keepdims=True)], axis=1)
    combined = main_weight * main + (1.0 - main_weight) * fine_9
    target = 1.0 - combined[:, 8]
    conditional = combined[:, :8] / np.clip(combined[:, :8].sum(axis=1, keepdims=True), 1e-6, None)
    return target.astype("float32"), conditional.astype("float32")


def components_to_gesture_probabilities(
    target: np.ndarray, conditional: np.ndarray,
) -> np.ndarray:

    target = np.asarray(target, dtype="float64").reshape(-1)
    conditional = np.asarray(conditional, dtype="float64")
    result = np.concatenate([
        target[:, None] * conditional, (1.0 - target)[:, None],
    ], axis=1)
    return (result / np.clip(result.sum(axis=1, keepdims=True), 1e-12, None)).astype("float32")


def joint_gesture_indices(combinations) -> np.ndarray:

    indices = []
    for combination in combinations:
        gesture = str(combination[0])
        indices.append(TARGET.index(gesture) if gesture in TARGET else len(TARGET))
    return np.asarray(indices, dtype="int64")


def joint_probabilities_to_gesture(joint: np.ndarray, combinations) -> np.ndarray:
    """Marginalize composite probabilities into the scored nine gestures."""
    joint = np.asarray(joint, dtype="float64")
    mapping = joint_gesture_indices(combinations)
    result = np.zeros((len(joint), len(CLASSES)), dtype="float64")
    for joint_index, gesture_index in enumerate(mapping):
        result[:, gesture_index] += joint[:, joint_index]
    return (result / np.clip(result.sum(axis=1, keepdims=True), 1e-12, None)).astype("float32")


def fuse_joint_probabilities(
    joint: np.ndarray, gesture: np.ndarray, combinations, joint_log_weight: float = 0.75,
) -> np.ndarray:

    joint = np.asarray(joint, dtype="float64")
    gesture = np.asarray(gesture, dtype="float64")
    mapping = joint_gesture_indices(combinations)
    weight = float(joint_log_weight)
    if not np.isfinite(weight) or not 0.0 <= weight <= 1.0:
        raise ValueError("joint_log_weight must be finite and between zero and one")
    if joint.ndim != 2 or joint.shape[1] != len(mapping):
        raise ValueError("joint probability width does not match the saved combinations")
    if gesture.ndim != 2 or gesture.shape != (len(joint), len(CLASSES)):
        raise ValueError(f"gesture must have shape [sequences, {len(CLASSES)}]")
    log_score = weight * np.log(np.clip(joint, 1e-12, 1.0))
    log_score += (1.0 - weight) * np.log(np.clip(gesture[:, mapping], 1e-12, 1.0))
    log_score -= log_score.max(axis=1, keepdims=True)
    fused = np.exp(log_score)
    return (fused / np.clip(fused.sum(axis=1, keepdims=True), 1e-12, None)).astype("float32")


def unique_assignment(probabilities: np.ndarray) -> np.ndarray:

    probabilities = np.asarray(probabilities, dtype="float64")
    rows, columns = probabilities.shape
    if rows == 0:
        return np.empty(0, dtype="int64")
    if rows > columns:
        raise ValueError(f"Cannot assign {rows} observations to only {columns} unique labels")
    cost = -np.log(np.clip(probabilities, 1e-12, 1.0))
    assigned_rows, assigned_columns = linear_sum_assignment(cost)
    assignment = np.full(rows, -1, dtype="int64")
    assignment[assigned_rows] = assigned_columns
    if (assignment < 0).any():
        raise RuntimeError("Unique assignment failed to assign every observation")
    return assignment


def online_unique_gesture_predictions(
    joint_probabilities: np.ndarray,
    subjects: np.ndarray,
    combinations,
    order: np.ndarray | None = None,
) -> np.ndarray:

    joint_probabilities = np.asarray(joint_probabilities, dtype="float32")
    subjects = np.asarray(subjects).astype(str)
    if joint_probabilities.ndim != 2:
        raise ValueError("joint_probabilities must have shape [sequences, joint classes]")
    if len(joint_probabilities) != len(subjects):
        raise ValueError("joint_probabilities and subjects must contain the same number of rows")
    if joint_probabilities.shape[1] != len(combinations):
        raise ValueError("Joint probability width does not match the saved combinations")
    if order is None:
        order = np.arange(len(subjects), dtype="int64")
    else:
        order = np.asarray(order, dtype="int64")
    if len(order) != len(subjects) or not np.array_equal(np.sort(order), np.arange(len(subjects))):
        raise ValueError("order must be a permutation of all sequence rows")

    mapping = joint_gesture_indices(combinations)
    histories: dict[str, list[np.ndarray]] = {}
    prediction = np.full(len(subjects), -1, dtype="int64")
    for row in order:
        subject = subjects[row]
        history = histories.setdefault(subject, [])
        history.append(joint_probabilities[row])
        if len(history) <= len(combinations):
            assigned_joint = int(unique_assignment(np.stack(history, axis=0))[-1])
        else:


            assigned_joint = int(np.argmax(joint_probabilities[row]))
        prediction[row] = mapping[assigned_joint]
    return prediction


def _mean_metric(results: list[dict[str, float]]) -> dict[str, float]:
    if not results:
        raise ValueError("At least one metric result is required")
    return {
        key: float(np.mean([result[key] for result in results]))
        for key in ("binary_f1", "macro_f1", "score")
    }


def evaluate_random_order_assignment(
    y: np.ndarray,
    joint_probabilities: np.ndarray,
    subjects: np.ndarray,
    combinations,
) -> tuple[dict[str, float], list[float], list[np.ndarray]]:

    results, predictions = [], []
    for seed in JOINT_ORDER_SEEDS:
        order = np.random.default_rng(seed).permutation(len(subjects))
        prediction = online_unique_gesture_predictions(
            joint_probabilities, subjects, combinations, order,
        )
        predictions.append(prediction)
        results.append(metric(y, prediction))
    return _mean_metric(results), [float(result["score"]) for result in results], predictions


def tune_joint_decoder(
    y: np.ndarray,
    standard_gesture: np.ndarray,
    joint: np.ndarray,
    subjects: np.ndarray,
    combinations,
    fallback_prediction: np.ndarray,
    order: np.ndarray | None = None,
) -> tuple[dict[str, float | bool], dict[str, float], np.ndarray]:
    """Choose between the base decoder and robust subject-level assignment."""
    fallback_prediction = np.asarray(fallback_prediction, dtype="int64").copy()
    fallback_result = metric(y, fallback_prediction)
    best_assignment_weight = 0.75
    best_assignment_prediction = fallback_prediction
    best_assignment_result = fallback_result


    for joint_log_weight in (0.35, 0.50, 0.65, 0.80, 0.95):
        fused = fuse_joint_probabilities(
            joint, standard_gesture, combinations, joint_log_weight,
        )
        random_mean, random_scores, _random_predictions = evaluate_random_order_assignment(
            y, fused, subjects, combinations,
        )


        if (
            random_mean["score"] > best_assignment_result["score"]
            and min(random_scores) >= fallback_result["score"] - 0.005
        ):
            best_assignment_weight = float(joint_log_weight)
            best_assignment_result = random_mean
            best_assignment_prediction = online_unique_gesture_predictions(
                fused, subjects, combinations, order,
            )

    use_assignment = best_assignment_result["score"] > fallback_result["score"]
    config: dict[str, float | bool] = {
        "joint_log_weight": best_assignment_weight,
        "online_unique_assignment": bool(use_assignment),
    }
    if use_assignment:
        return config, best_assignment_result, best_assignment_prediction
    return config, fallback_result, fallback_prediction


def decode(target_probability: np.ndarray, conditional: np.ndarray, threshold: float) -> np.ndarray:
    choice = conditional.argmax(axis=1)
    return np.where(target_probability >= float(threshold), choice, 8).astype("int64")


def tune_threshold(y: np.ndarray, target_probability: np.ndarray, conditional: np.ndarray) -> tuple[float, dict[str, float]]:
    best_threshold, best_result = 0.5, metric(y, decode(target_probability, conditional, 0.5))
    for threshold in np.linspace(0.25, 0.75, 101):
        result = metric(y, decode(target_probability, conditional, float(threshold)))
        if result["score"] > best_result["score"]:
            best_threshold, best_result = float(threshold), result
    return best_threshold, best_result


def tune_decoder(
    y: np.ndarray, main: np.ndarray, fine: np.ndarray,
) -> tuple[dict[str, float], dict[str, float]]:

    best_decoder: dict[str, float] = dict(DEFAULT_DECODER)
    best_threshold, best_result = 0.5, {"score": -1.0}
    for main_weight in (0.20, 0.35, 0.50, 0.65, 0.80):
        decoder = {"main_weight": main_weight}
        target, conditional = probabilities_to_components(main, fine, decoder)
        threshold, result = tune_threshold(y, target, conditional)
        if result["score"] > best_result["score"]:
            best_decoder, best_threshold, best_result = decoder, threshold, result

    target, conditional = probabilities_to_components(main, fine, best_decoder)
    best_decoder = {
        "main_weight": float(best_decoder["main_weight"]),
        "threshold": float(best_threshold),
    }
    return best_decoder, metric(y, decode(target, conditional, best_threshold))


def _weights(labels: np.ndarray, classes: int, device: torch.device) -> torch.Tensor:
    counts = np.bincount(labels, minlength=classes).clip(1)
    return torch.tensor(len(labels) / (classes * counts), dtype=torch.float32, device=device)


def _fine_weights(labels: np.ndarray, device: torch.device) -> torch.Tensor:

    counts = np.bincount(labels, minlength=len(FINE_CLASSES)).clip(1)
    weights = np.empty(len(FINE_CLASSES), dtype="float32")
    weights[:8] = len(labels) / (9.0 * counts[:8])
    weights[8:] = len(labels) / (9.0 * counts[8:].sum())
    return torch.from_numpy(weights).to(device)


def _phase_weights(labels: np.ndarray, device: torch.device) -> torch.Tensor:
    """Gently balance the four phase classes over actual (unpadded) frames."""
    valid = labels[labels != PHASE_IGNORE_INDEX]
    if valid.size == 0:
        raise ValueError("No valid phase labels found in this training fold")
    counts = np.bincount(valid, minlength=len(BEHAVIORS)).astype("float32")
    weights = np.sqrt(len(valid) / np.maximum(counts, 1.0))
    weights = np.clip(weights / weights.mean(), 0.5, 2.5).astype("float32")
    return torch.from_numpy(weights).to(device)


def _phase_cross_entropy(loss: nn.Module, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Cross entropy for [batch, time, phase] logits with ignored padding."""
    return loss(logits.transpose(1, 2).contiguous(), labels)


def _drop_rotation_features(
    x: torch.Tensor, mask: torch.Tensor, probability: float, baseline: torch.Tensor,
) -> torch.Tensor:

    if probability <= 0.0:
        return x
    selected_sequences = torch.rand(len(x), device=x.device) < probability
    if not selected_sequences.any():
        return x
    indices = torch.tensor(ROTATION_DERIVED_FEATURES, device=x.device)
    current = x.index_select(2, indices)
    replace = baseline.view(1, 1, -1).expand_as(current)
    select = selected_sequences[:, None, None] & mask[:, :, None]
    x[:, :, indices] = torch.where(select, replace, current)
    return x


def _drop_auxiliary_sensors(
    x: torch.Tensor,
    mask: torch.Tensor,
    spec: dict[str, int],
    sensor_probability: float,
    missing_baseline: torch.Tensor,
) -> torch.Tensor:
    """Simulate individual thermal/ToF sensor loss with the real missing encoding."""
    if not spec["thm"] or sensor_probability <= 0.0:
        return x
    sensors = spec["thm"] // 2
    selected = torch.rand(len(x), sensors, device=x.device) < sensor_probability
    if not selected.any():
        return x

    thermal_start = spec["imu"]
    value_start = thermal_start + spec["thm"]
    no_return_start = value_start + spec["tof_value"]
    missing_start = no_return_start + spec["tof_no_return"]
    summary_start = missing_start + spec["tof_missing"]
    pixels_per_sensor = spec["tof_value"] // sensors
    summaries_per_sensor = spec["tof_summary"] // sensors
    for sensor in range(sensors):
        channels = [thermal_start + sensor, thermal_start + sensors + sensor]
        channels.extend(range(
            value_start + sensor * pixels_per_sensor,
            value_start + (sensor + 1) * pixels_per_sensor,
        ))
        channels.extend(range(
            no_return_start + sensor * pixels_per_sensor,
            no_return_start + (sensor + 1) * pixels_per_sensor,
        ))
        channels.extend(range(
            missing_start + sensor * pixels_per_sensor,
            missing_start + (sensor + 1) * pixels_per_sensor,
        ))
        channels.extend(range(
            summary_start + sensor * summaries_per_sensor,
            summary_start + (sensor + 1) * summaries_per_sensor,
        ))
        index = torch.tensor(channels, dtype=torch.long, device=x.device)
        current = x.index_select(2, index)
        replacement = missing_baseline.index_select(0, index).view(1, 1, -1).expand_as(current)
        choose = selected[:, sensor, None, None] & mask[:, :, None]
        x[:, :, index] = torch.where(choose, replacement, current)
    return x


@torch.no_grad()
def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.995) -> None:
    """Update after a successful optimizer step, using the caller's warmup decay."""
    for ema_value, value in zip(ema_model.parameters(), model.parameters()):
        ema_value.mul_(decay).add_(value.detach(), alpha=1.0 - decay)
    for ema_value, value in zip(ema_model.buffers(), model.buffers()):
        ema_value.copy_(value)


def train_fold(data: Data, train_indices: np.ndarray, valid_indices: np.ndarray, epochs: int, batch_size: int,
               seed: int, device: torch.device, patience: int, phase_loss_weight: float,
               rotation_dropout_prob: float, joint_loss_weight: float, architecture: dict) -> tuple[
                   dict, np.ndarray, np.ndarray, np.ndarray | None, dict[str, float]
               ]:
    np.random.seed(seed)
    torch.manual_seed(seed)
    scaler = scalers(data, train_indices)
    loader = DataLoader(
        SequenceDataset(
            data.x, data.mask, data.static, data.y, data.fine_y, data.orientation_y, data.behavior_y, data.joint_y,
            scaler, train_indices,
        ),
        batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=device.type == "cuda",
    )
    if joint_loss_weight > 0 and (data.joint_y is None or data.joint_classes <= 0):
        raise ValueError("Joint auxiliary loss requested but joint labels are unavailable")
    model = build_model(data.spec, architecture).to(device)
    ema_model = copy.deepcopy(model).eval()
    for parameter in ema_model.parameters():
        parameter.requires_grad_(False)
    main_loss = nn.CrossEntropyLoss(weight=_weights(data.y[train_indices], 9, device))
    fine_loss = nn.CrossEntropyLoss(weight=_fine_weights(data.fine_y[train_indices], device))
    orientation_loss = nn.CrossEntropyLoss(weight=_weights(data.orientation_y[train_indices], len(ORIENTATIONS), device))
    joint_loss = (
        nn.CrossEntropyLoss(weight=_weights(data.joint_y[train_indices], data.joint_classes, device))
        if joint_loss_weight > 0 else None
    )
    behavior_loss = nn.CrossEntropyLoss(
        weight=_phase_weights(data.behavior_y[train_indices], device), ignore_index=PHASE_IGNORE_INDEX,
    )
    class_to_region = np.asarray(CLASS_TO_REGION, dtype="int64")
    class_to_action = np.asarray(CLASS_TO_ACTION, dtype="int64")
    train_target = data.y[train_indices] < 8
    train_identity = data.y[train_indices][train_target]
    identity_loss = nn.CrossEntropyLoss(
        weight=_weights(train_identity, len(TARGET), device), label_smoothing=0.03,
    )
    train_region = class_to_region[data.y[train_indices][train_target]]
    train_action = class_to_action[data.y[train_indices][train_target]]
    region_loss = nn.CrossEntropyLoss(weight=_weights(train_region, len(REGIONS), device))
    action_loss = nn.CrossEntropyLoss(weight=_weights(train_action, len(ACTIONS), device))
    region_lookup = torch.tensor(CLASS_TO_REGION, dtype=torch.long, device=device)
    action_lookup = torch.tensor(CLASS_TO_ACTION, dtype=torch.long, device=device)
    rotation_baseline = torch.from_numpy(
        (-scaler["mean"][list(ROTATION_DERIVED_FEATURES)] / scaler["std"][list(ROTATION_DERIVED_FEATURES)]).astype("float32")
    ).to(device)
    auxiliary_missing_baseline = None
    if data.spec["thm"]:
        auxiliary_missing_baseline = torch.from_numpy(
            ((missing_full_raw(data.spec) - scaler["mean"]) / scaler["std"]).astype("float32")
        ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-4)
    warmup_epochs = min(6, max(1, epochs // 8))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda epoch: (epoch + 1) / warmup_epochs if epoch < warmup_epochs else 0.05 + 0.95 * 0.5 * (
            1.0 + math.cos(math.pi * (epoch - warmup_epochs) / max(1, epochs - warmup_epochs))
        ),
    )
    use_amp = device.type == "cuda"
    try:
        gradient_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):
        gradient_scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_score, best_state, best_main, best_fine, best_joint, wait = (
        -1.0, None, None, None, None, 0
    )
    best_epoch, best_selection_threshold, ema_updates = 0, 0.5, 0
    valid_x, valid_mask, valid_static = scale_subset(data, valid_indices, scaler)
    for epoch in range(1, epochs + 1):
        model.train()
        last_phase_loss = None
        for bx, bm, bs, by, bfine, borientation, bphase, bjoint in loader:
            bx, bm, bs = bx.to(device), bm.to(device), bs.to(device)
            by, bfine, borientation, bphase, bjoint = (
                by.to(device), bfine.to(device), borientation.to(device), bphase.to(device), bjoint.to(device)
            )


            bx = bx.clone()


            continuous_index = torch.tensor(CONTINUOUS_MOTION_FEATURES, device=device)
            continuous = bx.index_select(2, continuous_index)
            continuous = continuous + 0.010 * torch.randn_like(continuous) * bm.unsqueeze(-1)
            bx[:, :, continuous_index] = continuous
            bx = _drop_rotation_features(bx, bm, rotation_dropout_prob, rotation_baseline)
            if auxiliary_missing_baseline is not None:
                bx = _drop_auxiliary_sensors(
                    bx, bm, data.spec, architecture["aux_sensor_dropout"], auxiliary_missing_baseline,
                )
            bx[~bm] = 0.0
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                main, fine, orientation, phase_logits, auxiliary = model(
                    bx, bm, bs, return_aux=True,
                )
                joint_logits = auxiliary["joint"]
                target_rows = by < 8
                loss = main_loss(main, by)
                loss = loss + 0.25 * fine_loss(fine, bfine)
                loss = loss + 0.12 * orientation_loss(orientation, borientation)
                if joint_loss is not None:
                    loss = loss + joint_loss_weight * joint_loss(joint_logits, bjoint)
                if target_rows.any():
                    identity_target = by[target_rows]
                    loss = loss + architecture["identity_loss_weight"] * identity_loss(
                        auxiliary["identity"][target_rows], identity_target,
                    )
                    region_target = region_lookup[by[target_rows]]
                    action_target = action_lookup[by[target_rows]]
                    loss = loss + architecture["region_loss_weight"] * region_loss(
                        auxiliary["region"][target_rows], region_target,
                    )
                    loss = loss + architecture["action_loss_weight"] * action_loss(
                        auxiliary["action"][target_rows], action_target,
                    )
                if phase_loss_weight > 0:
                    raw_phase_loss = _phase_cross_entropy(behavior_loss, phase_logits, bphase)
                    loss = loss + phase_loss_weight * raw_phase_loss
                    last_phase_loss = raw_phase_loss.detach()
            optimizer.zero_grad(set_to_none=True)
            gradient_scaler.scale(loss).backward()
            gradient_scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale_before = gradient_scaler.get_scale()
            gradient_scaler.step(optimizer)
            gradient_scaler.update()


            step_succeeded = not use_amp or gradient_scaler.get_scale() >= scale_before
            if step_succeeded:
                ema_updates += 1
                ema_decay = min(0.995, (1.0 + ema_updates) / (10.0 + ema_updates))
                _update_ema(ema_model, model, ema_decay)
        scheduler.step()

        validation_probabilities = predict_probabilities(
            ema_model, valid_x, valid_mask, valid_static, batch_size, device,
            include_joint=joint_loss is not None,
        )
        main_probability, fine_probability = validation_probabilities[:2]
        joint_probability = validation_probabilities[2] if joint_loss is not None else None
        target, conditional = probabilities_to_components(main_probability, fine_probability)


        fixed_result = metric(data.y[valid_indices], decode(target, conditional, 0.5))
        selection_threshold, selection_result = tune_threshold(
            data.y[valid_indices], target, conditional,
        )
        identity_macro = target_identity_macro(data.y[valid_indices], conditional)
        joint_identity_macro = identity_macro
        joint_composite_accuracy = 0.0
        if joint_probability is not None and data.joint_y is not None:
            joint_composite_accuracy = float(np.mean(
                joint_probability.argmax(axis=1) == data.joint_y[valid_indices]
            ))
        if joint_probability is not None and data.joint_combinations is not None:
            joint_gesture = joint_probabilities_to_gesture(joint_probability, data.joint_combinations)
            joint_conditional = joint_gesture[:, :len(TARGET)]
            joint_conditional = joint_conditional / np.clip(
                joint_conditional.sum(axis=1, keepdims=True), 1e-6, None,
            )
            joint_identity_macro = target_identity_macro(data.y[valid_indices], joint_conditional)
        if joint_probability is not None:
            checkpoint_score = (
                0.58 * selection_result["score"]
                + 0.20 * identity_macro
                + 0.17 * joint_identity_macro
                + 0.05 * joint_composite_accuracy
            )
        else:
            checkpoint_score = 0.65 * selection_result["score"] + 0.35 * identity_macro
        if checkpoint_score > best_score:
            best_score, best_main, best_fine, best_joint, wait = (
                checkpoint_score, main_probability, fine_probability,
                joint_probability, 0,
            )
            best_epoch = epoch
            best_selection_threshold = selection_threshold
            best_state = {key: value.detach().cpu().clone() for key, value in ema_model.state_dict().items()}
        else:
            wait += 1
        if epoch == 1 or epoch % 5 == 0:
            phase_note = "" if last_phase_loss is None else f", phase_loss={last_phase_loss.item():.4f}"
            print(
                f"  epoch {epoch}: fixed={fixed_result}, "
                f"selected={selection_result}, identity_macro={identity_macro:.4f}, "
                f"joint_identity={joint_identity_macro:.4f}, "
                f"joint_accuracy={joint_composite_accuracy:.4f}, "
                f"checkpoint={checkpoint_score:.4f}, threshold={selection_threshold:.3f}{phase_note}"
            )
        if wait >= patience:
            break
    best_target, best_conditional = probabilities_to_components(best_main, best_fine)
    return (
        {
            "state": best_state, "scalers": scaler, "best_epoch": int(best_epoch),
            "selection_threshold": float(best_selection_threshold),
        },
        best_main, best_fine, best_joint,
        metric(data.y[valid_indices], decode(best_target, best_conditional, 0.5)),
    )


def _json_float_dict(values: dict[str, float]) -> dict[str, float]:
    return {key: float(value) for key, value in values.items()}


def _write_oof_diagnostics(
    output_dir: Path,
    data: Data,
    indices: np.ndarray,
    main: np.ndarray,
    fine: np.ndarray,
    joint: np.ndarray | None,
    decoder: dict,
    calibrated_result: dict[str, float],
    joint_decoder: dict | None,
    joint_result: dict[str, float] | None,
    fold_reports: list[dict],
) -> None:

    selected_y = data.y[indices]
    raw_target, raw_conditional = probabilities_to_components(main, fine)
    calibrated_target, calibrated_conditional = probabilities_to_components(main, fine, decoder)
    calibrated_gesture = components_to_gesture_probabilities(
        calibrated_target, calibrated_conditional,
    )
    raw_prediction = decode(raw_target, raw_conditional, 0.5)
    calibrated_prediction = decode(calibrated_target, calibrated_conditional, decoder["threshold"])
    raw_result = metric(selected_y, raw_prediction)
    final_prediction = calibrated_prediction
    final_target_probability = calibrated_target
    joint_report = None
    joint_constrained_prediction = None
    if joint is not None:
        if data.joint_combinations is None or joint_decoder is None:
            raise ValueError("Joint OOF probabilities require combinations and a joint decoder")
        assignment_fused_joint = fuse_joint_probabilities(
            joint, calibrated_gesture, data.joint_combinations,
            float(joint_decoder["joint_log_weight"]),
        )
        gateway_order = np.argsort(data.sequence_ids[indices].astype(str), kind="stable")
        joint_constrained_prediction = online_unique_gesture_predictions(
            assignment_fused_joint, data.subjects[indices], data.joint_combinations, gateway_order,
        )
        random_mean, randomized_scores, _randomized_predictions = evaluate_random_order_assignment(
            selected_y, assignment_fused_joint, data.subjects[indices], data.joint_combinations,
        )
        canonical_constrained_result = metric(selected_y, joint_constrained_prediction)
        if bool(joint_decoder.get("online_unique_assignment", False)):
            selected_joint_result = random_mean
            final_prediction = joint_constrained_prediction
        else:
            selected_joint_result = metric(selected_y, calibrated_prediction)
        if joint_result is not None and abs(selected_joint_result["score"] - joint_result["score"]) > 1e-8:
            raise RuntimeError("Saved joint OOF result does not match recomputed submission predictions")
        joint_report = {
            "decoder": joint_decoder,
            "canonical_order_constrained": _json_float_dict(canonical_constrained_result),
            "random_order_constrained_mean": _json_float_dict(random_mean),
            "random_order_score_mean": float(random_mean["score"]),
            "random_order_score_std": float(np.std(randomized_scores)),
            "random_order_score_min": float(np.min(randomized_scores)),
            "random_order_scores": [float(value) for value in randomized_scores],
        }

    per_class = f1_score(
        selected_y, final_prediction, labels=np.arange(len(CLASSES)), average=None, zero_division=0,
    )
    report = {
        "raw_0_5": _json_float_dict(raw_result),
        "calibrated": _json_float_dict(calibrated_result),
        "selected_decoder_score": _json_float_dict(
            joint_result if joint_result is not None else calibrated_result
        ),
        "submission_score": _json_float_dict(metric(selected_y, final_prediction)),
        "decoder": decoder,
        "joint_constraint": joint_report,
        "classes": CLASSES,
        "per_class_f1": {name: float(value) for name, value in zip(CLASSES, per_class)},
        "confusion_matrix": confusion_matrix(
            selected_y, final_prediction, labels=np.arange(len(CLASSES))
        ).tolist(),
        "folds": fold_reports,
        "n_sequences": int(len(indices)),
        "n_subjects": int(len(np.unique(data.subjects[indices]))),
    }
    oof_stem = f"{MODEL_ARTIFACT_PREFIX}_{data.sensor_mode}_oof"
    (output_dir / f"{oof_stem}_report.json").write_text(json.dumps(report, indent=2))
    probability_payload = {
        "sequence_ids": data.sequence_ids[indices].astype("U"),
        "subjects": data.subjects[indices].astype("U"),
        "y": selected_y,
        "main": main,
        "fine": fine,
        "raw_prediction": raw_prediction,
        "calibrated_prediction": calibrated_prediction,
        "submission_prediction": final_prediction,
    }
    if joint is not None:
        probability_payload["joint"] = joint
        probability_payload["joint_constrained_prediction"] = joint_constrained_prediction
    np.savez_compressed(
        output_dir / f"{oof_stem}_probabilities.npz", **probability_payload,
    )
    prediction_table = {
        "sequence_id": data.sequence_ids[indices],
        "subject": data.subjects[indices],
        "true_class": [CLASSES[value] for value in selected_y],
        "raw_prediction": [CLASSES[value] for value in raw_prediction],
        "calibrated_prediction": [CLASSES[value] for value in calibrated_prediction],
        "submission_prediction": [CLASSES[value] for value in final_prediction],
        "target_probability": final_target_probability,
        "correct": final_prediction == selected_y,
    }
    pd.DataFrame(prediction_table).to_csv(
        output_dir / f"{oof_stem}_predictions.csv", index=False,
    )


def train(data: Data, output_dir: Path, folds: int, epochs: int, batch_size: int, seed: int, quick: bool,
          patience: int, phase_loss_weight: float,
          rotation_dropout_prob: float, joint_loss_weight: float) -> None:
    indices = np.arange(len(data.y))
    if quick:
        subjects = np.unique(data.subjects)
        rng = np.random.default_rng(seed); rng.shuffle(subjects)
        indices = indices[np.isin(data.subjects, subjects[:20])]
        folds, epochs, patience = 2, min(epochs, 3), min(patience, 3)
        print(f"Quick mode: {len(np.unique(data.subjects[indices]))} subjects, {epochs} epochs")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":


        torch.backends.cudnn.benchmark = True
    architecture = architecture_config(
        joint_classes=data.joint_classes if joint_loss_weight > 0 else 0,
    )
    print(
        f"Device: {device}; mode: {data.sensor_mode}; cache: {CACHE_VERSION}; "
        f"sequences: {len(indices)}; subjects: {len(np.unique(data.subjects[indices]))}; "
        f"features: {sum(data.spec.values())}; "
        f"encoder: simplified hierarchical phase-query hybrid; "
        f"rotation dropout: {rotation_dropout_prob:.2f}; "
        f"primary joint task: {architecture['joint_classes']} classes"
    )
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof_main = np.zeros((len(data.y), 9), dtype="float32")
    oof_fine = np.zeros((len(data.y), len(FINE_CLASSES)), dtype="float32")
    oof_joint = (
        np.zeros((len(data.y), data.joint_classes), dtype="float32")
        if joint_loss_weight > 0 else None
    )
    models, fold_reports = [], []
    for fold, (train_pos, valid_pos) in enumerate(splitter.split(indices, data.y[indices], data.subjects[indices]), 1):
        train_indices, valid_indices = indices[train_pos], indices[valid_pos]
        print(f"Fold {fold}/{folds}: {len(train_indices)} train, {len(valid_indices)} validation")
        saved, main_probability, fine_probability, joint_probability, result = train_fold(
            data, train_indices, valid_indices, epochs, batch_size, seed + fold, device, patience,
            phase_loss_weight, rotation_dropout_prob, joint_loss_weight, architecture,
        )
        models.append(saved)
        oof_main[valid_indices] = main_probability
        oof_fine[valid_indices] = fine_probability
        if oof_joint is not None:
            if joint_probability is None:
                raise RuntimeError("Joint training was enabled but a fold returned no joint probabilities")
            oof_joint[valid_indices] = joint_probability
        joint_fold_result = None
        if joint_probability is not None and data.joint_combinations is not None:
            joint_fold_prediction = joint_probabilities_to_gesture(
                joint_probability, data.joint_combinations,
            ).argmax(axis=1)
            joint_fold_result = metric(data.y[valid_indices], joint_fold_prediction)
        fold_reports.append(
            {
                "fold": int(fold),
                "n_train": int(len(train_indices)),
                "n_validation": int(len(valid_indices)),
                "n_validation_subjects": int(len(np.unique(data.subjects[valid_indices]))),
                "best_epoch": int(saved["best_epoch"]),
                "selection_threshold": float(saved["selection_threshold"]),
                "raw_0_5": _json_float_dict(result),
                "joint_head": (
                    _json_float_dict(joint_fold_result) if joint_fold_result is not None else None
                ),
            }
        )
        print(f"Fold {fold} best: {result}")
    decoder, result = tune_decoder(data.y[indices], oof_main[indices], oof_fine[indices])
    calibrated_target, calibrated_conditional = probabilities_to_components(
        oof_main[indices], oof_fine[indices], decoder,
    )
    calibrated_gesture = components_to_gesture_probabilities(
        calibrated_target, calibrated_conditional,
    )
    joint_decoder, joint_result = None, None
    bundle_result = result
    if oof_joint is not None:
        if data.joint_combinations is None:
            raise RuntimeError("Joint OOF predictions exist without saved joint combinations")
        gateway_order = np.argsort(data.sequence_ids[indices].astype(str), kind="stable")
        fallback_prediction = decode(
            calibrated_target, calibrated_conditional, decoder["threshold"],
        )
        joint_decoder, joint_result, _joint_prediction = tune_joint_decoder(
            data.y[indices], calibrated_gesture, oof_joint[indices], data.subjects[indices],
            data.joint_combinations, fallback_prediction, gateway_order,
        )
        bundle_result = joint_result
    print(f"OOF base (decoder={decoder}): {result}")
    if joint_result is not None:
        if joint_decoder["online_unique_assignment"]:
            joint_label = "random-order robust constrained"
        else:
            joint_label = "joint head rejected"
        print(f"OOF {joint_label} (decoder={joint_decoder}): {joint_result}")
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{MODEL_ARTIFACT_PREFIX}_{data.sensor_mode}_5fold.pt"
    bundle = {
        "format_version": BUNDLE_FORMAT_VERSION, "model_family": MODEL_FAMILY, "cache_version": CACHE_VERSION,
        "architecture": architecture | {
            "rotation_dropout_prob": float(rotation_dropout_prob),
            "joint_loss_weight": float(joint_loss_weight),
        },
        "sensor_mode": data.sensor_mode, "feature_spec": data.spec, "max_len": int(data.x.shape[1]),
        "joint_combinations": [list(values) for values in (data.joint_combinations or ())],
        "joint_decoder": joint_decoder,
        "decoder": decoder,
        "models": models, "score": bundle_result, "base_score": result,
    }
    torch.save(bundle, path)
    (output_dir / f"{MODEL_ARTIFACT_PREFIX}_{data.sensor_mode}_5fold.json").write_text(
        json.dumps(
            bundle["score"] | {
                "base_score": result, "decoder": decoder, "joint_decoder": joint_decoder,
            },
            indent=2,
        )
    )
    _write_oof_diagnostics(
        output_dir, data, indices, oof_main[indices], oof_fine[indices],
        oof_joint[indices] if oof_joint is not None else None,
        decoder, result, joint_decoder, joint_result, fold_reports,
    )
    print(f"Saved {path}")
    print(f"Saved OOF diagnostics in {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--sensor-mode", choices=["full", "imu"], default="full")
    parser.add_argument("--max-len", type=int, default=160)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument(
        "--phase-loss-weight", type=float, default=0.12,
        help="Weight for the frame-level four-phase auxiliary task (0 disables it).",
    )
    parser.add_argument(
        "--rotation-dropout-prob", type=float, default=0.05,
        help="Probability of synthetically hiding rotation-derived channels in a training sequence (0 disables it).",
    )
    parser.add_argument(
        "--joint-loss-weight", type=float, default=0.08,
        help=(
            "Weight for the primary 102-way (gesture, orientation, initial behavior) head. "
            "Keep it enabled for subject-level constrained inference; 0 disables that path."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--rebuild-cache", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not 0.0 <= args.rotation_dropout_prob <= 1.0:
        raise ValueError("--rotation-dropout-prob must be between 0 and 1")
    if args.joint_loss_weight < 0.0:
        raise ValueError("--joint-loss-weight must be non-negative")
    training_data = cache_train(args.data_dir, args.output_dir, args.max_len, args.rebuild_cache, args.sensor_mode)
    train(
        training_data, args.output_dir, args.folds, args.epochs, args.batch_size,
        args.seed, args.quick, args.patience, args.phase_loss_weight,
        args.rotation_dropout_prob, args.joint_loss_weight,
    )
