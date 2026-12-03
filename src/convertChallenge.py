"""Create pseudo-WFDB beat annotations for PhysioNet Challenge 2021 records.

The Challenge labels describe whole recordings, not individual beats. This
script therefore detects beat locations and labels them with a trained Holter
AAMI model. The resulting .atr files are pseudo-labels, not ground truth.
"""
import argparse
import json
import os
import sys

import numpy as np
import tensorflow as tf
import wfdb
from scipy.signal import resample_poly
from wfdb import processing

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CHALLENGE = os.path.abspath(os.path.join(
    HERE, "../../../../Dataset/physionet.org/files/challenge-2021/1.0.3/training"))
DEFAULT_MODEL = os.path.join(HERE, "model", "ecg_cnn.h5")
DEFAULT_CLASSES = os.path.join(HERE, "model", "classes.txt")
FS_TARGET, BEFORE, AFTER, WINDOW = 360, 90, 270, 360
EXPECTED_CLASSES = ["F", "N", "S", "V"]
MODEL_SYMBOL = {"F": "F", "N": "N", "S": "A", "V": "V"}

parser = argparse.ArgumentParser(
    description="Detect and pseudo-label beats in Challenge 2021 ECG records")
parser.add_argument("--data", default=DEFAULT_CHALLENGE,
                    help="Challenge 2021 training directory")
parser.add_argument("--model", default=DEFAULT_MODEL,
                    help="trained Holter Keras model (expects 360x3 input)")
parser.add_argument("--classes", default=DEFAULT_CLASSES,
                    help="one output class per line, in model output order")
parser.add_argument("--threshold", type=float, default=0.80,
                    help="minimum model probability to write a beat annotation")
parser.add_argument("--overwrite", action="store_true",
                    help="replace existing .atr annotations")
args = parser.parse_args()


def choose_leads(signal, sig_names):
    """Return canonical Lead I, Lead II, Lead V channels; zero-fill missing leads."""
    signal = np.asarray(signal, dtype=np.float32)
    if signal.ndim == 1:
        signal = signal[:, None]
    names = [str(name).strip().upper().replace(" ", "") for name in (sig_names or [])]

    lead_i = next((i for i, name in enumerate(names)
                   if name in {"I", "ECGI", "LEADI", "MLI"}), None)
    lead_ii = next((i for i, name in enumerate(names)
                    if name in {"II", "ECGII", "LEADII", "MLII", "MCL1"}), None)
    lead_v = next((i for i, name in enumerate(names)
                   if name == "V" or name.startswith("V") and name[1:].isdigit()
                   or name.startswith("ECGV") and name[4:].isdigit()), None)
    zero = np.zeros(len(signal), dtype=np.float32)
    return np.column_stack([signal[:, i] if i is not None else zero
                            for i in (lead_i, lead_ii, lead_v)])


def discover(root):
    records = []
    for directory, _, files in os.walk(root):
        for filename in files:
            if filename.lower().endswith(".hea"):
                records.append(os.path.join(directory, os.path.splitext(filename)[0]))
    return sorted(set(records))


def read_classes(path):
    if not os.path.isfile(path):
        raise SystemExit(f"Class list not found: {path}. Train the Holter model first.")
    with open(path, encoding="utf-8") as f:
        classes = [line.strip() for line in f if line.strip()]
    if classes != EXPECTED_CLASSES:
        raise SystemExit(f"Expected model classes {EXPECTED_CLASSES}, got {classes}")
    return classes


if not os.path.isdir(args.data):
    raise SystemExit(f"Challenge data directory not found: {args.data}")
if not os.path.isfile(args.model):
    raise SystemExit(f"Model not found: {args.model}. Run train.py first.")
if not 0 <= args.threshold <= 1:
    raise SystemExit("--threshold must be between 0 and 1")

classes = read_classes(args.classes)
model = tf.keras.models.load_model(args.model, compile=False)
if tuple(model.input_shape[1:]) != (WINDOW, 3) or model.output_shape[-1] != len(classes):
    raise SystemExit(f"Model shape must be (None, {WINDOW}, 3) -> {len(classes)}; "
                     f"got {model.input_shape} -> {model.output_shape}")

records = discover(args.data)
if not records:
    raise SystemExit(f"No .hea records found under {args.data}")
print(f"Found {len(records)} records. Writing pseudo-annotations beside source records.")
print("WARNING: predicted .atr files are model-generated pseudo-labels, not expert annotations.")

written = skipped = failed = 0
for index, record_path in enumerate(records, 1):
    annotation_path = record_path + ".atr"
    if os.path.exists(annotation_path) and not args.overwrite:
        skipped += 1
        continue
    try:
        header = wfdb.rdheader(record_path)
        record = wfdb.rdrecord(record_path, physical=True)
        signal = record.p_signal
        if signal is None or len(signal) < WINDOW:
            raise ValueError("empty or too-short ECG")
        signal = choose_leads(signal, header.sig_name)
        fs = float(header.fs)
        if fs <= 0:
            raise ValueError(f"invalid sampling frequency: {fs}")
        if fs != FS_TARGET:
            from math import gcd
            ratio = FS_TARGET / fs
            up, down = int(round(ratio * 10000)), 10000
            common = gcd(up, down)
            signal_360 = resample_poly(signal, up // common, down // common,
                                       axis=0).astype(np.float32)
        else:
            signal_360 = signal.astype(np.float32, copy=False)

        # Pick the available lead with the strongest signal for QRS detection.
        detector_lead = int(np.argmax(np.std(signal_360, axis=0)))
        peaks_360 = processing.xqrs_detect(signal_360[:, detector_lead], fs=FS_TARGET,
                                            verbose=False)
        peaks_360 = np.asarray(peaks_360, dtype=int)
        valid = (peaks_360 >= BEFORE) & (peaks_360 + AFTER <= len(signal_360))
        peaks_360 = peaks_360[valid]
        if not len(peaks_360):
            raise ValueError("QRS detector found no usable beats")

        windows = []
        for peak in peaks_360:
            beat = signal_360[peak - BEFORE:peak + AFTER].astype(np.float32)
            mean = beat.mean(axis=0, keepdims=True)
            std = beat.std(axis=0, keepdims=True)
            valid_channels = std.reshape(-1) >= 1e-6
            if not np.isfinite(beat).all() or not np.any(valid_channels):
                windows.append(None)
            else:
                normalized = np.zeros_like(beat, dtype=np.float32)
                normalized[:, valid_channels] = ((beat[:, valid_channels] - mean[:, valid_channels]) /
                                                 (std[:, valid_channels] + 1e-8))
                windows.append(normalized)

        valid_indices = [i for i, beat in enumerate(windows) if beat is not None]
        probs = np.zeros((len(windows), len(classes)), dtype=np.float32)
        if valid_indices:
            batch = np.stack([windows[i] for i in valid_indices])
            probs[valid_indices] = model.predict(batch, verbose=0)

        saved_samples, saved_symbols, sidecar = [], [], []
        for i, peak in enumerate(peaks_360):
            cls_idx = int(np.argmax(probs[i]))
            confidence = float(probs[i, cls_idx])
            if confidence < args.threshold:
                continue
            # Store beat locations in the original recording's sample clock.
            source_sample = int(round(int(peak) * fs / FS_TARGET))
            saved_samples.append(source_sample)
            saved_symbols.append(MODEL_SYMBOL[classes[cls_idx]])
            sidecar.append({"sample": source_sample, "class": classes[cls_idx],
                            "symbol": MODEL_SYMBOL[classes[cls_idx]],
                            "confidence": confidence})

        if not saved_samples:
            raise ValueError("no beats passed the confidence threshold")
        wfdb.wrann(os.path.basename(record_path), "atr",
                   sample=np.asarray(saved_samples, dtype=np.int64),
                   symbol=saved_symbols, write_dir=os.path.dirname(record_path))
        with open(record_path + ".pseudo.json", "w", encoding="utf-8") as f:
            json.dump({"pseudo_labels": True, "model": os.path.abspath(args.model),
                       "threshold": args.threshold, "fs": fs,
                       "beats_detected": int(len(peaks_360)),
                       "beats_annotated": len(saved_samples),
                       "annotations": sidecar}, f, indent=2)
        written += 1
        if index % 100 == 0 or index == len(records):
            print(f"Processed {index}/{len(records)}; wrote annotations for {written} records")
    except Exception as exc:
        failed += 1
        print(f"  Skip {os.path.relpath(record_path, args.data)}: {type(exc).__name__}: {exc}")

print(f"Finished: {written} annotated, {skipped} existing annotations skipped, {failed} failed.")
print("Use the .pseudo.json sidecars to inspect confidence; these labels are not ground truth.")
