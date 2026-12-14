#!/usr/bin/env python3
"""Compare C++ SAM2 mask (sam2_offline) against the Python SAM2ImagePredictor."""

import argparse
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np


def parse_box(text):
    parts = text.split(",")
    if len(parts) != 4:
        raise SystemExit(
            f"--box must be exactly 4 comma-separated floats (x1,y1,x2,y2), got: {text!r}"
        )
    try:
        box = [float(v) for v in parts]
    except ValueError:
        raise SystemExit(f"--box has a non-numeric value: {text!r}") from None
    if not all(np.isfinite(box)):
        raise SystemExit(f"--box values must be finite: {text!r}")
    x1, y1, x2, y2 = box
    if not (x1 < x2 and y1 < y2):
        raise SystemExit(f"--box must satisfy x1 < x2 and y1 < y2, got: {text!r}")
    return box


def parse_points(text):
    entries = text.split(";")
    if not 1 <= len(entries) <= 10:
        raise SystemExit(f"--points must contain 1..10 prompts, got {len(entries)}: {text!r}")
    coords = []
    labels = []
    for entry in entries:
        parts = entry.strip().split(",")
        if len(parts) != 3:
            raise SystemExit(f"--points entry must be x,y,label, got: {entry!r}")
        try:
            x, y, label = float(parts[0]), float(parts[1]), int(parts[2])
        except ValueError:
            raise SystemExit(f"--points has a non-numeric value: {entry!r}") from None
        if not (np.isfinite(x) and np.isfinite(y)):
            raise SystemExit(f"--points coordinates must be finite: {entry!r}")
        if label not in (0, 1):
            raise SystemExit(
                f"--points label must be 0 (negative) or 1 (positive), got: {entry!r}"
            )
        coords.append([x, y])
        labels.append(label)
    return coords, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="demo_data/kinect_driller_seq/rgb/0000001.png")
    parser.add_argument("--box", default="200,100,440,400")
    parser.add_argument(
        "--points",
        default=None,
        help='semicolon-separated prompts "x1,y1,label;..." with label 0 or 1; '
        "overrides --box",
    )
    parser.add_argument("--tool", default="deploy/cpp/build/sam2_offline")
    parser.add_argument("--encoder", default="deploy/cpp/engines/sam2_encoder_fp16.plan")
    parser.add_argument("--decoder", default="deploy/cpp/engines/sam2_decoder_fp16.plan")
    parser.add_argument("--ckpt", default="/home/pswaction/Action/CameraCode/sam2/checkpoints/sam2.1_hiera_base_plus.pt")
    args = parser.parse_args()

    image_bgr = cv2.imread(args.image)
    if image_bgr is None:
        raise SystemExit(f"cannot read {args.image}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = image_rgb.shape[:2]
    points_mode = args.points is not None
    if points_mode:
        coords, labels = parse_points(args.points)
        print(f"mode: points ({len(coords)} prompt(s))")
    else:
        box = parse_box(args.box)
        print("mode: box")

    with tempfile.TemporaryDirectory(prefix="sam2_parity_") as tmp_dir:
        tmp_rgb = os.path.join(tmp_dir, "rgb.bin")
        tmp_mask = os.path.join(tmp_dir, "cpp_mask.png")
        image_rgb.tofile(tmp_rgb)

        cmd = [
            args.tool,
            "--encoder", args.encoder,
            "--decoder", args.decoder,
            "--rgb", tmp_rgb,
            "--width", str(w),
            "--height", str(h),
        ]
        if points_mode:
            cmd += ["--points", args.points]
        else:
            cmd += ["--box", args.box]
        cmd += ["--dump-mask", tmp_mask]
        print("running:", " ".join(cmd))
        try:
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            print("C++ tool failed; stdout:\n" + (exc.stdout or ""), file=sys.stderr)
            print("C++ tool failed; stderr:\n" + (exc.stderr or ""), file=sys.stderr)
            raise
        print(proc.stdout.strip())

        # HARDENING: parse the C++ tool's reported iou scores
        cpp_ious = None
        for line in proc.stdout.splitlines():
            if line.startswith("ious="):
                first = line.split()[0]  # ious=a,b,c
                cpp_ious = np.array([float(v) for v in first[len("ious="):].split(",")], dtype=np.float32)

        cpp_mask_img = cv2.imread(tmp_mask, cv2.IMREAD_GRAYSCALE)
        if cpp_mask_img is None:
            raise SystemExit("C++ tool did not write a mask")
        cpp_mask = cpp_mask_img > 0

    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    model = build_sam2("configs/sam2.1/sam2.1_hiera_b+.yaml", args.ckpt, device="cuda", mode="eval")
    predictor = SAM2ImagePredictor(model)
    predictor.set_image(image_rgb)
    if points_mode:
        masks, ious, _ = predictor.predict(
            point_coords=np.array(coords, dtype=np.float32),
            point_labels=np.array(labels, dtype=np.int32),
            multimask_output=True,
        )
    else:
        masks, ious, _ = predictor.predict(
            box=np.array(box, dtype=np.float32), multimask_output=True
        )
    ref_mask = masks[int(np.argmax(ious))]

    # HARDENING: parity must not pass vacuously
    if not cpp_mask.any() or not ref_mask.any():
        raise SystemExit(
            f"empty mask (cpp={int(cpp_mask.sum())} ref={int(ref_mask.sum())}); parity would be vacuous"
        )
    if cpp_ious is None:
        raise SystemExit("C++ tool did not report iou scores")
    if not np.allclose(cpp_ious, np.asarray(ious, dtype=np.float32), atol=5e-3, rtol=5e-3):
        raise SystemExit(f"iou score mismatch: cpp={cpp_ious} ref={np.asarray(ious)}")

    union = np.logical_or(cpp_mask, ref_mask).sum()
    iou = float(np.logical_and(cpp_mask, ref_mask).sum() / union)
    print(f"mask IoU C++ vs Python = {iou:.4f}")
    if iou < 0.99:
        raise SystemExit("parity FAILED (iou < 0.99)")
    print("SAM2 C++ parity PASSED")


if __name__ == "__main__":
    main()
