#!/usr/bin/env python3
"""Build an exact-size textured cuboid for foundation_pose_nvidia.

Defaults to the Pocky box measured at 8.2 x 15.2 x 2.2 cm, standing upright:
  +X = width (8.2 cm), +Y = length/height (15.2 cm), +Z = thickness (2.2 cm)
  front/back   = the large W x H faces at +/-Z
  top/bottom   = the long T x H sides at +/-X
  left/right   = the W x T ends at -/+Y
The box is centered at the origin. Writes a textured PLY (library input),
a geometry-only OBJ (overlay/vis-mesh), a texture atlas PNG, and a
faces.json documenting the per-face image orientation.

Optional face photos: --front/--back/--top/--bottom/--left/--right.
Photos are center-cropped to each face's aspect ratio and resized; end
photos (left/right) are rotated 90 degrees to landscape first. The photo
"up" direction must match the documented local up (front/back/top/bottom:
+Y; right end: -Z; left end: +Z).
Without photos, each face gets a colored label.
"""

import argparse
import json
import os
import struct

import cv2
import numpy as np

ATLAS_W, ATLAS_H = 2048, 1024
# (x0, y0, w, h): aspect ratios match the face dimensions in the upright frame.
CELLS = {
    "front": (24, 24, 325, 1000),    # W x H (portrait)
    "back": (374, 24, 325, 1000),
    "top": (724, 24, 87, 1000),      # T x H (portrait strip), +X side
    "bottom": (836, 24, 87, 1000),   # -X side
    "left": (950, 24, 500, 134),     # W x T (landscape), -Y end
    "right": (950, 200, 500, 134),   # +Y end
}
COLORS = {
    "front": (0, 0, 200),
    "back": (200, 0, 0),
    "top": (0, 180, 0),
    "bottom": (0, 200, 200),
    "right": (200, 0, 200),
    "left": (200, 200, 0),
}
# Outward CCW corners in normalized (+/-1) coordinates with local (u, v);
# v=1 is the image top, u=1 the image right.
FACES = {
    "front": ([(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)],
              [(0, 0), (1, 0), (1, 1), (0, 1)], (0, 0, 1)),
    "back": ([(1, -1, -1), (-1, -1, -1), (-1, 1, -1), (1, 1, -1)],
             [(0, 0), (1, 0), (1, 1), (0, 1)], (0, 0, -1)),
    "top": ([(1, -1, 1), (1, -1, -1), (1, 1, -1), (1, 1, 1)],
            [(1, 0), (0, 0), (0, 1), (1, 1)], (1, 0, 0)),
    "bottom": ([(-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1)],
               [(1, 0), (0, 0), (0, 1), (1, 1)], (-1, 0, 0)),
    "right": ([(-1, 1, 1), (1, 1, 1), (1, 1, -1), (-1, 1, -1)],
              [(0, 0), (1, 0), (1, 1), (0, 1)], (0, 1, 0)),
    "left": ([(-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)],
             [(0, 0), (1, 0), (1, 1), (0, 1)], (0, -1, 0)),
}
ROTATE_END_PHOTOS = True


def uv_rect(name):
    x0, y0, w, h = CELLS[name]
    u0 = x0 / ATLAS_W
    u1 = (x0 + w) / ATLAS_W
    v_bottom = 1.0 - (y0 + h) / ATLAS_H
    v_top = 1.0 - y0 / ATLAS_H
    return u0, u1, v_bottom, v_top


def fit_face(image, w, h, rotate):
    if rotate:
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    ih, iw = image.shape[:2]
    target = w / h
    src = iw / ih
    if src > target:
        new_w = max(1, int(round(ih * target)))
        x0 = (iw - new_w) // 2
        image = image[:, x0:x0 + new_w]
    else:
        new_h = max(1, int(round(iw / target)))
        y0 = (ih - new_h) // 2
        image = image[y0:y0 + new_h, :]
    return cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)


def build_atlas(images):
    atlas = np.full((ATLAS_H, ATLAS_W, 3), 40, np.uint8)
    for name, (x0, y0, w, h) in CELLS.items():
        if images.get(name):
            image = cv2.imread(images[name], cv2.IMREAD_COLOR)
            if image is None:
                raise SystemExit(f"cannot read {name} image: {images[name]}")
            cell = fit_face(image, w, h, rotate=(ROTATE_END_PHOTOS and name in ("left", "right")))
        else:
            cell = np.full((h, w, 3), COLORS[name], np.uint8)
            scale = max(0.3, min(w / 200.0, h / 80.0))
            text = name.upper()
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
            cv2.putText(cell, text, ((w - tw) // 2, (h + th) // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
            if h > 150:
                cv2.arrowedLine(cell, (w - 30, int(h * 0.8)), (w - 30, int(h * 0.2)),
                                (255, 255, 255), 3, tipLength=0.3)
                cv2.putText(cell, "UP", (w - 80, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (255, 255, 255), 2, cv2.LINE_AA)
        atlas[y0:y0 + h, x0:x0 + w] = cell
    return atlas


def write_ply(path, texture_name, dims):
    hx, hy, hz = dims[1] / 2, dims[0] / 2, dims[2] / 2  # X=width, Y=length
    vertices = []
    faces = []
    for name, (corners, uvs, normal) in FACES.items():
        u0, u1, vb, vt = uv_rect(name)
        base = len(vertices)
        for (sx, sy, sz), (lu, lv) in zip(corners, uvs):
            vertices.append((
                sx * hx, sy * hy, sz * hz,
                float(normal[0]), float(normal[1]), float(normal[2]),
                u0 + lu * (u1 - u0), vb + lv * (vt - vb),
            ))
        faces.append((base, base + 1, base + 2))
        faces.append((base, base + 2, base + 3))

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"comment TextureFile {texture_name}\n"
        f"element vertex {len(vertices)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float nx\n"
        "property float ny\n"
        "property float nz\n"
        "property float texture_u\n"
        "property float texture_v\n"
        f"element face {len(faces)}\n"
        "property list uchar uint vertex_indices\n"
        "end_header\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        for v in vertices:
            f.write(struct.pack("<8f", *v))
        for tri in faces:
            f.write(struct.pack("<B3I", 3, *tri))


def write_obj(path, dims):
    hx, hy, hz = dims[1] / 2, dims[0] / 2, dims[2] / 2
    corners = [
        (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
        (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz),
    ]
    quads = [(1, 2, 6, 5), (2, 3, 7, 6), (3, 4, 8, 7), (4, 1, 5, 8),
             (5, 6, 7, 8), (4, 3, 2, 1)]
    with open(path, "w", encoding="ascii") as f:
        for p in corners:
            f.write(f"v {p[0]:.9f} {p[1]:.9f} {p[2]:.9f}\n")
        for a, b, c, d in quads:
            f.write(f"f {a} {b} {c}\n")
            f.write(f"f {a} {c} {d}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=float, default=0.152, help="Y dimension (height)")
    parser.add_argument("--width", type=float, default=0.082, help="X dimension")
    parser.add_argument("--thickness", type=float, default=0.022, help="Z dimension")
    parser.add_argument("--out-dir", default="obj/box")
    for face in FACES:
        parser.add_argument(f"--{face}", default=None)
    args = parser.parse_args()

    dims = (args.length, args.width, args.thickness)
    if min(dims) <= 0:
        raise SystemExit("dimensions must be positive")
    os.makedirs(args.out_dir, exist_ok=True)
    texture_path = os.path.join(args.out_dir, "box_texture.png")
    ply_path = os.path.join(args.out_dir, "box.ply")
    obj_path = os.path.join(args.out_dir, "box.obj")
    meta_path = os.path.join(args.out_dir, "faces.json")

    images = {face: getattr(args, face) for face in FACES}
    atlas = build_atlas(images)
    cv2.imwrite(texture_path, atlas)
    write_ply(ply_path, os.path.basename(texture_path), dims)
    write_obj(obj_path, dims)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({
            "dims_m": {"length_y": dims[0], "width_x": dims[1], "thickness_z": dims[2]},
            "atlas": CELLS,
            "face_image_basis": {
                "front": "right +X, up +Y", "back": "right -X, up +Y",
                "top": "right +Z, up +Y (face +X)", "bottom": "right -Z, up +Y (face -X)",
                "right": "right +X, up -Z (face +Y)", "left": "right +X, up +Z (face -Y)",
            },
        }, f, indent=2)

    print(f"wrote {ply_path}, {obj_path}, {texture_path}, {meta_path}")
    print(f"size: {dims[1]*100:.1f} (X) x {dims[0]*100:.1f} (Y) x {dims[2]*100:.1f} (Z) cm")
    print("run: ./deploy/cpp/build/fp_realtime_demo --mesh "
          f"{ply_path} --vis-mesh {obj_path}")


if __name__ == "__main__":
    main()
