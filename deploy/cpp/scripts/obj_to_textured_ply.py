#!/usr/bin/env python3
"""Convert a textured OBJ (with per-corner UVs + MTL/JPG) to the textured PLY
format consumed by foundation_pose_nvidia's mesh loader.

The library's OBJ loader ignores MTL textures and per-corner UV indices, so an
OBJ render is flat gray. Its PLY loader supports a `comment TextureFile <png>`
header plus per-vertex texture_u/texture_v properties. This tool duplicates
OBJ corners by (vertex, uv) pair, triangulates faces, converts the texture to
PNG, and writes a binary little-endian PLY.
"""

import argparse
import os
import struct
import sys

import cv2
import numpy as np


def parse_obj(path):
    vertices = []
    uvs = []
    faces = []  # list of [(v_idx, vt_idx), ...]
    mtllib = None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            tag = parts[0]
            if tag == "v" and len(parts) >= 4:
                vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif tag == "vt" and len(parts) >= 3:
                uvs.append((float(parts[1]), float(parts[2])))
            elif tag == "mtllib" and len(parts) >= 2:
                mtllib = " ".join(parts[1:])
            elif tag == "f" and len(parts) >= 3:
                corner = []
                for tok in parts[1:]:
                    fields = tok.split("/")
                    vi = int(fields[0])
                    vti = int(fields[1]) if len(fields) >= 2 and fields[1] else None
                    if vi < 0:
                        vi = len(vertices) + vi + 1
                    if vti is not None and vti < 0:
                        vti = len(uvs) + vti + 1
                    corner.append((vi - 1, None if vti is None else vti - 1))
                faces.append(corner)
    return vertices, uvs, faces, mtllib


def parse_mtl_texture(obj_path, mtllib):
    mtl_path = os.path.join(os.path.dirname(obj_path), mtllib)
    if not os.path.isfile(mtl_path):
        return None
    with open(mtl_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.split()
            if parts and parts[0] == "map_Kd" and len(parts) >= 2:
                name = parts[-1]
                return os.path.join(os.path.dirname(mtl_path), name)
    return None


def convert_texture(src, dst):
    image = cv2.imread(src, cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"cannot read texture: {src}")
    if not cv2.imwrite(dst, image):
        raise SystemExit(f"cannot write texture: {dst}")
    return image.shape[1], image.shape[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obj", required=True)
    parser.add_argument("--texture", default=None, help="texture image (default: MTL map_Kd)")
    parser.add_argument("--out-ply", required=True)
    parser.add_argument("--out-texture", required=True, help="output PNG next to the PLY")
    args = parser.parse_args()

    vertices, uvs, faces, mtllib = parse_obj(args.obj)
    if not vertices or not faces:
        raise SystemExit("OBJ has no vertices/faces")

    texture_src = args.texture
    if texture_src is None and mtllib:
        texture_src = parse_mtl_texture(args.obj, mtllib)
    if texture_src is None:
        raise SystemExit("no texture: pass --texture or provide MTL map_Kd")
    os.makedirs(os.path.dirname(os.path.abspath(args.out_ply)), exist_ok=True)
    tex_w, tex_h = convert_texture(texture_src, args.out_texture)
    tex_name = os.path.basename(args.out_texture)

    corner_to_index = {}
    out_vertices = []
    out_faces = []

    def corner_index(corner):
        if corner not in corner_to_index:
            vi, vti = corner
            x, y, z = vertices[vi]
            u, v = uvs[vti] if vti is not None and 0 <= vti < len(uvs) else (0.0, 0.0)
            corner_to_index[corner] = len(out_vertices)
            out_vertices.append((x, y, z, u, v))
        return corner_to_index[corner]

    for face in faces:
        idx = [corner_index(c) for c in face]
        for i in range(1, len(idx) - 1):
            out_faces.append((idx[0], idx[i], idx[i + 1]))

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"comment TextureFile {tex_name}\n"
        f"element vertex {len(out_vertices)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float texture_u\n"
        "property float texture_v\n"
        f"element face {len(out_faces)}\n"
        "property list uchar uint vertex_indices\n"
        "end_header\n"
    )

    with open(args.out_ply, "wb") as f:
        f.write(header.encode("ascii"))
        for v in out_vertices:
            f.write(struct.pack("<5f", *v))
        for tri in out_faces:
            f.write(struct.pack("<B3I", 3, *tri))

    pts = np.asarray([v[:3] for v in out_vertices], dtype=np.float32)
    mn = pts.min(axis=0)
    mx = pts.max(axis=0)
    print(
        f"wrote {args.out_ply}: verts={len(out_vertices)} faces={len(out_faces)} "
        f"texture={tex_name} ({tex_w}x{tex_h})"
    )
    print(f"bounds min={mn.round(4).tolist()} max={mx.round(4).tolist()} size={(mx - mn).round(4).tolist()}")


if __name__ == "__main__":
    main()
