import os
import sys

import numpy as np

CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
sys.path.insert(0, CODE_DIR)

from estimater import *
from datareader import *

FRAME_INDICES = [0, 1, 2, 3, 4]


def main():
    scene_dir, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)

    reader = YcbineoatReader(video_dir=scene_dir, shorter_side=None, zfar=np.inf)
    W, H = reader.W, reader.H
    K = reader.K.astype(np.float32)
    with open(os.path.join(out_dir, 'meta.txt'), 'w') as f:
        f.write(f'{W} {H} {len(FRAME_INDICES)}\n')
        f.write(' '.join(f'{float(x):.9g}' for x in K.reshape(-1)) + '\n')
        f.write(' '.join(str(i) for i in FRAME_INDICES) + '\n')

    for i, idx in enumerate(FRAME_INDICES):
        color = np.asarray(reader.get_color(idx), dtype=np.uint8)
        depth = np.asarray(reader.get_depth(idx), dtype=np.float32)
        color.tofile(os.path.join(out_dir, f'rgb_{i:06d}.bin'))
        depth.tofile(os.path.join(out_dir, f'depth_{i:06d}.bin'))
        if i == 0:
            mask = np.asarray(reader.get_mask(idx), dtype=np.uint8)
            mask.tofile(os.path.join(out_dir, f'mask_{i:06d}.bin'))

    mesh = trimesh.load(f'{scene_dir}/mesh/textured_simple.obj')
    artifacts = os.path.join(CODE_DIR, 'deploy', 'onnx', 'artifacts')
    scorer = ScorePredictor(backend='onnx', onnx_path=os.path.join(artifacts, 'score_net.onnx'))
    refiner = PoseRefinePredictor(backend='onnx', onnx_path=os.path.join(artifacts, 'refiner_net.onnx'))
    glctx = dr.RasterizeCudaContext()
    est = FoundationPose(
        model_pts=mesh.vertices,
        model_normals=mesh.vertex_normals,
        mesh=mesh,
        scorer=scorer,
        refiner=refiner,
        glctx=glctx,
        debug=0,
        debug_dir=os.path.join(out_dir, 'debug'),
    )

    baseline_dir = os.path.join(out_dir, 'baseline')
    os.makedirs(baseline_dir, exist_ok=True)
    for i, idx in enumerate(FRAME_INDICES):
        color = reader.get_color(idx)
        depth = reader.get_depth(idx)
        if i == 0:
            pose = est.register(K=reader.K, rgb=color, depth=depth, ob_mask=reader.get_mask(idx).astype(bool), iteration=5)
        else:
            pose = est.track_one(rgb=color, depth=depth, K=reader.K, iteration=2)
        np.savetxt(os.path.join(baseline_dir, f'{i:06d}.txt'), pose.reshape(4, 4))

    print('dumped', len(FRAME_INDICES), 'frames to', out_dir)


if __name__ == '__main__':
    main()
