import os
import struct
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from test_library_pipeline import (
    BIN, CACHE_DIR, CODE_DIR, CPP_DIR, CUDA_LIB, SCENE_DIR, THIRD_PARTY_BUILD, TRT_LIB,
    _dump_frames, _pose_metrics,
)

OUT_DIR = os.path.join(CPP_DIR, 'build', 'testdata', 'mustard_png_out')
VIS_DIR = os.path.join(CPP_DIR, 'build', 'testdata', 'mustard_png_vis')
DATA_DIR = os.path.join(CPP_DIR, 'build', 'testdata', 'mustard_frames')


def _run_pipeline(n_frames):
    env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = ':'.join([THIRD_PARTY_BUILD, TRT_LIB, CUDA_LIB, env.get('LD_LIBRARY_PATH', '')])
    cmd = [
        BIN,
        '--mesh', os.path.join(SCENE_DIR, 'mesh', 'textured_simple.obj'),
        '--refine', os.path.join(CODE_DIR, 'deploy', 'onnx', 'artifacts', 'refiner_net.onnx'),
        '--score', os.path.join(CODE_DIR, 'deploy', 'onnx', 'artifacts', 'score_net.onnx'),
        '--scene', SCENE_DIR,
        '--num-frames', str(n_frames),
        '--out', OUT_DIR,
        '--vis', VIS_DIR,
        '--cache', CACHE_DIR,
        '--precision', 'fp16',
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert result.returncode == 0, f'stdout:\n{result.stdout}\nstderr:\n{result.stderr}'
    return result.stdout


def _euler_zyx_deg(R):
    pitch = np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))
    roll = np.arctan2(R[2, 1], R[2, 2])
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return np.degrees([roll, pitch, yaw])


def _png_size(path):
    with open(path, 'rb') as f:
        data = f.read(24)
    assert data[:8] == b'\x89PNG\r\n\x1a\n'
    return struct.unpack('>II', data[16:24])


def test_png_scene_pipeline_outputs_6d_pose_and_vis():
    _dump_frames()
    _run_pipeline(5)

    with open(os.path.join(OUT_DIR, 'pose_6d.txt')) as f:
        lines = [line.split() for line in f if line.strip()]
    assert len(lines) == 5
    poses = np.array([[float(v) for v in row] for row in lines], dtype=np.float64)
    assert np.isfinite(poses).all()

    for i in range(5):
        frame_id = int(poses[i, 0])
        assert frame_id == i
        pose4 = np.loadtxt(os.path.join(OUT_DIR, 'fp16', f'{i:06d}.txt')).reshape(4, 4)
        ref = np.loadtxt(os.path.join(DATA_DIR, 'baseline', f'{i:06d}.txt')).reshape(4, 4)

        dt, dr = _pose_metrics(pose4, ref)
        print(f'png frame {i}: dt={dt:.2f} mm dr={dr:.2f} deg')
        assert dt <= 15.0 and dr <= 10.0

        t6 = poses[i, 1:4]
        rpy6 = poses[i, 4:7]
        np.testing.assert_allclose(t6, pose4[:3, 3], atol=1e-4)
        np.testing.assert_allclose(rpy6, _euler_zyx_deg(pose4[:3, :3]), atol=1e-3)

        vis_path = os.path.join(VIS_DIR, f'{i:06d}.png')
        assert os.path.getsize(vis_path) > 10_000
        assert _png_size(vis_path) == (640, 480)
