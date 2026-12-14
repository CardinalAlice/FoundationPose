import os
import subprocess

import numpy as np
import pytest

CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
CPP_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
BIN = os.path.join(CPP_DIR, 'build', 'fp_pipeline')
THIRD_PARTY_BUILD = os.path.join(CPP_DIR, 'third_party', 'build')
DATA_DIR = os.path.join(CPP_DIR, 'build', 'testdata', 'mustard_frames')
OUT_DIR = os.path.join(CPP_DIR, 'build', 'testdata', 'mustard_pipeline_out')
CACHE_DIR = os.path.join(CPP_DIR, 'build', 'engine_cache')
CONTAINER = os.environ.get('FP_CONTAINER', 'foundationpose')
SCENE_DIR = os.path.join(CODE_DIR, 'demo_data', 'mustard0')
TRT_LIB = '/home/pswaction/TensorRT-10.10.0.31/lib'
CUDA_LIB = '/usr/local/cuda-12.6/lib64'


def _dump_frames():
    if os.path.exists(os.path.join(DATA_DIR, 'baseline', '000000.txt')) and not os.environ.get('FP_FORCE_DUMP'):
        return
    cmd = [
        'docker', 'exec', '-u', '1000:1000', '-e', 'HOME=/home/pswaction', '-w', CODE_DIR,
        CONTAINER, 'python', 'deploy/cpp/scripts/dump_mustard_frames.py', SCENE_DIR, DATA_DIR,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f'stdout:\n{result.stdout}\nstderr:\n{result.stderr}'


def _run_pipeline(precision):
    env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = ':'.join(
        [THIRD_PARTY_BUILD, TRT_LIB, CUDA_LIB, env.get('LD_LIBRARY_PATH', '')]
    )
    cmd = [
        BIN,
        '--mesh', os.path.join(SCENE_DIR, 'mesh', 'textured_simple.obj'),
        '--refine', os.path.join(CODE_DIR, 'deploy', 'onnx', 'artifacts', 'refiner_net.onnx'),
        '--score', os.path.join(CODE_DIR, 'deploy', 'onnx', 'artifacts', 'score_net.onnx'),
        '--frames', DATA_DIR,
        '--out', OUT_DIR,
        '--cache', CACHE_DIR,
        '--precision', precision,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert result.returncode == 0, f'stdout:\n{result.stdout}\nstderr:\n{result.stderr}'
    return result.stdout


def _pose_metrics(a, b):
    dt = np.linalg.norm(a[:3, 3] - b[:3, 3]) * 1000.0
    r = a[:3, :3] @ b[:3, :3].T
    dr = np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1)))
    return dt, dr


@pytest.mark.parametrize('precision,max_dt_mm,max_dr_deg', [
    ('tf32', 15.0, 10.0),
    ('fp16', 15.0, 10.0),
])
def test_cpp_pipeline_matches_python_onnx(precision, max_dt_mm, max_dr_deg):
    _dump_frames()
    _run_pipeline(precision)
    with open(os.path.join(DATA_DIR, 'meta.txt')) as f:
        n_frames = int(f.readline().split()[2])
    for i in range(n_frames):
        ref = np.loadtxt(os.path.join(DATA_DIR, 'baseline', f'{i:06d}.txt')).reshape(4, 4)
        cpp = np.loadtxt(os.path.join(OUT_DIR, precision, f'{i:06d}.txt')).reshape(4, 4)
        dt, dr = _pose_metrics(cpp, ref)
        print(f'{precision} frame {i}: dt={dt:.2f} mm dr={dr:.2f} deg')
        assert not np.isnan(cpp).any()
        assert dt <= max_dt_mm, f'{precision} frame {i}: translation diff {dt:.2f} mm'
        assert dr <= max_dr_deg, f'{precision} frame {i}: rotation diff {dr:.2f} deg'
