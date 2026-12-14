import os
import subprocess
import sys

import numpy as np
import pytest

CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
CPP_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
BIN = os.path.join(CPP_DIR, 'build', 'fp_trt_run')
ARTIFACT_DIR = os.path.join(CODE_DIR, 'deploy', 'onnx', 'artifacts')
DATA_DIR = os.path.join(CPP_DIR, 'build', 'testdata')
CONTAINER = os.environ.get('FP_CONTAINER', 'foundationpose')


def _prepare(tag, batch):
    rng = np.random.RandomState(hash(tag) % (2 ** 31))
    d = os.path.join(DATA_DIR, tag)
    os.makedirs(d, exist_ok=True)
    A = rng.randn(batch, 6, 160, 160).astype(np.float32)
    B = rng.randn(batch, 6, 160, 160).astype(np.float32)
    A.tofile(os.path.join(d, 'A.bin'))
    B.tofile(os.path.join(d, 'B.bin'))
    return d, A, B


def _dump_reference(data_dir, mode, batch):
    cmd = [
        'docker', 'exec', '-u', '1000:1000', '-e', 'HOME=/home/pswaction', '-w', CODE_DIR,
        CONTAINER, 'python', 'deploy/cpp/scripts/dump_reference.py', data_dir, mode, str(batch),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f'stdout:\n{result.stdout}\nstderr:\n{result.stderr}'


def _run_engine(engine, data_dir):
    out_dir = os.path.join(data_dir, 'trt')
    os.makedirs(out_dir, exist_ok=True)
    result = subprocess.run(
        [BIN, engine, os.path.join(data_dir, 'A.bin'), os.path.join(data_dir, 'B.bin'), out_dir],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, f'stdout:\n{result.stdout}\nstderr:\n{result.stderr}'
    return out_dir


def _read(arr_dir, name):
    with open(os.path.join(arr_dir, name + '.shape')) as f:
        shape = [int(x) for x in f.read().split()]
    data = np.fromfile(os.path.join(arr_dir, name + '.bin'), dtype=np.float32)
    return data.reshape(shape)


@pytest.mark.parametrize('engine_name,atol,rtol', [
    ('refiner_fp32_b64.plan', 5e-3, 5e-3),
    ('refiner_fp16_b64.plan', 5e-2, 5e-2),
])
def test_refiner_engine_matches_pytorch(engine_name, atol, rtol):
    batch = 3
    data_dir, _, _ = _prepare(engine_name.replace('.plan', ''), batch)
    _dump_reference(data_dir, 'refiner', batch)
    out_dir = _run_engine(os.path.join(ARTIFACT_DIR, engine_name), data_dir)
    for name in ('trans', 'rot'):
        np.testing.assert_allclose(_read(out_dir, name), _read(data_dir, name), atol=atol, rtol=rtol)


def test_score_engine_matches_pytorch():
    batch = 252
    data_dir, _, _ = _prepare('score_fp32_b252', batch)
    _dump_reference(data_dir, 'score', batch)
    out_dir = _run_engine(os.path.join(ARTIFACT_DIR, 'score_fp32_b252.plan'), data_dir)
    np.testing.assert_allclose(
        _read(out_dir, 'score_logit').reshape(-1), _read(data_dir, 'score_logit').reshape(-1),
        atol=5e-2, rtol=5e-2,
    )
