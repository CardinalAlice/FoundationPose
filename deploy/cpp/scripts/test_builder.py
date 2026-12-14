import os
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from test_parity import ARTIFACT_DIR, CPP_DIR, DATA_DIR, _dump_reference, _prepare, _read, _run_engine

BUILDER = os.path.join(CPP_DIR, 'build', 'fp_trt_build')


@pytest.mark.parametrize('precision,atol,rtol', [
    ('fp32', 5e-3, 5e-3),
    ('fp16', 5e-2, 5e-2),
])
def test_builder_matches_pytorch(precision, atol, rtol):
    tag = f'built_refiner_{precision}'
    data_dir, _, _ = _prepare(tag, 3)
    _dump_reference(data_dir, 'refiner', 3)
    plan = os.path.join(DATA_DIR, tag, 'refiner_built.plan')
    result = subprocess.run(
        [BUILDER, os.path.join(ARTIFACT_DIR, 'refiner_net.onnx'), plan, '1', '32', '64', f'--{precision}'],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, f'stdout:\n{result.stdout}\nstderr:\n{result.stderr}'
    assert os.path.getsize(plan) > 1_000_000
    out_dir = _run_engine(plan, data_dir)
    for name in ('trans', 'rot'):
        np.testing.assert_allclose(_read(out_dir, name), _read(data_dir, name), atol=atol, rtol=rtol)


def test_builder_score_fp16():
    tag = 'built_score_fp16'
    batch = 64
    data_dir, _, _ = _prepare(tag, batch)
    _dump_reference(data_dir, 'score', batch)
    plan = os.path.join(DATA_DIR, tag, 'score_built.plan')
    result = subprocess.run(
        [BUILDER, os.path.join(ARTIFACT_DIR, 'score_net.onnx'), plan, '1', '64', '252', '--fp16'],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, f'stdout:\n{result.stdout}\nstderr:\n{result.stderr}'
    out_dir = _run_engine(plan, data_dir)
    np.testing.assert_allclose(
        _read(out_dir, 'score_logit').reshape(-1), _read(data_dir, 'score_logit').reshape(-1),
        atol=5e-2, rtol=5e-2,
    )
