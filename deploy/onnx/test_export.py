import os, sys
import numpy as np
import pytest
import torch

CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.insert(0, CODE_DIR)

from deploy.onnx.model_loaders import load_refine_model, load_score_model, score_forward

ARTIFACT_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'artifacts')


def run_onnx(path, feeds):
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    return sess.run(None, feeds)


@pytest.fixture(scope='module')
def refine_model():
    return load_refine_model()


@pytest.fixture(scope='module')
def score_model():
    return load_score_model()


def test_refiner_onnx_matches_pytorch(refine_model):
    rng = np.random.RandomState(0)
    for batch in (1, 5):
        A = rng.randn(batch, 6, 160, 160).astype(np.float32)
        B = rng.randn(batch, 6, 160, 160).astype(np.float32)
        with torch.inference_mode():
            ref = refine_model(torch.from_numpy(A), torch.from_numpy(B))
        trans, rot = run_onnx(os.path.join(ARTIFACT_DIR, 'refiner_net.onnx'), {'A': A, 'B': B})
        np.testing.assert_allclose(trans, ref['trans'].numpy(), atol=1e-4, rtol=1e-3)
        np.testing.assert_allclose(rot, ref['rot'].numpy(), atol=1e-4, rtol=1e-3)


def test_score_onnx_matches_pytorch(score_model):
    rng = np.random.RandomState(1)
    for batch in (1, 5):
        A = rng.randn(batch, 6, 160, 160).astype(np.float32)
        B = rng.randn(batch, 6, 160, 160).astype(np.float32)
        with torch.inference_mode():
            ref = score_forward(score_model, torch.from_numpy(A), torch.from_numpy(B))
        (score,) = run_onnx(os.path.join(ARTIFACT_DIR, 'score_net.onnx'), {'A': A, 'B': B})
        np.testing.assert_allclose(score.reshape(-1), ref.numpy(), atol=1e-4, rtol=1e-3)
