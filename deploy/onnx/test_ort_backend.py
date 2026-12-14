import os
import sys

import numpy as np
import torch

CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.insert(0, CODE_DIR)

from deploy.onnx.model_loaders import load_refine_model, load_score_model, score_forward
from deploy.onnx.ort_model import ORTRefineModel, ORTScoreModel

ARTIFACT_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'artifacts')


def _inputs(rng, batch):
    A = torch.from_numpy(rng.randn(batch, 6, 160, 160).astype(np.float32)).cuda()
    B = torch.from_numpy(rng.randn(batch, 6, 160, 160).astype(np.float32)).cuda()
    return A, B


def test_ort_refine_model_matches_pytorch():
    ref = load_refine_model('cuda')
    ort_model = ORTRefineModel(os.path.join(ARTIFACT_DIR, 'refiner_net.onnx'), device='cuda:0')
    rng = np.random.RandomState(2)
    for batch in (1, 4):
        A, B = _inputs(rng, batch)
        with torch.inference_mode():
            expected = ref(A, B)
        out = ort_model(A, B)
        assert out['trans'].device.type == 'cuda'
        torch.testing.assert_close(out['trans'], expected['trans'], atol=2e-3, rtol=2e-3)
        torch.testing.assert_close(out['rot'], expected['rot'], atol=2e-3, rtol=2e-3)


def test_ort_score_model_matches_pytorch():
    ref = load_score_model('cuda')
    ort_model = ORTScoreModel(os.path.join(ARTIFACT_DIR, 'score_net.onnx'), device='cuda:0')
    rng = np.random.RandomState(3)
    for batch in (1, 4):
        A, B = _inputs(rng, batch)
        with torch.inference_mode():
            expected = score_forward(ref, A, B)
        out = ort_model(A, B, L=batch)
        torch.testing.assert_close(out['score_logit'].reshape(-1), expected, atol=2e-3, rtol=2e-3)


def test_ort_refine_model_chunks_large_batches():
    ref = load_refine_model('cuda')
    ort_model = ORTRefineModel(os.path.join(ARTIFACT_DIR, 'refiner_net.onnx'), device='cuda:0', max_batch=2)
    rng = np.random.RandomState(4)
    A, B = _inputs(rng, 5)
    with torch.inference_mode():
        expected = ref(A, B)
    out = ort_model(A, B)
    torch.testing.assert_close(out['trans'], expected['trans'], atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(out['rot'], expected['rot'], atol=2e-3, rtol=2e-3)
