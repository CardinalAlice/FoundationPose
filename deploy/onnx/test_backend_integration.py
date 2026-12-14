import os
import sys

import torch

CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.insert(0, CODE_DIR)

from deploy.onnx.model_loaders import load_refine_model, load_score_model, score_forward
from learning.training.predict_pose_refine import PoseRefinePredictor
from learning.training.predict_score import ScorePredictor

ARTIFACT_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'artifacts')


def test_refine_predictor_onnx_backend():
    pred = PoseRefinePredictor(backend='onnx', onnx_path=os.path.join(ARTIFACT_DIR, 'refiner_net.onnx'))
    assert pred.model.to('cuda:0') is pred.model
    ref = load_refine_model('cuda')
    A = torch.randn(2, 6, 160, 160, device='cuda')
    B = torch.randn(2, 6, 160, 160, device='cuda')
    with torch.inference_mode():
        expected = ref(A, B)
    out = pred.model(A, B)
    torch.testing.assert_close(out['trans'], expected['trans'], atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(out['rot'], expected['rot'], atol=2e-3, rtol=2e-3)


def test_score_predictor_onnx_backend():
    pred = ScorePredictor(backend='onnx', onnx_path=os.path.join(ARTIFACT_DIR, 'score_net.onnx'))
    assert pred.model.to('cuda:0') is pred.model
    ref = load_score_model('cuda')
    A = torch.randn(3, 6, 160, 160, device='cuda')
    B = torch.randn(3, 6, 160, 160, device='cuda')
    with torch.inference_mode():
        expected = score_forward(ref, A, B)
    out = pred.model(A, B, L=3)
    torch.testing.assert_close(out['score_logit'].reshape(-1), expected, atol=2e-3, rtol=2e-3)
