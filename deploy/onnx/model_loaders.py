import os
import sys

import torch

CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.insert(0, CODE_DIR)

from omegaconf import OmegaConf
from learning.models.refine_network import RefineNet
from learning.models.score_network import ScoreNetMultiPair

REFINE_RUN = '2023-10-28-18-33-37'
SCORE_RUN = '2024-01-11-20-02-45'


def _load(model, run_name, device):
    ckpt = torch.load(f'{CODE_DIR}/weights/{run_name}/model_best.pth', map_location='cpu')
    if 'model' in ckpt:
        ckpt = ckpt['model']
    model.load_state_dict(ckpt)
    return model.to(device).eval()


def load_refine_model(device='cpu'):
    cfg = OmegaConf.load(f'{CODE_DIR}/weights/{REFINE_RUN}/config.yml')
    return _load(RefineNet(cfg=cfg, c_in=cfg['c_in']), REFINE_RUN, device)


def load_score_model(device='cpu'):
    cfg = OmegaConf.load(f'{CODE_DIR}/weights/{SCORE_RUN}/config.yml')
    return _load(ScoreNetMultiPair(cfg=cfg, c_in=cfg['c_in']), SCORE_RUN, device)


def score_forward(model, A, B):
    return model(A, B, L=A.shape[0])['score_logit'].reshape(-1)
