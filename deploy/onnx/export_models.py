import argparse
import math
import os
import sys

import torch
import torch.nn.functional as F

CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.insert(0, CODE_DIR)

from omegaconf import OmegaConf
from learning.models.refine_network import RefineNet
from learning.models.score_network import ScoreNetMultiPair

REFINE_RUN = '2023-10-28-18-33-37'
SCORE_RUN = '2024-01-11-20-02-45'
INPUT_SIZE = 160
C_IN = 6


def manual_mha(mha, query, key, value):
    embed_dim = mha.embed_dim
    num_heads = mha.num_heads
    head_dim = embed_dim // num_heads
    bs, tgt_len, _ = query.shape
    src_len = key.shape[1]

    bias = mha.in_proj_bias
    q = F.linear(query, mha.in_proj_weight[:embed_dim], bias[:embed_dim] if bias is not None else None)
    k = F.linear(key, mha.in_proj_weight[embed_dim:2 * embed_dim], bias[embed_dim:2 * embed_dim] if bias is not None else None)
    v = F.linear(value, mha.in_proj_weight[2 * embed_dim:], bias[2 * embed_dim:] if bias is not None else None)

    q = q.reshape(bs, tgt_len, num_heads, head_dim).transpose(1, 2)
    k = k.reshape(bs, src_len, num_heads, head_dim).transpose(1, 2)
    v = v.reshape(bs, src_len, num_heads, head_dim).transpose(1, 2)

    attn = torch.softmax(torch.matmul(q * (1.0 / math.sqrt(head_dim)), k.transpose(-2, -1)), dim=-1)
    out = torch.matmul(attn, v).transpose(1, 2).reshape(bs, tgt_len, embed_dim)
    return F.linear(out, mha.out_proj.weight, mha.out_proj.bias)


def manual_encoder_layer(layer, x):
    x = layer.norm1(x + manual_mha(layer.self_attn, x, x, x))
    y = layer.linear2(layer.dropout(layer.activation(layer.linear1(x))))
    return layer.norm2(x + y)


class RefineNetExport(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, A, B):
        model = self.model
        bs = A.shape[0]
        x = model.encodeA(torch.cat([A, B], dim=0))
        ab = model.encodeAB(torch.cat((x[:bs], x[bs:]), dim=1))
        ab = model.pos_embed(ab.reshape(bs, ab.shape[1], -1).permute(0, 2, 1))
        trans = model.trans_head[1](manual_encoder_layer(model.trans_head[0], ab)).mean(dim=1)
        rot = model.rot_head[1](manual_encoder_layer(model.rot_head[0], ab)).mean(dim=1)
        return trans, rot


class ScoreNetExport(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, A, B):
        model = self.model
        bs = A.shape[0]
        x = model.encoderA(torch.cat([A, B], dim=0))
        ab = model.encoderAB(torch.cat((x[:bs], x[bs:]), dim=1))
        ab = model.pos_embed(ab.reshape(bs, ab.shape[1], -1).permute(0, 2, 1))
        feats = manual_mha(model.att, ab, ab, ab).mean(dim=1)
        x = feats.reshape(1, bs, -1)
        x = manual_mha(model.att_cross, x, x, x)
        return model.linear(x).reshape(-1)


def load_weights(model, ckpt_path):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    if 'model' in ckpt:
        ckpt = ckpt['model']
    model.load_state_dict(ckpt)
    return model.eval()


def export(model, inputs, path, input_names, output_names):
    dynamic_axes = {name: {0: 'batch'} for name in input_names + output_names}
    torch.onnx.export(
        model,
        inputs,
        path,
        opset_version=17,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        do_constant_folding=True,
        training=torch.onnx.TrainingMode.EVAL,
    )
    import onnx
    onnx.checker.check_model(path)
    print(f'exported {path} ({os.path.getsize(path) / 1e6:.1f} MB)')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_dir', default=os.path.join(os.path.dirname(os.path.realpath(__file__)), 'artifacts'))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    refine_cfg = OmegaConf.load(f'{CODE_DIR}/weights/{REFINE_RUN}/config.yml')
    refine_model = load_weights(
        RefineNet(cfg=refine_cfg, c_in=C_IN),
        f'{CODE_DIR}/weights/{REFINE_RUN}/model_best.pth',
    )
    export(
        RefineNetExport(refine_model),
        (torch.randn(2, C_IN, INPUT_SIZE, INPUT_SIZE), torch.randn(2, C_IN, INPUT_SIZE, INPUT_SIZE)),
        os.path.join(args.out_dir, 'refiner_net.onnx'),
        ['A', 'B'],
        ['trans', 'rot'],
    )

    score_cfg = OmegaConf.load(f'{CODE_DIR}/weights/{SCORE_RUN}/config.yml')
    score_model = load_weights(
        ScoreNetMultiPair(cfg=score_cfg, c_in=C_IN),
        f'{CODE_DIR}/weights/{SCORE_RUN}/model_best.pth',
    )
    export(
        ScoreNetExport(score_model),
        (torch.randn(2, C_IN, INPUT_SIZE, INPUT_SIZE), torch.randn(2, C_IN, INPUT_SIZE, INPUT_SIZE)),
        os.path.join(args.out_dir, 'score_net.onnx'),
        ['A', 'B'],
        ['score_logit'],
    )


if __name__ == '__main__':
    main()
