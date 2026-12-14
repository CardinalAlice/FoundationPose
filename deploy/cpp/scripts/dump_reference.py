import os
import sys

import numpy as np
import torch

CODE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
sys.path.insert(0, CODE_DIR)

from deploy.onnx.model_loaders import load_refine_model, load_score_model, score_forward

INPUT_SIZE = 160
C_IN = 6


def save(name, arr, out_dir):
    arr = arr.astype(np.float32)
    arr.tofile(os.path.join(out_dir, name + '.bin'))
    with open(os.path.join(out_dir, name + '.shape'), 'w') as f:
        f.write(' '.join(str(x) for x in arr.shape))


def main():
    data_dir, mode, batch = sys.argv[1], sys.argv[2], int(sys.argv[3])
    A = np.fromfile(os.path.join(data_dir, 'A.bin'), dtype=np.float32).reshape(batch, C_IN, INPUT_SIZE, INPUT_SIZE)
    B = np.fromfile(os.path.join(data_dir, 'B.bin'), dtype=np.float32).reshape(batch, C_IN, INPUT_SIZE, INPUT_SIZE)

    if mode == 'refiner':
        model = load_refine_model('cpu')
        with torch.inference_mode():
            out = model(torch.from_numpy(A), torch.from_numpy(B))
        save('trans', out['trans'].numpy(), data_dir)
        save('rot', out['rot'].numpy(), data_dir)
    elif mode == 'score':
        model = load_score_model('cpu')
        with torch.inference_mode():
            out = score_forward(model, torch.from_numpy(A), torch.from_numpy(B))
        save('score_logit', out.numpy().reshape(batch), data_dir)
    else:
        raise ValueError(mode)


if __name__ == '__main__':
    main()
