import os

import numpy as np
import onnxruntime as ort
import torch

_ARTIFACT_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'artifacts')


def _parse_device_id(device):
    if isinstance(device, torch.device):
        device = str(device)
    return int(device.split(':')[1]) if ':' in device else 0


class _ORTModel:
    def __init__(self, path, device='cuda:0', max_batch=64):
        if path is None:
            raise ValueError('ONNX model path is required')
        self.device = str(device)
        self.device_id = _parse_device_id(device)
        self.max_batch = max_batch

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3

        providers = ['CPUExecutionProvider']
        if self.device.startswith('cuda') and 'CUDAExecutionProvider' in ort.get_available_providers():
            providers = [
                ('CUDAExecutionProvider', {
                    'device_id': self.device_id,
                    'arena_extend_strategy': 'kSameAsRequested',
                    'cudnn_conv_algo_search': 'HEURISTIC',
                }),
                'CPUExecutionProvider',
            ]

        self.sess = ort.InferenceSession(path, sess_options=so, providers=providers)
        self.use_gpu = self.sess.get_providers()[0] == 'CUDAExecutionProvider'
        self.input_names = [i.name for i in self.sess.get_inputs()]
        self.output_names = [o.name for o in self.sess.get_outputs()]

    def to(self, device):
        self.device = str(device)
        self.device_id = _parse_device_id(device)
        return self

    def _output_shapes(self, batch):
        raise NotImplementedError

    def _run(self, feeds):
        if not self.use_gpu:
            outs = self.sess.run(None, {name: t.detach().cpu().numpy() for name, t in feeds.items()})
            return [torch.from_numpy(o).to(self.device) for o in outs]

        torch.cuda.current_stream().synchronize()
        binding = self.sess.io_binding()
        for name, tensor in feeds.items():
            tensor = tensor.contiguous()
            binding.bind_input(
                name,
                device_type='cuda',
                device_id=self.device_id,
                element_type=np.float32,
                shape=tuple(tensor.shape),
                buffer_ptr=tensor.data_ptr(),
            )

        batch = feeds[self.input_names[0]].shape[0]
        outputs = []
        for name, shape in zip(self.output_names, self._output_shapes(batch)):
            out = torch.empty(shape, dtype=torch.float32, device=f'cuda:{self.device_id}')
            binding.bind_output(
                name,
                device_type='cuda',
                device_id=self.device_id,
                element_type=np.float32,
                shape=shape,
                buffer_ptr=out.data_ptr(),
            )
            outputs.append(out)

        self.sess.run_with_iobinding(binding)
        return outputs

    def _run_batched(self, feeds):
        batch = feeds[self.input_names[0]].shape[0]
        torch.cuda.empty_cache()
        if batch <= self.max_batch:
            return self._run(feeds)

        chunks = None
        for start in range(0, batch, self.max_batch):
            chunk = {name: t[start:start + self.max_batch] for name, t in feeds.items()}
            outputs = self._run(chunk)
            if chunks is None:
                chunks = [[] for _ in outputs]
            for i, out in enumerate(outputs):
                chunks[i].append(out)
        return [torch.cat(outs, dim=0) for outs in chunks]


class ORTRefineModel(_ORTModel):
    def __init__(self, onnx_path=os.path.join(_ARTIFACT_DIR, 'refiner_net.onnx'), device='cuda:0', max_batch=64):
        super().__init__(onnx_path, device, max_batch)

    def _output_shapes(self, batch):
        return [(batch, 3), (batch, 3)]

    def __call__(self, A, B):
        trans, rot = self._run_batched({'A': A, 'B': B})
        return {'trans': trans, 'rot': rot}


class ORTScoreModel(_ORTModel):
    def __init__(self, onnx_path=os.path.join(_ARTIFACT_DIR, 'score_net.onnx'), device='cuda:0'):
        super().__init__(onnx_path, device)

    def _output_shapes(self, batch):
        return [(batch,)]

    def __call__(self, A, B, L=None):
        # ScoreNet attends across all candidate pairs, so the batch must not be chunked.
        torch.cuda.empty_cache()
        (score,) = self._run({'A': A, 'B': B})
        return {'score_logit': score}
