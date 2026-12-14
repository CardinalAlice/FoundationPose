#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
TRTEXEC="${TRTEXEC:-/home/pswaction/TensorRT-10.10.0.31/bin/trtexec}"
ONNX_DIR="${ROOT}/deploy/onnx/artifacts"
ENGINE_DIR="${ROOT}/deploy/cpp/engines"

mkdir -p "${ENGINE_DIR}"

"${TRTEXEC}" \
  --onnx="${ONNX_DIR}/sam2_encoder.onnx" \
  --saveEngine="${ENGINE_DIR}/sam2_encoder_fp16.plan" \
  --fp16 --memPoolSize=workspace:4096

"${TRTEXEC}" \
  --onnx="${ONNX_DIR}/sam2_decoder.onnx" \
  --saveEngine="${ENGINE_DIR}/sam2_decoder_fp16.plan" \
  --fp16 --memPoolSize=workspace:4096
