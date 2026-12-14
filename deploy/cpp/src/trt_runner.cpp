#include "trt_runner.h"

#include <fstream>
#include <sstream>
#include <stdexcept>

namespace fp {
namespace {

void cuda_check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
  }
}

std::vector<char> read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open engine file: " + path);
  std::streamsize size = f.tellg();
  f.seekg(0, std::ios::beg);
  std::vector<char> data(size);
  if (!f.read(data.data(), size)) throw std::runtime_error("cannot read engine file: " + path);
  return data;
}

}  // namespace

size_t volume(const nvinfer1::Dims& dims) {
  size_t v = 1;
  for (int32_t i = 0; i < dims.nbDims; ++i) {
    if (dims.d[i] < 0) return 0;
    v *= static_cast<size_t>(dims.d[i]);
  }
  return v;
}

std::string dims_to_string(const nvinfer1::Dims& dims) {
  std::ostringstream os;
  for (int32_t i = 0; i < dims.nbDims; ++i) {
    if (i) os << ' ';
    os << dims.d[i];
  }
  return os.str();
}

TrtRunner::TrtRunner(const std::string& engine_path, int device_id) : device_id_(device_id) {
  cuda_check(cudaSetDevice(device_id_), "cudaSetDevice");

  std::vector<char> blob = read_file(engine_path);
  runtime_.reset(nvinfer1::createInferRuntime(logger_));
  if (!runtime_) throw std::runtime_error("createInferRuntime failed");
  engine_.reset(runtime_->deserializeCudaEngine(blob.data(), blob.size()));
  if (!engine_) throw std::runtime_error("deserializeCudaEngine failed: " + engine_path);
  context_.reset(engine_->createExecutionContext());
  if (!context_) throw std::runtime_error("createExecutionContext failed");

  for (int32_t i = 0; i < engine_->getNbIOTensors(); ++i) {
    char const* name = engine_->getIOTensorName(i);
    TensorDesc desc;
    desc.name = name;
    desc.dims = engine_->getTensorShape(name);
    desc.dtype = engine_->getTensorDataType(name);
    desc.is_input = engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT;
    tensors_.push_back(desc);
  }
}

TrtRunner::~TrtRunner() = default;

const TensorDesc& TrtRunner::tensor(const std::string& name) const {
  for (const auto& t : tensors_) {
    if (t.name == name) return t;
  }
  throw std::runtime_error("unknown tensor: " + name);
}

void TrtRunner::set_input_shape(const std::string& name, const nvinfer1::Dims& dims) {
  if (!context_->setInputShape(name.c_str(), dims)) {
    throw std::runtime_error("setInputShape failed for " + name + " (" + dims_to_string(dims) + ")");
  }
}

nvinfer1::Dims TrtRunner::tensor_shape(const std::string& name) const {
  return context_->getTensorShape(name.c_str());
}

void TrtRunner::set_address(const std::string& name, void* ptr) {
  if (!context_->setTensorAddress(name.c_str(), ptr)) {
    throw std::runtime_error("setTensorAddress failed for " + name);
  }
}

void TrtRunner::infer(cudaStream_t stream) {
  if (!context_->enqueueV3(stream)) {
    throw std::runtime_error("enqueueV3 failed");
  }
  cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
}

}  // namespace fp
