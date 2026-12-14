#pragma once

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <memory>
#include <string>
#include <vector>

#include "trt_logger.h"

namespace fp {

struct TensorDesc {
  std::string name;
  nvinfer1::Dims dims;
  nvinfer1::DataType dtype;
  bool is_input;
};

class TrtRunner {
 public:
  explicit TrtRunner(const std::string& engine_path, int device_id = 0);
  ~TrtRunner();

  TrtRunner(const TrtRunner&) = delete;
  TrtRunner& operator=(const TrtRunner&) = delete;

  const std::vector<TensorDesc>& tensors() const { return tensors_; }
  const TensorDesc& tensor(const std::string& name) const;

  void set_input_shape(const std::string& name, const nvinfer1::Dims& dims);
  nvinfer1::Dims tensor_shape(const std::string& name) const;
  void set_address(const std::string& name, void* ptr);
  void infer(cudaStream_t stream = nullptr);

 private:
  TrtLogger logger_;
  int device_id_;
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  std::vector<TensorDesc> tensors_;
};

size_t volume(const nvinfer1::Dims& dims);
std::string dims_to_string(const nvinfer1::Dims& dims);

}  // namespace fp
