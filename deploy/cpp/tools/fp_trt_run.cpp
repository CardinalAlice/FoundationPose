#include <cuda_runtime_api.h>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "trt_runner.h"

namespace {

struct DeviceBuffer {
  void* ptr = nullptr;
  explicit DeviceBuffer(size_t bytes) {
    cudaError_t err = cudaMalloc(&ptr, bytes);
    if (err != cudaSuccess) throw std::runtime_error(std::string("cudaMalloc: ") + cudaGetErrorString(err));
  }
  ~DeviceBuffer() { if (ptr) cudaFree(ptr); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept : ptr(other.ptr) { other.ptr = nullptr; }
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      if (ptr) cudaFree(ptr);
      ptr = other.ptr;
      other.ptr = nullptr;
    }
    return *this;
  }
};

size_t file_size_bytes(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open input file: " + path);
  return static_cast<size_t>(f.tellg());
}

std::vector<float> read_floats(const std::string& path) {
  size_t bytes = file_size_bytes(path);
  std::vector<float> data(bytes / sizeof(float));
  std::ifstream f(path, std::ios::binary);
  if (!f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)))) {
    throw std::runtime_error("cannot read input file: " + path);
  }
  return data;
}

void write_output(const std::string& dir, const std::string& name, const float* data, const nvinfer1::Dims& shape) {
  std::string base = dir + "/" + name;
  {
    std::ofstream f(base + ".bin", std::ios::binary);
    f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(fp::volume(shape) * sizeof(float)));
  }
  {
    std::ofstream f(base + ".shape");
    f << fp::dims_to_string(shape);
  }
}

void usage(const char* exe) {
  std::fprintf(stderr, "usage: %s <engine.plan> <A.bin> <B.bin> <output_dir>\n", exe);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) {
    usage(argv[0]);
    return 2;
  }

  try {
    const std::string engine_path = argv[1];
    const std::string input_paths[2] = {argv[2], argv[3]};
    const std::string out_dir = argv[4];

    fp::TrtRunner runner(engine_path);
    std::vector<const fp::TensorDesc*> inputs;
    std::vector<const fp::TensorDesc*> outputs;
    for (const auto& t : runner.tensors()) {
      if (t.dtype != nvinfer1::DataType::kFLOAT) {
        throw std::runtime_error("only float32 tensors are supported: " + t.name);
      }
      (t.is_input ? inputs : outputs).push_back(&t);
    }
    if (inputs.size() != 2) throw std::runtime_error("expected exactly 2 inputs");
    if (outputs.empty()) throw std::runtime_error("engine has no outputs");

    int batch = -1;
    std::vector<size_t> elems_per_sample;
    for (size_t i = 0; i < inputs.size(); ++i) {
      nvinfer1::Dims dims = inputs[i]->dims;
      if (dims.nbDims < 1 || dims.d[0] != -1) {
        throw std::runtime_error("expected dynamic batch for input " + inputs[i]->name);
      }
      size_t per = 1;
      for (int32_t d = 1; d < dims.nbDims; ++d) per *= static_cast<size_t>(dims.d[d]);
      size_t bytes = file_size_bytes(input_paths[i]);
      if (bytes % (per * sizeof(float)) != 0) {
        throw std::runtime_error("input file size is not a multiple of the sample size: " + input_paths[i]);
      }
      int cur_batch = static_cast<int>(bytes / (per * sizeof(float)));
      if (batch >= 0 && cur_batch != batch) throw std::runtime_error("input batch mismatch");
      batch = cur_batch;
      elems_per_sample.push_back(per);
    }
    if (batch <= 0) throw std::runtime_error("empty input");

    std::vector<DeviceBuffer> dev_inputs;
    for (size_t i = 0; i < inputs.size(); ++i) {
      nvinfer1::Dims dims = inputs[i]->dims;
      dims.d[0] = batch;
      runner.set_input_shape(inputs[i]->name, dims);
      std::vector<float> host = read_floats(input_paths[i]);
      if (host.size() != static_cast<size_t>(batch) * elems_per_sample[i]) {
        throw std::runtime_error("input size mismatch: " + input_paths[i]);
      }
      dev_inputs.emplace_back(host.size() * sizeof(float));
      cudaMemcpy(dev_inputs.back().ptr, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice);
      runner.set_address(inputs[i]->name, dev_inputs.back().ptr);
    }

    std::vector<nvinfer1::Dims> out_shapes;
    std::vector<DeviceBuffer> dev_outputs;
    for (const auto* out : outputs) {
      nvinfer1::Dims shape = runner.tensor_shape(out->name);
      for (int32_t d = 0; d < shape.nbDims; ++d) {
        if (shape.d[d] < 0) throw std::runtime_error("unresolved output shape for " + out->name);
      }
      size_t bytes = fp::volume(shape) * sizeof(float);
      dev_outputs.emplace_back(bytes);
      out_shapes.push_back(shape);
      runner.set_address(out->name, dev_outputs.back().ptr);
    }

    auto t0 = std::chrono::steady_clock::now();
    runner.infer();
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    for (size_t i = 0; i < outputs.size(); ++i) {
      std::vector<float> host(fp::volume(out_shapes[i]));
      cudaMemcpy(host.data(), dev_outputs[i].ptr, host.size() * sizeof(float), cudaMemcpyDeviceToHost);
      write_output(out_dir, outputs[i]->name, host.data(), out_shapes[i]);
    }

    std::printf("batch=%d infer_ms=%.3f\n", batch, ms);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
