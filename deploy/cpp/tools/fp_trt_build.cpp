#include <NvInfer.h>
#include <NvOnnxParser.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

#include "trt_logger.h"

namespace {

void usage(const char* exe) {
  std::fprintf(stderr,
               "usage: %s <model.onnx> <engine.plan> <min_batch> <opt_batch> <max_batch> "
               "[--fp16|--fp32] [--workspace_mb N]\n",
               exe);
}

void print_parser_errors(const nvonnxparser::IParser& parser) {
  for (int32_t i = 0; i < parser.getNbErrors(); ++i) {
    const auto* err = parser.getError(i);
    std::fprintf(stderr, "parser error: %s (%s:%d)\n", err->desc(), err->file(), err->line());
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 6) {
    usage(argv[0]);
    return 2;
  }

  try {
    const std::string onnx_path = argv[1];
    const std::string plan_path = argv[2];
    const int32_t min_batch = std::atoi(argv[3]);
    const int32_t opt_batch = std::atoi(argv[4]);
    const int32_t max_batch = std::atoi(argv[5]);
    if (min_batch <= 0 || opt_batch < min_batch || max_batch < opt_batch) {
      throw std::runtime_error("invalid batch range");
    }

    bool fp16 = false;
    size_t workspace_mb = 5120;
    for (int i = 6; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--fp16") {
        fp16 = true;
      } else if (arg == "--fp32") {
        fp16 = false;
      } else if (arg == "--workspace_mb") {
        if (i + 1 >= argc) throw std::runtime_error("--workspace_mb requires a value");
        workspace_mb = static_cast<size_t>(std::atoi(argv[++i]));
      } else {
        throw std::runtime_error("unknown argument: " + arg);
      }
    }

    TrtLogger logger;
    std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger));
    if (!builder) throw std::runtime_error("createInferBuilder failed");
    std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0U));
    if (!network) throw std::runtime_error("createNetworkV2 failed");
    std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, logger));
    if (!parser) throw std::runtime_error("createParser failed");

    if (!parser->parseFromFile(onnx_path.c_str(), static_cast<int32_t>(nvinfer1::ILogger::Severity::kWARNING))) {
      print_parser_errors(*parser);
      throw std::runtime_error("failed to parse " + onnx_path);
    }

    std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
    if (!config) throw std::runtime_error("createBuilderConfig failed");
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, workspace_mb * 1024 * 1024);
    if (fp16) config->setFlag(nvinfer1::BuilderFlag::kFP16);

    nvinfer1::IOptimizationProfile* profile = builder->createOptimizationProfile();
    if (!profile) throw std::runtime_error("createOptimizationProfile failed");
    for (int32_t i = 0; i < network->getNbInputs(); ++i) {
      const auto* input = network->getInput(i);
      nvinfer1::Dims dims = input->getDimensions();
      if (dims.nbDims < 1) throw std::runtime_error("input has no batch dimension");
      const char* name = input->getName();
      dims.d[0] = min_batch;
      if (!profile->setDimensions(name, nvinfer1::OptProfileSelector::kMIN, dims)) {
        throw std::runtime_error("failed to set MIN profile for " + std::string(name));
      }
      dims.d[0] = opt_batch;
      if (!profile->setDimensions(name, nvinfer1::OptProfileSelector::kOPT, dims)) {
        throw std::runtime_error("failed to set OPT profile for " + std::string(name));
      }
      dims.d[0] = max_batch;
      if (!profile->setDimensions(name, nvinfer1::OptProfileSelector::kMAX, dims)) {
        throw std::runtime_error("failed to set MAX profile for " + std::string(name));
      }
    }
    if (config->addOptimizationProfile(profile) < 0) {
      throw std::runtime_error("addOptimizationProfile failed");
    }

    std::printf("building %s (%s, batch %d/%d/%d, workspace %zu MB)...\n", onnx_path.c_str(),
                fp16 ? "FP16" : "FP32", min_batch, opt_batch, max_batch, workspace_mb);
    std::unique_ptr<nvinfer1::IHostMemory> serialized(builder->buildSerializedNetwork(*network, *config));
    if (!serialized) throw std::runtime_error("buildSerializedNetwork failed");

    std::ofstream out(plan_path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + plan_path);
    out.write(static_cast<const char*>(serialized->data()), static_cast<std::streamsize>(serialized->size()));
    out.close();

    std::printf("saved %s (%.1f MB)\n", plan_path.c_str(), serialized->size() / 1e6);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
