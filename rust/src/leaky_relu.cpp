#include <torch/torch.h>
#include <torch/csrc/jit/passes/tensorexpr_fuser.h>
#include <torch/csrc/jit/runtime/graph_executor.h>
#include <torch/csrc/jit/python/update_graph_executor_opt.h>
#include <c10/core/InferenceMode.h>

extern "C" {

void *ee_leaky_relu_02(const void *tensor) {
  const auto &t = *static_cast<const torch::Tensor *>(tensor);
  auto out = torch::leaky_relu(t, 0.2);
  return new torch::Tensor(out);
}

void ee_leaky_relu_02_(void *tensor) {
  auto &t = *static_cast<torch::Tensor *>(tensor);
  at::leaky_relu_(t, 0.2);
}

void *ee_inference_begin() {
  return new c10::InferenceMode(true);
}

void ee_inference_end(void *guard) {
  delete static_cast<c10::InferenceMode *>(guard);
}

void ee_disable_texpr_fuser() {
  torch::jit::setTensorExprFuserEnabled(false);
}

void ee_enable_jit_optimizations() {
  torch::jit::getProfilingMode() = true;
  torch::jit::getExecutorMode() = true;
  torch::jit::setGraphExecutorOptimize(true);
  torch::jit::setTensorExprFuserEnabled(true);
}

}

