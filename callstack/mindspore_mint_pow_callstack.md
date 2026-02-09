# MindSpore mint.pow() → CANN aclnnPowTensorTensor 完整调用栈

> 本文档记录 `mindspore.mint.pow()` 到华为 CANN `aclnnPowTensorTensor` 的完整调用流程。

---

## 调用栈概览

```
mindspore.mint.pow(input, exponent)
    ↓ [Python]
pow_ext() [mint/__init__.py -> ops/function/math_func]
    ↓ [C++ PyBoost]
Pyboost_Pow_OP(prim::kPrimPow, ...)
    ↓ [C++ Kernel]
kernel::pyboost::pow() → pow_with_grad()
    ↓ [宏 CREATE_PYBOOST_OP]
OpFactory<Pow>::Get().Create(device_target, stream_id)
    ↓ [工厂模式]
std::make_shared<PowAscend>(...)
    ↓ [虚函数调用]
PowAscend::Call(input, exponent)
    ↓ [宏 LAUNCH_ACLNN]
LAUNCH_ACLNN(aclnnPowTensorTensor, device_context, stream_id, ...)
    ↓ [aclnn_config.yaml:9]
aclnnPowTensorTensor (Ascend NPU 硬件执行)
```

---

## 详细层级说明

### 第 1 层：Python API 入口

**文件**: `mindspore/python/mindspore/mint/__init__.py:211`

```python
from mindspore.ops.function.math_func import pow_ext as pow
```

**文件**: `mindspore/ops/function/math_func.py`

```python
def pow_ext(input, exponent):
    """pow_ext(input, exponent) -> Tensor

    计算输入的指数次幂。
    """
    return PowOP(input, exponent)
```

---

### 第 2 层：C++ PyBoost 调用

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc:10269`

```cpp
PyObject* Pyboost_Pow_OP(const PrimitivePtr &prim,
                         const std::vector<ops::OP_DTYPE>& source_type,
                         const ValuePtr& input,
                         const ValuePtr& exponent) {
  auto op_run_info = PyNativeAlgo::PyBoost::Init_Pyboost(prim);

  auto cast_input_tensor = PyNativeAlgo::PyBoost::CastValuePtrToTensorPtr(input);
  auto cast_exponent_tensor = PyNativeAlgo::PyBoost::CastValuePtrToTensorPtr(exponent);

  auto outputs = kernel::pyboost::pow(cast_input_tensor, cast_exponent_tensor);
  return outputs;
}
```

---

### 第 3 层：kernel::pyboost::pow

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:9220`

```cpp
mindspore::tensor::TensorPtr pow(const mindspore::tensor::TensorPtr &input,
                                 const mindspore::tensor::TensorPtr &exponent) {
  return pow_with_grad(input, exponent);
}

mindspore::tensor::TensorPtr pow_with_grad(const mindspore::tensor::TensorPtr &input,
                                           const mindspore::tensor::TensorPtr &exponent) {
  device::DeviceType device_target;
  if (EnableDispatch()) {
    device_target = get_device(input, exponent);
  } else {
    device_target = GetDeviceTarget();
  }

  OpRunStatus::Get().HeterBarrier(device_target);

  auto op = CREATE_PYBOOST_OP(Pow, device_target);
  auto output = op->Call(input, exponent);

  static auto pow_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().PowGradFuncObj;
  if (pow_grad_func){
    pow_grad_func(op, input, exponent);
  }

  return output;
}
```

---

### 第 4 层：PowAscend::Call

**文件**: `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_3.cc:3022`

```cpp
mindspore::tensor::TensorPtr PowAscend::Call(
    const mindspore::tensor::TensorPtr &input_tensor,
    const mindspore::tensor::TensorPtr &exponent_tensor) {

  InferOutput(input_tensor, exponent_tensor);

  auto op = get_op();

  PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(),
                                input_tensor, exponent_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, op->stream_id(), outputs_);

  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>(
      [op, input_tensor, exponent_tensor, this]() {
        auto device_context = op->device_context();
        const auto &outputs = op->outputs();

        PyBoostUtils::MallocOpInputs(device_context, input_tensor, exponent_tensor);
        PyBoostUtils::MallocOpOutputs(device_context, outputs);

        LAUNCH_ACLNN(aclnnPowTensorTensor, device_context, op->stream_id(),
                     input_tensor, exponent_tensor, outputs[0]);
      }));

  return outputs_[0];
}
```

---

### 第 5 层：LAUNCH_ACLNN 宏

**文件**: `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/aclnn_utils.h`

```cpp
#define LAUNCH_ACLNN(aclnn_api, device_context, stream_id, ...)           \
  do {                                                                    \
    static const std::string aclnn_name = #aclnn_api;  // "aclnnPowTensorTensor" \
    auto return_values = GET_EXECUTOR_FOR_PYBOOST(aclnn_name, __VA_ARGS__);\
    auto ws_size = std::get<0>(return_values);                            \
    auto executor_handle = std::get<1>(return_values);                    \
    auto work_ptr = PyBoostWorkspaceAllocator::GetInstance().Get(ws_size, device_context);\
    auto stream_ptr = device_context->device_res_manager_->GetStream(stream_id);\
    DISPATCH_LAUNCH_KERNEL(device_context, aclnn_name, work_ptr->ptr_,    \
                          ws_size, executor_handle, stream_ptr,           \
                          release_function, update_function);             \
  } while (false)
```

---

### 第 6 层：CANN aclnnPowTensorTensor

**华为 CANN 库接口**:
```cpp
aclnnPowTensorTensor(GetWorkspaceSizeFunc getSizeFunc,
                     RunApiFunc runFunc,
                     aclTensor* input,
                     aclTensor* exponent,
                     aclTensor* output);
```

---

## 反向调用栈（Backward）

### 反向调用栈概览

```
pow_with_grad() [functions.cc]
    ↓
PowGradFuncObj (梯度回调注册)
    ↓
DoGradPow() [auto_grad_impl.cc]
    ↓
DoGradPowInner()
    ↓
REG_BPROP_BUILDER("Pow") [grad_math_ops.cc]
    ↓
BPROP 梯度计算实现
```

---

### 反向第 1 层：梯度回调注册

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:99-102`

在 `pow_with_grad()` 函数中，前向计算完成后会检查并调用注册的梯度函数：

```cpp
static auto pow_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().PowGradFuncObj;
if (pow_grad_func){
  pow_grad_func(op, input, exponent);
}
```

`PowGradFuncObj` 是在 `auto_grad_impl.cc` 中注册的梯度回调函数，用于触发反向传播计算。

---

### 反向第 2 层：DoGradPow - Entry Check Function

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

`DoGradPow` 是 Pow 算子反向传播的入口检查函数，负责验证是否需要计算梯度并进行前置处理。

```cpp
void DoGradPow(const std::shared_ptr<Pow> &op,
               const TensorPtr &input,
               const TensorPtr &exponent) {
  // Entry check and preprocessing for gradient computation
  // Determines if gradient calculation is needed based on input requirements
  DoGradPowInner(op, input, exponent);
}
```

---

### 反向第 3 层：DoGradPowInner - OpGradInfo Construction

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

`DoGradPowInner` 构建 `OpGradInfo` 结构体，将前向算子信息、输入输出张量打包，准备传递给 BPROP 构建器。

```cpp
void DoGradPowInner(const std::shared_ptr<Pow> &op,
                    const TensorPtr &input,
                    const TensorPtr &exponent) {
  // Construct OpGradInfo with:
  // - op->primitive(): the primitive operator
  // - inputs: {input, exponent}
  // - outputs: {op->outputs()[0]}
  // This info is passed to the BPROP builder for gradient computation
}
```

---

### 反向第 4 层：REG_BPROP_BUILDER

**文件**: `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc:2599-2628`

这是 Pow 算子反向传播的核心实现，使用 `REG_BPROP_BUILDER` 宏注册梯度计算逻辑：

```cpp
REG_BPROP_BUILDER("Pow").SetBody(BODYFUNC(ib) {
  const auto &input = ib->GetInput(i0);
  const auto &exponent = ib->GetInput(i1);
  const auto &out = ib->GetInput(i2);
  const auto &dout = ib->GetInput(i3);

  NodePtr grad_input = nullptr;
  NodePtr grad_exponent = nullptr;

  // grad_input = exponent * input^(exponent-1) * dout
  if (input->need_compute_grad_out()) {
    grad_input = ib->Mul(ib->Mul(exponent, ib->Pow(input, ib->SubScalar(exponent, 1))), dout);
  }

  // grad_exponent = out * log(input) * dout (with special handling for input=0)
  if (exponent->need_compute_grad_out()) {
    auto zero = ib->ZerosLike(dout);
    auto log_input = ib->Log(input);
    auto condition = ib->Equal(input, ib->Tensor(0.0, input->dtype()));
    // When input is 0, gradient is 0 (avoid log(0) = -inf)
    grad_exponent = ib->Mul(dout, ib->Select(condition, zero, ib->Mul(out, log_input)));
  }

  return {BinopGradCommon(ib, input, exponent, grad_input, grad_exponent)};
});
```

---

### 反向梯度计算数学原理

对于函数 `output = input^exponent`，其偏导数为：

**1. 对 input 的梯度：**

```
grad_input = d(output) / d(input)
           = exponent * input^(exponent-1) * dout
```

其中 `dout` 是上游传回的梯度。

**2. 对 exponent 的梯度：**

```
grad_exponent = d(output) / d(exponent)
              = input^exponent * log(input) * dout
              = output * log(input) * dout
```

**特殊处理**：当 `input = 0` 时，`log(0)` 为负无穷，此时将梯度置为 0（使用 `Select` 条件判断）。

---

## 关键文件路径速查

| 层级 | 文件路径 |
|------|----------|
| Python API | `mindspore/python/mindspore/mint/__init__.py` |
| PyBoost OP | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc` |
| Kernel 函数 | `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc` |
| Ascend 实现 | `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_3.cc` |
| aclnn 映射配置 | `mindspore/python/mindspore/ops_generate/pyboost/aclnn_config.yaml` |
| 反向定义（梯度函数） | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc` |
| BPROP Builder | `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc` |
