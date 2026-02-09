# MindSpore mint.transpose() → CANN aclnnPermute 完整调用栈

> 本文档记录 `mindspore.mint.transpose()` 到华为 CANN `aclnnPermute` 的完整调用流程。

---

## 调用栈概览

```
mindspore.mint.transpose(input, dim0, dim1)
    ↓ [Python]
transpose_ext_view() [mint/__init__.py -> ops/auto_generate]
    ↓ [C++ PyBoost]
Pyboost_Transpose_OP(prim::kPrimTranspose, ...)
    ↓ [C++ Kernel]
kernel::pyboost::transpose() 或 transpose_ext_view()
    ↓ [宏 CREATE_PYBOOST_OP]
OpFactory<Transpose>::Get().Create(device_target, stream_id)
    ↓ [工厂模式]
std::make_shared<TransposeAscend>(...)
    ↓ [虚函数调用]
TransposeAscend::Call(input, dims)
    ↓ [宏 LAUNCH_ACLNN]
LAUNCH_ACLNN(aclnnPermute, device_context, stream_id, ...)
    ↓ [aclnn_config.yaml:45]
aclnnPermute (Ascend NPU 硬件执行)
```

---

## 详细层级说明

### 第 1 层：Python API 入口

**文件**: `mindspore/python/mindspore/mint/__init__.py:69`

```python
from mindspore.ops.auto_generate import transpose_ext_view as transpose
```

---

### 第 2 层：C++ PyBoost 调用

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc:10795`

```cpp
PyObject* Pyboost_Transpose_OP(const PrimitivePtr &prim,
                               const std::vector<ops::OP_DTYPE>& source_type,
                               const ValuePtr& input,
                               const ValuePtr& perm) {
  auto op_run_info = PyNativeAlgo::PyBoost::Init_Pyboost(prim);

  auto cast_input_tensor = PyNativeAlgo::PyBoost::CastValuePtrToTensorPtr(input);
  auto cast_perm_value = PyNativeAlgo::PyBoost::CastValuePtrToValuePtr(perm);

  auto outputs = kernel::pyboost::transpose(cast_input_tensor, cast_perm_value);
  return outputs;
}
```

---

### 第 3 层：kernel::pyboost::transpose

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:9668`

```cpp
mindspore::tensor::TensorPtr transpose(const mindspore::tensor::TensorPtr &input,
                                       const mindspore::ValuePtr &perm) {
  device::DeviceType device_target;
  if (EnableDispatch()) {
    device_target = get_device(input, perm);
  } else {
    device_target = GetDeviceTarget();
  }

  OpRunStatus::Get().HeterBarrier(device_target);

  auto op = CREATE_PYBOOST_OP(Transpose, device_target);
  auto output = op->Call(input, perm);

  return output;
}
```

---

### 第 4 层：TransposeAscend::Call

**文件**: `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_4.cc`

```cpp
mindspore::tensor::TensorPtr TransposeAscend::Call(
    const mindspore::tensor::TensorPtr &input_tensor,
    const mindspore::ValuePtr &perm) {

  InferOutput(input_tensor, perm);

  auto op = get_op();

  PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(), input_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, op->stream_id(), outputs_);

  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>(
      [op, input_tensor, perm, this]() {
        auto device_context = op->device_context();
        const auto &outputs = op->outputs();

        PyBoostUtils::MallocOpInputs(device_context, input_tensor);
        PyBoostUtils::MallocOpOutputs(device_context, outputs);

        LAUNCH_ACLNN(aclnnPermute, device_context, op->stream_id(),
                     input_tensor, perm, outputs[0]);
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
    static const std::string aclnn_name = #aclnn_api;  // "aclnnPermute"  \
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

### 第 6 层：CANN aclnnPermute

**华为 CANN 库接口**:
```cpp
aclnnPermute(GetWorkspaceSizeFunc getSizeFunc,
             RunApiFunc runFunc,
             aclTensor* input,
             aclIntArray* dims,
             aclTensor* output);
```

---

## 关键文件路径速查

| 层级 | 文件路径 |
|------|----------|
| Python API | `mindspore/python/mindspore/mint/__init__.py` |
| PyBoost OP | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc` |
| Kernel 函数 | `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc` |
| Ascend 实现 | `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_4.cc` |
| aclnn 映射配置 | `mindspore/python/mindspore/ops_generate/pyboost/aclnn_config.yaml` |
