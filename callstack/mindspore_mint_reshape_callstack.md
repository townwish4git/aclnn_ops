# MindSpore mint.reshape() → CANN aclnnReshape 完整调用栈

> 本文档记录 `mindspore.mint.reshape()` 到华为 CANN `aclnnReshape` 的完整调用流程。

---

## 调用栈概览

```
mindspore.mint.reshape(input, shape)
    ↓ [Python]
reshape() [ops/functional]
    ↓ [C++ PyBoost]
Pyboost_Reshape_OP(prim::kPrimReshape, ...)
    ↓ [C++ Kernel]
kernel::pyboost::reshape()
    ↓ [宏 CREATE_PYBOOST_OP]
OpFactory<Reshape>::Get().Create(device_target, stream_id)
    ↓ [工厂模式]
std::make_shared<ReshapeAscend>(...)
    ↓ [虚函数调用]
ReshapeAscend::Call(input, shape)
    ↓ [宏 LAUNCH_ACLNN]
LAUNCH_ACLNN(aclnnReshape, device_context, stream_id, ...)
    ↓ [华为 CANN 库]
aclnnReshape (Ascend NPU 硬件执行)
```

---

## 详细层级说明

### 第 1 层：Python API 入口

**文件**: `mindspore/python/mindspore/mint/__init__.py:1495`

```python
def reshape(input, shape):
    """reshape(input, shape) -> Tensor

    Reshape the input tensor based on the given shape.
    """
    return mindspore.ops.function.array_func.reshape(input, shape)
```

---

### 第 2 层：C++ PyBoost 调用

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc:956`

```cpp
PyObject* Pyboost_Reshape_OP(const PrimitivePtr &prim,
                             const std::vector<ops::OP_DTYPE>& source_type,
                             const ValuePtr& input,
                             const ValuePtr& shape) {
  auto op_run_info = PyNativeAlgo::PyBoost::Init_Pyboost(prim);

  auto cast_input_tensor = PyNativeAlgo::PyBoost::CastValuePtrToTensorPtr(input);
  auto cast_shape_value = PyNativeAlgo::PyBoost::CastValuePtrToValuePtr(shape);

  auto outputs = kernel::pyboost::reshape(cast_input_tensor, cast_shape_value);
  return outputs;
}
```

---

### 第 3 层：kernel::pyboost::reshape

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:1349`

```cpp
mindspore::tensor::TensorPtr reshape(const mindspore::tensor::TensorPtr &input,
                                     const mindspore::ValuePtr &shape) {
  device::DeviceType device_target;
  if (EnableDispatch()) {
    device_target = get_device(input, shape);
  } else {
    device_target = GetDeviceTarget();
  }

  OpRunStatus::Get().HeterBarrier(device_target);

  auto op = CREATE_PYBOOST_OP(Reshape, device_target);
  auto output = op->Call(input, shape);

  return output;
}
```

---

### 第 4 层：ReshapeAscend::Call

**文件**: `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_4.cc`

```cpp
mindspore::tensor::TensorPtr ReshapeAscend::Call(
    const mindspore::tensor::TensorPtr &input_tensor,
    const mindspore::ValuePtr &shape) {

  InferOutput(input_tensor, shape);

  auto op = get_op();

  PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(), input_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, op->stream_id(), outputs_);

  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>(
      [op, input_tensor, shape, this]() {
        auto device_context = op->device_context();
        const auto &outputs = op->outputs();

        PyBoostUtils::MallocOpInputs(device_context, input_tensor);
        PyBoostUtils::MallocOpOutputs(device_context, outputs);

        LAUNCH_ACLNN(aclnnReshape, device_context, op->stream_id(),
                     input_tensor, shape, outputs[0]);
      }));

  return outputs_[0];
}
```

---

### 第 5 层：CANN aclnnReshape

**华为 CANN 库接口**:
```cpp
aclnnReshape(GetWorkspaceSizeFunc getSizeFunc,
             RunApiFunc runFunc,
             aclTensor* input,
             aclIntArray* shape,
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
