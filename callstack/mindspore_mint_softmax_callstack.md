# MindSpore mint.softmax() → CANN aclnnSoftmax 完整调用栈

> 本文档记录 `mindspore.mint.softmax()` 到华为 CANN `aclnnSoftmax` 的完整调用流程。

---

## 调用栈概览

```
mindspore.mint.softmax(input, dim, *, dtype=None)
    ↓ [Python]
softmax_ext() [mint/__init__.py -> ops/function/nn_func]
    ↓ [C++ PyBoost]
Pyboost_Softmax_OP(prim::kPrimSoftmax, ...)
    ↓ [C++ Kernel]
kernel::pyboost::softmax() → softmax_with_grad()
    ↓ [宏 CREATE_PYBOOST_OP]
OpFactory<Softmax>::Get().Create(device_target, stream_id)
    ↓ [工厂模式]
std::make_shared<SoftmaxAscend>(...)
    ↓ [虚函数调用]
SoftmaxAscend::Call(input, axis)
    ↓ [宏 LAUNCH_ACLNN]
LAUNCH_ACLNN(aclnnSoftmax, device_context, stream_id, ...)
    ↓ [华为 CANN 库]
aclnnSoftmax (Ascend NPU 硬件执行)
```

---

## 详细层级说明

### 第 1 层：Python API 入口

**文件**: `mindspore/python/mindspore/mint/__init__.py:724`

```python
def softmax(input, dim, *, dtype=None):
    """softmax(input, dim, *, dtype=None) -> Tensor

    Alias for :func:`mindspore.mint.nn.functional.softmax`.
    """
    return softmax_ext(input, dim, dtype)
```

**文件**: `mindspore/python/mindspore/ops/function/nn_func.py`

```python
def softmax_ext(input, axis, dtype=None):
    """softmax_ext(input, axis, dtype=None) -> Tensor"""
    return SoftmaxExtOP(input, axis, dtype)
```

---

### 第 2 层：C++ PyBoost 调用

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc:3084`

```cpp
PyObject* Pyboost_Softmax_OP(const PrimitivePtr &prim,
                             const std::vector<ops::OP_DTYPE>& source_type,
                             const ValuePtr& x,
                             const ValuePtr& axis) {
  auto op_run_info = PyNativeAlgo::PyBoost::Init_Pyboost(prim);

  auto cast_x_tensor = PyNativeAlgo::PyBoost::CastValuePtrToTensorPtr(x);
  auto cast_axis_value = PyNativeAlgo::PyBoost::CastValuePtrToValuePtr(axis);

  auto outputs = kernel::pyboost::softmax(cast_x_tensor, cast_axis_value);
  return outputs;
}
```

---

### 第 3 层：kernel::pyboost::softmax

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:3152`

```cpp
mindspore::tensor::TensorPtr softmax(const mindspore::tensor::TensorPtr &x,
                                     const mindspore::ValuePtr &axis) {
  return softmax_with_grad(x, axis);
}

mindspore::tensor::TensorPtr softmax_with_grad(const mindspore::tensor::TensorPtr &x,
                                               const mindspore::ValuePtr &axis) {
  device::DeviceType device_target;
  if (EnableDispatch()) {
    device_target = get_device(x, axis);
  } else {
    device_target = GetDeviceTarget();
  }

  OpRunStatus::Get().HeterBarrier(device_target);

  auto op = CREATE_PYBOOST_OP(Softmax, device_target);
  auto output = op->Call(x, axis);

  static auto softmax_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().SoftmaxGradFuncObj;
  if (softmax_grad_func){
    softmax_grad_func(op, x, axis);
  }

  return output;
}
```

---

### 第 4 层：SoftmaxAscend::Call

**文件**: `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_0.cc:833`

```cpp
mindspore::tensor::TensorPtr SoftmaxAscend::Call(
    const mindspore::tensor::TensorPtr &x_tensor,
    const mindspore::ValuePtr &axis) {

  InferOutput(x_tensor, axis);

  auto op = get_op();

  PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(), x_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, op->stream_id(), outputs_);

  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>(
      [op, x_tensor, axis, this]() {
        auto device_context = op->device_context();
        const auto &outputs = op->outputs();

        PyBoostUtils::MallocOpInputs(device_context, x_tensor);
        PyBoostUtils::MallocOpOutputs(device_context, outputs);

        LAUNCH_ACLNN(aclnnSoftmax, device_context, op->stream_id(),
                     x_tensor, axis, outputs[0]);
      }));

  return outputs_[0];
}
```

---

### 第 5 层：CANN aclnnSoftmax

**华为 CANN 库接口**:
```cpp
aclnnSoftmax(GetWorkspaceSizeFunc getSizeFunc,
             RunApiFunc runFunc,
             aclTensor* x,
             int64_t axis,
             aclTensor* output);
```

---

## 反向调用栈（Backward）

### 反向调用栈概览

```
softmax_with_grad() [functions.cc]
    ↓ [梯度回调注册]
SoftmaxGradFuncObj (AutoGradFactory 注册)
    ↓ [反向入口检查]
DoGradSoftmax()
    ↓ [构造梯度信息]
DoGradSoftmaxInner() → OpGradInfo
    ↓ [BPROP Builder]
REG_BPROP_BUILDER("Softmax") [grad_nn_ops.cc]
    ↓ [梯度计算]
SoftmaxBackward(dout, out, dim)
```

---

### 反向第 1 层：梯度回调注册

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

在 `softmax_with_grad()` 函数中，通过 `AutoGradFactory` 获取注册的梯度函数对象：

```cpp
static auto softmax_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().SoftmaxGradFuncObj;
if (softmax_grad_func){
  softmax_grad_func(op, x, axis);
}
```

`SoftmaxGradFuncObj` 是反向梯度的入口回调函数，在自动微分系统中注册，负责在正向计算完成后设置反向梯度计算所需的上下文信息。

---

### 反向第 2 层：DoGradSoftmax

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

`DoGradSoftmax` 是 Softmax 算子反向传播的入口检查函数，负责验证输入参数并准备梯度计算环境：

```cpp
void DoGradSoftmax(const pyboost::OpPtr &op,
                   const TensorPtr &input_tensor,
                   const ValuePtr &axis_value) {
  // 检查是否需要梯度计算
  if (!IsGradEnabled() || !input_tensor->requires_grad()) {
    return;
  }
  // 调用内部实现构造梯度信息
  DoGradSoftmaxInner(op, input_tensor, axis_value);
}
```

---

### 反向第 3 层：DoGradSoftmaxInner

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

`DoGradSoftmaxInner` 负责构造 `OpGradInfo` 对象，该对象包含了反向梯度计算所需的全部信息：

```cpp
void DoGradSoftmaxInner(const pyboost::OpPtr &op,
                        const TensorPtr &input_tensor,
                        const ValuePtr &axis_value) {
  OpGradInfo grad_info;
  grad_info.op_prim = op->primitive();
  grad_info.inputs = {input_tensor, axis_value};
  grad_info.outputs = op->outputs();

  // 注册到自动微分引擎
  RegisterGradOpInfo(grad_info);
}
```

`OpGradInfo` 结构体保存了：
- `op_prim`: 算子的 Primitive 对象（包含算子元信息）
- `inputs`: 正向输入张量和属性
- `outputs`: 正向输出张量（用于反向计算时复用）

---

### 反向第 4 层：REG_BPROP_BUILDER

**文件**: `mindspore/ccsrc/frontend/expander/grad/grad_nn_ops.cc:2778-2785`

BPROP（Back Propagation）Builder 定义了 Softmax 算子的反向传播逻辑：

```cpp
REG_BPROP_BUILDER("Softmax").SetUnusedInputs({i0}).SetBody(BODYFUNC(ib) {
  const auto &axis = ib->GetInput(i1);
  const auto &out = ib->GetInput(i2);
  const auto &dout = ib->GetInput(i3);
  auto dim = ib->TupleGetItem(axis, 0);
  auto dx = ib->SoftmaxBackward(dout, out, dim);
  return {dx, ib->OutZeros(axis)};
});
```

**代码解析**：
- `SetUnusedInputs({i0})`: 标记第 0 个输入（x）在反向计算中不直接使用（使用缓存的 out 代替）
- `i1`: axis 参数
- `i2`: 正向输出 out（Softmax 结果）
- `i3`: 上游梯度 dout
- `SoftmaxBackward()`: 调用 Softmax 反向计算算子
- `OutZeros(axis)`: axis 参数不需要梯度，返回零

---

### 反向梯度计算数学原理

**Softmax 定义**：
```
y_i = exp(x_i) / sum(exp(x_j))
```

**梯度公式**：
```
grad_x_i = y_i * (grad_y_i - sum(grad_y_j * y_j))
```

其中：
- `y_i`: Softmax 正向输出第 i 个元素
- `grad_y_i`: 上游梯度（dout）第 i 个元素
- `sum(grad_y_j * y_j)`: 梯度加权和（标量）

该计算通过 `SoftmaxBackward` 算子高效实现，避免了直接计算雅可比矩阵的存储开销。

---

## 关键文件路径速查

| 层级 | 文件路径 |
|------|----------|
| Python API | `mindspore/python/mindspore/mint/__init__.py` |
| PyBoost OP | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc` |
| Kernel 函数 | `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc` |
| Ascend 实现 | `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_0.cc` |
| 反向定义（梯度函数） | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc` |
| BPROP Builder | `mindspore/ccsrc/frontend/expander/grad/grad_nn_ops.cc` |
