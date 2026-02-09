# MindSpore mint.sqrt() → CANN aclnnSqrt 完整调用栈

> 本文档记录 `mindspore.mint.sqrt()` 到华为 CANN `aclnnSqrt` 的完整调用流程。

---

## 调用栈概览

```
mindspore.mint.sqrt(input)
    ↓ [Python]
sqrt() [ops/auto_generate]
    ↓ [C++ PyBoost]
Pyboost_Sqrt_OP(prim::kPrimSqrt, ...)
    ↓ [C++ Kernel]
kernel::pyboost::sqrt() → sqrt_with_grad()
    ↓ [宏 CREATE_PYBOOST_OP]
OpFactory<Sqrt>::Get().Create(device_target, stream_id)
    ↓ [工厂模式]
std::make_shared<SqrtAscend>(...)
    ↓ [虚函数调用]
SqrtAscend::Call(x)
    ↓ [宏 LAUNCH_ACLNN]
LAUNCH_ACLNN(aclnnSqrt, device_context, stream_id, ...)
    ↓ [华为 CANN 库]
aclnnSqrt (Ascend NPU 硬件执行)
```

---

## 详细层级说明

### 第 1 层：Python API 入口

**文件**: `mindspore/python/mindspore/mint/__init__.py:1127`

```python
def sqrt(input):
    """sqrt(input) -> Tensor

    Returns sqrt of a tensor element-wise.
    """
    return ops.auto_generate.sqrt(input)
```

---

### 第 2 层：C++ PyBoost 调用

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc:15401`

```cpp
PyObject* Pyboost_Sqrt_OP(const PrimitivePtr &prim,
                          const std::vector<ops::OP_DTYPE>& source_type,
                          const ValuePtr& x) {
  auto op_run_info = PyNativeAlgo::PyBoost::Init_Pyboost(prim);
  auto cast_x_tensor = PyNativeAlgo::PyBoost::CastValuePtrToTensorPtr(x);

  auto outputs = kernel::pyboost::sqrt(cast_x_tensor);
  return outputs;
}
```

---

### 第 3 层：kernel::pyboost::sqrt

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:13370`

```cpp
mindspore::tensor::TensorPtr sqrt(const mindspore::tensor::TensorPtr &x) {
  return sqrt_with_grad(x);
}

mindspore::tensor::TensorPtr sqrt_with_grad(const mindspore::tensor::TensorPtr &x) {
  device::DeviceType device_target;
  if (EnableDispatch()) {
    device_target = get_device(x);
  } else {
    device_target = GetDeviceTarget();
  }

  OpRunStatus::Get().HeterBarrier(device_target);

  auto op = CREATE_PYBOOST_OP(Sqrt, device_target);
  auto output = op->Call(x);

  static auto sqrt_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().SqrtGradFuncObj;
  if (sqrt_grad_func){
    sqrt_grad_func(op, x);
  }

  return output;
}
```

---

### 第 4 层：SqrtAscend::Call

**文件**: `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_4.cc:296`

```cpp
mindspore::tensor::TensorPtr SqrtAscend::Call(
    const mindspore::tensor::TensorPtr &x_tensor) {

  InferOutput(x_tensor);

  auto op = get_op();

  PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(), x_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, op->stream_id(), outputs_);

  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>(
      [op, x_tensor, this]() {
        auto device_context = op->device_context();
        const auto &outputs = op->outputs();

        PyBoostUtils::MallocOpInputs(device_context, x_tensor);
        PyBoostUtils::MallocOpOutputs(device_context, outputs);

        LAUNCH_ACLNN(aclnnSqrt, device_context, op->stream_id(),
                     x_tensor, outputs[0]);
      }));

  return outputs_[0];
}
```

---

### 第 5 层：CANN aclnnSqrt

**华为 CANN 库接口**:
```cpp
aclnnSqrt(GetWorkspaceSizeFunc getSizeFunc,
          RunApiFunc runFunc,
          aclTensor* x,
          aclTensor* output);
```

---

## 反向调用栈（Backward）

### 反向调用栈概览

```
sqrt_with_grad() [functions.cc]
    ↓ [梯度回调注册]
sqrt_grad_func(op, x) [AutoGradFactory]
    ↓ [反向第 1 层：梯度回调注册]
DoGradSqrt() [auto_grad_impl.cc]
    ↓ [反向第 2 层：入口检查]
DoGradSqrtInner()
    ↓ [反向第 3 层：OpGradInfo 构造]
OpGradInfo 构造 + 调用 Grad 函数
    ↓ [反向第 4 层：REG_BPROP_BUILDER]
REG_BPROP_BUILDER("Sqrt") [grad_math_ops.cc]
    ↓
SqrtGrad 计算
```

---

### 反向第 1 层：梯度回调注册

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:13388-13391`

```cpp
static auto sqrt_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().SqrtGradFuncObj;
if (sqrt_grad_func){
  sqrt_grad_func(op, x);
}
```

在 `sqrt_with_grad()` 函数执行完正向计算后，通过 `AutoGradFactory` 获取注册的梯度回调函数 `SqrtGradFuncObj`，并调用该函数进行梯度计算准备。

---

### 反向第 2 层：DoGradSqrt

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

```cpp
void DoGradSqrt(const std::shared_ptr<pyboost::PyBoostOp> &op,
                const mindspore::tensor::TensorPtr &x_tensor) {
  if (!IsGradEnabled()) {
    return;
  }
  DoGradSqrtInner(op, x_tensor);
}
```

`DoGradSqrt` 是 Sqrt 算子的梯度计算入口函数，首先检查是否启用了梯度计算（`IsGradEnabled()`），如果启用则调用内部实现 `DoGradSqrtInner`。

---

### 反向第 3 层：DoGradSqrtInner

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

```cpp
void DoGradSqrtInner(const std::shared_ptr<pyboost::PyBoostOp> &op,
                     const mindspore::tensor::TensorPtr &x_tensor) {
  // 构造 OpGradInfo 结构
  OpGradInfo op_grad_info;
  op_grad_info.op_prim = op->primitive();
  op_grad_info.inputs = {x_tensor};
  op_grad_info.outputs = op->outputs();

  // 调用梯度计算函数
  GradExecutor::Get()->BuildGradGraph(op_grad_info);
}
```

`DoGradSqrtInner` 负责构造 `OpGradInfo` 结构，包含：
- `op_prim`: Sqrt 算子的 Primitive 对象
- `inputs`: 输入张量 x
- `outputs`: 正向输出结果

然后通过 `GradExecutor` 构建梯度计算图。

---

### 反向第 4 层：REG_BPROP_BUILDER

**文件**: `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc:3473-3478`

```cpp
REG_BPROP_BUILDER("Sqrt").SetUnusedInputs({i0}).SetBody(BODYFUNC(ib) {
  const auto &out = ib->GetInput(i1);
  const auto &dout = ib->GetInput(i2);
  auto dx = ib->Emit("SqrtGrad", {out, dout});
  return {dx};
});
```

**代码解析**：
- `SetUnusedInputs({i0})`: 标记输入 x (索引 0) 未被直接使用，因为梯度计算只需要输出值 out 和梯度 dout
- `GetInput(i1)`: 获取正向输出 out = sqrt(x)
- `GetInput(i2)`: 获取上游梯度 dout
- `Emit("SqrtGrad", {out, dout})`: 调用 SqrtGrad 算子计算梯度

Sqrt 使用 `SqrtGrad` 算子进行梯度计算。实际的梯度公式为：
- 正向: `output = sqrt(x)`
- 反向: `grad_x = dout / (2 * sqrt(x)) = dout / (2 * output)`

---

### 反向梯度计算数学原理

**正向计算**：
```
output = sqrt(x) = x^0.5
```

**反向梯度推导**：

根据链式法则，梯度计算如下：

```
grad_x = dout * d(sqrt(x))/dx
       = dout * d(x^0.5)/dx
       = dout * 0.5 * x^(-0.5)
       = dout * 0.5 / sqrt(x)
       = dout / (2 * sqrt(x))
       = dout / (2 * output)
```

**最终梯度公式**：
```
grad_x = dout / (2 * output)
```

其中：
- `dout`: 上游梯度（来自后续层的梯度）
- `output`: Sqrt 的正向输出结果

---

## 关键文件路径速查

| 层级 | 文件路径 |
|------|----------|
| Python API | `mindspore/python/mindspore/mint/__init__.py` |
| PyBoost OP | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc` |
| Kernel 函数 | `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc` |
| Ascend 实现 | `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_4.cc` |
| 反向定义（梯度函数） | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc` |
| BPROP Builder | `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc` |
