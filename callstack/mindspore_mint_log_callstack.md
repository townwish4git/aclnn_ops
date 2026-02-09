# MindSpore mint.log() → CANN aclnnLog 完整调用栈

> 本文档记录 `mindspore.mint.log()` 到华为 CANN `aclnnLog` 的完整调用流程。

---

## 调用栈概览

```
mindspore.mint.log(input)
    ↓ [Python]
log() [ops/functional]
    ↓ [C++ PyBoost]
Pyboost_Log_OP(prim::kPrimLog, ...)
    ↓ [C++ Kernel]
kernel::pyboost::log() → log_with_grad()
    ↓ [宏 CREATE_PYBOOST_OP]
OpFactory<Log>::Get().Create(device_target, stream_id)
    ↓ [工厂模式]
std::make_shared<LogAscend>(...)
    ↓ [虚函数调用]
LogAscend::Call(input)
    ↓ [宏 LAUNCH_ACLNN]
LAUNCH_ACLNN(aclnnLog, device_context, stream_id, ...)
    ↓ [华为 CANN 库]
aclnnLog (Ascend NPU 硬件执行)
```

---

## 详细层级说明

### 第 1 层：Python API 入口

**文件**: `mindspore/python/mindspore/mint/__init__.py:96`

```python
from mindspore.ops.functional import log
```

---

### 第 2 层：C++ PyBoost 调用

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc:15003`

```cpp
PyObject* Pyboost_Log_OP(const PrimitivePtr &prim,
                         const std::vector<ops::OP_DTYPE>& source_type,
                         const ValuePtr& x) {
  auto op_run_info = PyNativeAlgo::PyBoost::Init_Pyboost(prim);
  auto cast_x_tensor = PyNativeAlgo::PyBoost::CastValuePtrToTensorPtr(x);

  auto outputs = kernel::pyboost::log(cast_x_tensor);
  return outputs;
}
```

---

### 第 3 层：kernel::pyboost::log

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:13032`

```cpp
mindspore::tensor::TensorPtr log(const mindspore::tensor::TensorPtr &x) {
  return log_with_grad(x);
}

mindspore::tensor::TensorPtr log_with_grad(const mindspore::tensor::TensorPtr &x) {
  device::DeviceType device_target;
  if (EnableDispatch()) {
    device_target = get_device(x);
  } else {
    device_target = GetDeviceTarget();
  }

  OpRunStatus::Get().HeterBarrier(device_target);

  auto op = CREATE_PYBOOST_OP(Log, device_target);
  auto output = op->Call(x);

  static auto log_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().LogGradFuncObj;
  if (log_grad_func){
    log_grad_func(op, x);
  }

  return output;
}
```

---

### 第 4 层：LogAscend::Call

**文件**: `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_4.cc`

```cpp
mindspore::tensor::TensorPtr LogAscend::Call(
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

        LAUNCH_ACLNN(aclnnLog, device_context, op->stream_id(),
                     x_tensor, outputs[0]);
      }));

  return outputs_[0];
}
```

---

### 第 5 层：CANN aclnnLog

**华为 CANN 库接口**:
```cpp
aclnnLog(GetWorkspaceSizeFunc getSizeFunc,
         RunApiFunc runFunc,
         aclTensor* x,
         aclTensor* output);
```

---

## 反向调用栈（Backward）

### 反向调用栈概览

```
log_with_grad(x)
    ↓ [梯度回调检查]
log_grad_func(op, x)  [AutoGradFactory 注册的回调]
    ↓ [梯度函数入口]
DoGradLog(op_run_info, x)
    ↓ [构建梯度信息]
DoGradLogInner(op_run_info, x)
    ↓ [BPROP Builder 执行]
REG_BPROP_BUILDER("Log")  [grad_math_ops.cc]
    ↓ [梯度计算]
grad_x = dout / x
```

---

### 反向第 1 层：梯度回调注册

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:83-86`

在 `log_with_grad()` 函数中，通过 `AutoGradFactory` 获取注册的梯度回调函数：

```cpp
static auto log_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().LogGradFuncObj;
if (log_grad_func){
  log_grad_func(op, x);
}
```

梯度回调函数在 `auto_grad_impl.cc` 中通过 `MS_REG_PYBOOST_GRAD_OP` 宏注册：

```cpp
MS_REG_PYBOOST_GRAD_OP("Log", DoGradLog);
```

---

### 反向第 2 层：DoGradLog

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

`DoGradLog` 是 Log 算子梯度计算的入口函数，负责检查前向输出并调用内部实现：

```cpp
void DoGradLog(const std::shared_ptr<runtime::PyBoostOpRunInfo> &op_run_info,
               const mindspore::tensor::TensorPtr &x) {
  if (op_run_info->output_abs == nullptr || op_run_info->output_abs->isa<abstract::AbstractNone>()) {
    return;
  }
  DoGradLogInner(op_run_info, x);
}
```

---

### 反向第 3 层：DoGradLogInner

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

`DoGradLogInner` 构建 `OpGradInfo` 对象，设置输入、输出和梯度函数，然后调用通用梯度处理逻辑：

```cpp
void DoGradLogInner(const std::shared_ptr<runtime::PyBoostOpRunInfo> &op_run_info,
                    const mindspore::tensor::TensorPtr &x) {
  auto op_grad_info = std::make_shared<OpGradInfo>();
  op_grad_info->input_value = {x};
  op_grad_info->input_abs = {x->abstract()};
  op_grad_info->out_value = {op_run_info->output};
  op_grad_info->out_abs = {op_run_info->output->abstract()};
  op_grad_info->input_unused_list = {false, true};  // i0=x 使用, i1=base 未使用
  op_grad_info->grad_func = GradFuncHolder::Get().grad_func_list()["Log"];
  DoGrad(op_run_info, op_grad_info);
}
```

---

### 反向第 4 层：REG_BPROP_BUILDER

**文件**: `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc:3527-3535`

BPROP Builder 定义了 Log 算子的反向梯度计算逻辑。这里使用 `REG_BPROP_BUILDER` 宏注册梯度计算函数：

```cpp
REG_BPROP_BUILDER("Log").SetUnusedInputs({i1}).SetBody(BODYFUNC(ib) {
  const auto &x = ib->GetInput(i0);
  const auto &dout = ib->GetInput(i2);
  auto x_dtype_id = ib->GetDtypeId(x);
  if (IsComplexType(x_dtype_id)) {
    return {ib->Div(dout, ib->Conj(x))};
  }
  return {ib->Div(dout, x)};
});
```

**代码说明**：
- `SetUnusedInputs({i1})`：标记第 2 个输入（base）未被使用
- `ib->GetInput(i0)`：获取输入 x
- `ib->GetInput(i2)`：获取输出的梯度 dout
- 复数类型支持：如果是复数类型，需要取 x 的共轭（Conj）
- 返回梯度列表：`{grad_x}`

---

### 反向梯度计算数学原理

Log 算子的梯度计算公式：

**前向计算**：
```
output = log(x)
```

**反向梯度**：
```
grad_x = dout / x
```

**推导过程**：

1. 设前向计算为 `y = log(x)`
2. 根据对数函数求导法则：`dy/dx = 1/x`
3. 根据链式法则，输入梯度为：`grad_x = dout * (dy/dx) = dout * (1/x) = dout / x`

**复数类型处理**：

对于复数张量，梯度计算需要考虑共轭：
```
grad_x = dout / conj(x)
```

这是因为在复数域中，梯度计算涉及共轭转置（Hermitian transpose）操作。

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
