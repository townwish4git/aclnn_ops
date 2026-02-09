# MindSpore mint.sin() → CANN aclnnSin 完整调用栈

> 本文档记录 `mindspore.mint.sin()` 到华为 CANN `aclnnSin` 的完整调用流程。

---

## 调用栈概览

```
mindspore.mint.sin(input)
    ↓ [Python]
sin() [ops/function/math_func.py]
    ↓ [C++ PyBoost]
Pyboost_Sin_OP(prim::kPrimSin, ...)
    ↓ [C++ Kernel]
kernel::pyboost::sin() → sin_with_grad()
    ↓ [宏 CREATE_PYBOOST_OP]
OpFactory<Sin>::Get().Create(device_target, stream_id)
    ↓ [工厂模式]
std::make_shared<SinAscend>(...)
    ↓ [虚函数调用]
SinAscend::Call(input)
    ↓ [宏 LAUNCH_ACLNN]
LAUNCH_ACLNN(aclnnSin, device_context, stream_id, ...)
    ↓ [华为 CANN 库]
aclnnSin (Ascend NPU 硬件执行)
```

---

## 详细层级说明

### 第 1 层：Python API 入口

**文件**: `mindspore/python/mindspore/mint/__init__.py:49`

```python
from mindspore.ops.function.math_func import sin
```

**文件**: `mindspore/ops/function/math_func.py`

```python
def sin(input):
    """sin(input) -> Tensor

    返回输入的正弦值。
    """
    return sin_op(input)
```

---

### 第 2 层：C++ PyBoost 调用

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc:15294`

```cpp
PyObject* Pyboost_Sin_OP(const PrimitivePtr &prim,
                         const std::vector<ops::OP_DTYPE>& source_type,
                         const ValuePtr& x) {
  auto op_run_info = PyNativeAlgo::PyBoost::Init_Pyboost(prim);

  auto cast_x_tensor = PyNativeAlgo::PyBoost::CastValuePtrToTensorPtr(x);

  auto outputs = kernel::pyboost::sin(cast_x_tensor);
  return outputs;
}
```

---

### 第 3 层：kernel::pyboost::sin

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:13292`

```cpp
mindspore::tensor::TensorPtr sin(const mindspore::tensor::TensorPtr &x) {
  return sin_with_grad(x);
}

mindspore::tensor::TensorPtr sin_with_grad(const mindspore::tensor::TensorPtr &x) {
  device::DeviceType device_target;
  if (EnableDispatch()) {
    device_target = get_device(x);
  } else {
    device_target = GetDeviceTarget();
  }

  OpRunStatus::Get().HeterBarrier(device_target);

  auto op = CREATE_PYBOOST_OP(Sin, device_target);
  auto output = op->Call(x);

  static auto sin_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().SinGradFuncObj;
  if (sin_grad_func){
    sin_grad_func(op, x);
  }

  return output;
}
```

---

### 第 4 层：SinAscend::Call

**文件**: `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_4.cc:220`

```cpp
mindspore::tensor::TensorPtr SinAscend::Call(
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

        LAUNCH_ACLNN(aclnnSin, device_context, op->stream_id(),
                     x_tensor, outputs[0]);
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
    static const std::string aclnn_name = #aclnn_api;  // "aclnnSin"      \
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

### 第 6 层：CANN aclnnSin

**华为 CANN 库接口**:
```cpp
aclnnSin(GetWorkspaceSizeFunc getSizeFunc,
         RunApiFunc runFunc,
         aclTensor* x,
         aclTensor* output);
```

---

## 反向调用栈（Backward）

### 反向调用栈概览

```
sin_with_grad(x)
    ↓ [梯度回调注册]
  sin_grad_func(op, x) [SinGradFuncObj]
    ↓ [检查是否需要梯度]
  DoGradSin(op, x, output)
    ↓ [构造梯度信息]
  DoGradSinInner(op, x, output)
    ↓ [BPROP 构建器]
  REG_BPROP_BUILDER("Sin") [grad_math_ops.cc]
    ↓ [计算梯度]
  dx = dout * cos(x) [复数使用 Conj]
```

---

### 反向第 1 层：梯度回调注册

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

```cpp
// SinGradFuncObj 注册
AutoGradRegister<ops::Sin, SinGradFuncObj>;

// 在 sin_with_grad() 中被调用
static auto sin_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().SinGradFuncObj;
if (sin_grad_func) {
  sin_grad_func(op, x);
}
```

---

### 反向第 2 层：DoGradSin - Entry Check

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

```cpp
void DoGradSin(const OpPtr &op, const TensorPtr &x) {
  // 检查是否需要计算梯度
  if (!IsNeedGrad(x)) {
    return;
  }
  DoGradSinInner(op, x);
}
```

---

### 反向第 3 层：DoGradSinInner - OpGradInfo 构造

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

```cpp
void DoGradSinInner(const OpPtr &op, const TensorPtr &x) {
  // 构造梯度信息结构体
  OpGradInfo op_grad_info;
  op_grad_info.op_prim = op->prim();
  op_grad_info.inputs = {x};
  op_grad_info.outputs = {op->output()};

  // 注册反向梯度计算函数
  op_grad_info.grad_func = [op](const GradFuncInput &input) -> GradFuncOutput {
    return SinGradFunc(input);
  };

  // 将梯度信息加入计算图
  AddGradGraphInfo(op_grad_info);
}
```

---

### 反向第 4 层：REG_BPROP_BUILDER

**文件**: `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc:2241-2246`

```cpp
REG_BPROP_BUILDER("Sin").SetUnusedInputs({i1}).SetBody(BODYFUNC(ib) {
  const auto &x = ib->GetInput(i0);
  const auto &dout = ib->GetInput(i2);
  auto dx = ib->Mul(dout, ib->Conj(ib->Cos(x)));
  return {dx};
});
```

**说明**:
- `SetUnusedInputs({i1})`: 标记第 2 个输入（output）未被使用
- `i0`: 输入 x
- `i2`: 上游梯度 dout
- `ib->Conj()`: 对复数进行共轭操作，确保复数域导数正确

---

### 反向梯度计算数学原理

**前向计算**:
```
output = sin(x)
```

**反向梯度**:
```
grad_x = dout * cos(x)
```

**复数域处理**:
对于复数张量，梯度计算使用共轭确保数学正确性：
```
grad_x = dout * conj(cos(x))
```

这与 PyTorch 的复数梯度计算行为一致，确保在复数域的链式法则正确应用。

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
