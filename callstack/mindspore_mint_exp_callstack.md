# MindSpore mint.exp() → CANN aclnnExp 完整调用栈

> 本文档记录 `mindspore.mint.exp()` 到华为 CANN `aclnnExp` 的完整调用流程。

---

## 调用栈概览

```
mindspore.mint.exp(input)
    ↓ [Python]
exp() [ops/functional]
    ↓ [C++ PyBoost]
Pyboost_Exp_OP(prim::kPrimExp, ...)
    ↓ [C++ Kernel]
kernel::pyboost::exp() → exp_with_grad()
    ↓ [宏 CREATE_PYBOOST_OP]
OpFactory<Exp>::Get().Create(device_target, stream_id)
    ↓ [工厂模式]
std::make_shared<ExpAscend>(...)
    ↓ [虚函数调用]
ExpAscend::Call(input)
    ↓ [宏 LAUNCH_ACLNN]
LAUNCH_ACLNN(aclnnExp, device_context, stream_id, ...)
    ↓ [华为 CANN 库]
aclnnExp (Ascend NPU 硬件执行)
```

---

## 详细层级说明

### 第 1 层：Python API 入口

**文件**: `mindspore/python/mindspore/mint/__init__.py:114`

```python
from mindspore.ops.functional import exp
```

---

### 第 2 层：C++ PyBoost 调用

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc:10826`

```cpp
PyObject* Pyboost_Exp_OP(const PrimitivePtr &prim,
                         const std::vector<ops::OP_DTYPE>& source_type,
                         const ValuePtr& x) {
  auto op_run_info = PyNativeAlgo::PyBoost::Init_Pyboost(prim);
  auto cast_x_tensor = PyNativeAlgo::PyBoost::CastValuePtrToTensorPtr(x);

  auto outputs = kernel::pyboost::exp(cast_x_tensor);
  return outputs;
}
```

---

### 第 3 层：kernel::pyboost::exp

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:9707`

```cpp
mindspore::tensor::TensorPtr exp(const mindspore::tensor::TensorPtr &x) {
  return exp_with_grad(x);
}

mindspore::tensor::TensorPtr exp_with_grad(const mindspore::tensor::TensorPtr &x) {
  device::DeviceType device_target;
  if (EnableDispatch()) {
    device_target = get_device(x);
  } else {
    device_target = GetDeviceTarget();
  }

  OpRunStatus::Get().HeterBarrier(device_target);

  auto op = CREATE_PYBOOST_OP(Exp, device_target);
  auto output = op->Call(x);

  static auto exp_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().ExpGradFuncObj;
  if (exp_grad_func){
    exp_grad_func(op, x);
  }

  return output;
}
```

---

### 第 4 层：ExpAscend::Call

**文件**: `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_3.cc:3251`

```cpp
mindspore::tensor::TensorPtr ExpAscend::Call(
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

        LAUNCH_ACLNN(aclnnExp, device_context, op->stream_id(),
                     x_tensor, outputs[0]);
      }));

  return outputs_[0];
}
```

---

### 第 5 层：CANN aclnnExp

**华为 CANN 库接口**:
```cpp
aclnnExp(GetWorkspaceSizeFunc getSizeFunc,
         RunApiFunc runFunc,
         aclTensor* x,
         aclTensor* output);
```

---

## 反向调用栈（Backward）

### 反向调用栈概览

```
exp_with_grad() [functions.cc]
    ↓
exp_grad_func(op, x) [梯度回调函数指针]
    ↓
DoGradExp(op, input_tensor) [auto_grad_impl.cc]
    ↓
DoGradExpInner(op, input_tensor, output_value) [auto_grad_impl.cc]
    ↓
PyNativeAlgo::PyBoost::DoGrad(op, grad_info, async_status)
    ↓
REG_BPROP_BUILDER("Exp") [grad_math_ops.cc:2704-2713]
```

---

### 反向第 1 层：梯度回调注册

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

在初始化阶段，梯度函数被注册到工厂中：

```cpp
const_cast<kernel::pyboost::ExpGradFunc&>(
  kernel::pyboost::AutoGradFactory::Get()
    .ops_auto_grad_registers().ExpGradFuncObj) =
      kernel::pyboost::ExpGradFunc(DoGradExp);
```

在 `exp_with_grad()` 中通过函数指针调用：

```cpp
static auto exp_grad_func =
  AutoGradFactory::Get().ops_auto_grad_registers().ExpGradFuncObj;
if (exp_grad_func) {
  exp_grad_func(op, x);
}
```

---

### 反向第 2 层：DoGradExp

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc:9590`

```cpp
void DoGradExp(const kernel::pyboost::OpPtr &op,
               const mindspore::tensor::TensorPtr &input_tensor) {
  static bool is_inplace_op =
    kernel::pyboost::GetOpTypeFromOpdef(ops::gExp) == OperatorType::kInplaceOp;
  static bool bprop_expander = true;
  static bool non_differentiable = false;
  if (!bprop_expander || non_differentiable) {
    return;
  }

  bool require_grad = NeedAutoGrad();

  auto output_value = AutoGradUtil::MakeOutput(require_grad, op);

  if (require_grad) {
    DoGradExpInner(op, input_tensor, output_value);
  } else if (is_inplace_op) {
    PyNativeAlgo::PyBoost::BumpVersionAsync(op->outputs()[0]->version());
  }
}
```

**功能说明**:
- 检查是否启用反向传播扩展器 (`bprop_expander`)
- 检查操作是否可微 (`non_differentiable`)
- 判断是否需要自动求导 (`NeedAutoGrad()`)
- 创建输出值包装 (`AutoGradUtil::MakeOutput`)
- 如果需要梯度，调用 `DoGradExpInner` 执行实际的梯度计算

---

### 反向第 3 层：DoGradExpInner

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc:9578`

```cpp
void DoGradExpInner(const kernel::pyboost::OpPtr &op,
                    const mindspore::tensor::TensorPtr &input_tensor,
                    const ValuePtr &output_value) {
  MS_LOG(DEBUG) << "In DoGradExp";
  static auto op_type = kernel::pyboost::GetOpTypeFromOpdef(ops::gExp);
  auto grad_info = std::make_shared<OpGradInfo>(op_type,
                                                prim::kPrimExp,
                                                std::vector<ValuePtr>{input_tensor},
                                                output_value);
  AutoGradUtil::SetInferOutputToGrad(grad_info, op);
  PyNativeAlgo::PyBoost::DoGrad(op, grad_info, GetAsyncStatus());
  MS_LOG(DEBUG) << "Out DoGradExp";
}
```

**功能说明**:
- 构造 `OpGradInfo` 对象，包含：
  - `op_type`: 操作类型 (Exp)
  - `prim::kPrimExp`: 算子原语标识
  - 输入张量列表
  - 输出值
- 设置推理输出到梯度信息
- 调用 `PyNativeAlgo::PyBoost::DoGrad` 进入实际的反向传播计算

---

### 反向第 4 层：REG_BPROP_BUILDER

**文件**: `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc:2704-2713`

```cpp
REG_BPROP_BUILDER("Exp").FreeUselessValues_I({i0}).SetBody(BODYFUNC(ib) {
  auto out = ib->GetInput(i1);
  const auto &dout = ib->GetInput(i2);
  TypeId exp_type = ib->GetDtypeId(out);
  if (exp_type == kNumberTypeComplex64 || exp_type == kNumberTypeComplex128) {
    out = ib->Conj(out);
  }
  auto dx = ib->Mul(dout, out);
  return {dx};
});
```

**代码解析**:
- `REG_BPROP_BUILDER("Exp")`: 注册 Exp 算子的反向传播构建器
- `.FreeUselessValues_I({i0})`: 标记输入 i0 (x) 可被释放以节省内存
- `ib->GetInput(i1)`: 获取前向输出值 (out = exp(x))
- `ib->GetInput(i2)`: 获取上游梯度 (dout)
- 复数类型处理：如果是复数类型，取共轭
- `ib->Mul(dout, out)`: 计算梯度 = dout * exp(x)

---

### 反向梯度计算数学原理

对于指数函数 `y = exp(x)`，其梯度推导如下：

**前向计算**:
```
y = exp(x)
```

**反向梯度推导**:
```
grad_x = dout * dy/dx
       = dout * d(exp(x))/dx
       = dout * exp(x)
       = dout * y
```

**说明**:
- `dout` 是损失函数对输出 y 的梯度 (upstream gradient)
- `exp(x)` 的导数是其本身
- 因此输入 x 的梯度等于上游梯度乘以输出值
- 复数情况下需要取共轭（符合复数求导的 Wirtinger 导数规则）

---

## 关键文件路径速查

| 层级 | 文件路径 |
|------|----------|
| Python API | `mindspore/python/mindspore/mint/__init__.py` |
| PyBoost OP | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc` |
| Kernel 函数 | `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc` |
| Ascend 实现 | `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_3.cc` |
| 反向定义（梯度函数） | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc` |
| BPROP Builder | `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc` |
