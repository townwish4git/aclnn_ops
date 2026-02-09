# MindSpore mint.stack() → CANN aclnnStack 完整调用栈

> 本文档记录 `mindspore.mint.stack()` 到华为 CANN `aclnnStack` 的完整调用流程。

---

## 调用栈概览

```
mindspore.mint.stack(tensors, dim=0)
    ↓ [Python]
stack_ext() [mint/__init__.py -> ops/auto_generate]
    ↓ [C++ PyBoost]
Pyboost_StackExt_OP(prim::kPrimStackExt, ...)
    ↓ [C++ Kernel]
kernel::pyboost::stack_ext() → stack_ext_with_grad()
    ↓ [宏 CREATE_PYBOOST_OP]
OpFactory<StackExt>::Get().Create(device_target, stream_id)
    ↓ [工厂模式]
std::make_shared<StackExtAscend>(...)
    ↓ [虚函数调用]
StackExtAscend::Call(tensors, dim)
    ↓ [宏 LAUNCH_ACLNN]
LAUNCH_ACLNN(aclnnStack, device_context, stream_id, ...)
    ↓ [aclnn_config.yaml:91]
aclnnStack (Ascend NPU 硬件执行)
```

---

## 详细层级说明

### 第 1 层：Python API 入口

**文件**: `mindspore/python/mindspore/mint/__init__.py:64`

```python
from mindspore.ops.auto_generate import stack_ext as stack
```

---

### 第 2 层：C++ PyBoost 调用

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc:9636`

```cpp
PyObject* Pyboost_StackExt_OP(const PrimitivePtr &prim,
                              const std::vector<ops::OP_DTYPE>& source_type,
                              const ValuePtr& tensors,
                              const Int64Ptr& dim) {
  auto op_run_info = PyNativeAlgo::PyBoost::Init_Pyboost(prim);

  auto cast_tensors_value = PyNativeAlgo::PyBoost::CastValuePtrToValuePtr(tensors);

  auto outputs = kernel::pyboost::stack_ext(cast_tensors_value, dim);
  return outputs;
}
```

---

### 第 3 层：kernel::pyboost::stack_ext

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:8670`

```cpp
mindspore::tensor::TensorPtr stack_ext(const mindspore::ValuePtr &tensors,
                                       const mindspore::Int64Ptr &dim) {
  return stack_ext_with_grad(tensors, dim);
}

mindspore::tensor::TensorPtr stack_ext_with_grad(const mindspore::ValuePtr &tensors,
                                                 const mindspore::Int64Ptr &dim) {
  device::DeviceType device_target;
  if (EnableDispatch()) {
    device_target = get_device(tensors, dim);
  } else {
    device_target = GetDeviceTarget();
  }

  OpRunStatus::Get().HeterBarrier(device_target);

  auto op = CREATE_PYBOOST_OP(StackExt, device_target);
  auto output = op->Call(tensors, dim);

  static auto stack_ext_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().StackExtGradFuncObj;
  if (stack_ext_grad_func){
    stack_ext_grad_func(op, tensors, dim);
  }

  return output;
}
```

---

### 第 4 层：StackExtAscend::Call

**文件**: `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_4.cc`

```cpp
mindspore::tensor::TensorPtr StackExtAscend::Call(
    const mindspore::ValuePtr &tensors,
    const mindspore::Int64Ptr &dim) {

  InferOutput(tensors, dim);

  auto op = get_op();

  PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(), tensors);
  PyBoostUtils::PrepareOpOutputs(device_context_, op->stream_id(), outputs_);

  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>(
      [op, tensors, dim, this]() {
        auto device_context = op->device_context();
        const auto &outputs = op->outputs();

        PyBoostUtils::MallocOpInputs(device_context, tensors);
        PyBoostUtils::MallocOpOutputs(device_context, outputs);

        LAUNCH_ACLNN(aclnnStack, device_context, op->stream_id(),
                     tensors, dim, outputs[0]);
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
    static const std::string aclnn_name = #aclnn_api;  // "aclnnStack"    \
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

### 第 6 层：CANN aclnnStack

**华为 CANN 库接口**:
```cpp
aclnnStack(GetWorkspaceSizeFunc getSizeFunc,
           RunApiFunc runFunc,
           aclTensorList* tensors,
           int64_t dim,
           aclTensor* output);
```

---

## 反向调用栈（Backward）

### 反向调用栈概览

```
stack_ext_with_grad() [functions.cc]
    ↓ [梯度回调注册]
StackExtGradFuncObj (AutoGradFactory 注册)
    ↓ [反向第 2 层]
DoGradStackExt() [auto_grad_impl.cc]
    ↓ [反向第 3 层]
DoGradStackExtInner() - OpGradInfo 构造
    ↓ [BPROP Builder]
REG_BPROP_BUILDER("StackExt") [grad_array_ops.cc:1198-1227]
    ↓ [梯度计算]
UnstackExtView - 将 dout 沿 axis 维度拆分
```

---

### 反向第 1 层：梯度回调注册

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

在 `stack_ext_with_grad()` 函数执行完成后，系统会检查是否需要计算梯度：

```cpp
// 在 stack_ext_with_grad() 中 (functions.cc:87)
static auto stack_ext_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().StackExtGradFuncObj;
if (stack_ext_grad_func){
  stack_ext_grad_func(op, tensors, dim);
}
```

梯度函数对象的注册发生在 `auto_grad_impl.cc` 的初始化阶段：

```cpp
const_cast<kernel::pyboost::StackExtGradFunc&>(
  kernel::pyboost::AutoGradFactory::Get().ops_auto_grad_registers().StackExtGradFuncObj
) = kernel::pyboost::StackExtGradFunc(DoGradStackExt);
```

---

### 反向第 2 层：DoGradStackExt - 入口检查函数

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc:8598-8615`

```cpp
void DoGradStackExt(const kernel::pyboost::OpPtr &op,
                    const mindspore::ValueTuplePtr &tensors_tensor,
                    const mindspore::Int64ImmPtr &dim_tensor) {
  static bool is_inplace_op = kernel::pyboost::GetOpTypeFromOpdef(ops::gStackExt) == OperatorType::kInplaceOp;
  static bool bprop_expander = true;
  static bool non_differentiable = false;
  if (!bprop_expander || non_differentiable) {
    return;
  }

  bool require_grad = NeedAutoGrad();

  auto output_value = AutoGradUtil::MakeOutput(require_grad, op);

  if (require_grad) {
    DoGradStackExtInner(op, tensors_tensor, dim_tensor, output_value);
  } else if (is_inplace_op) {
    PyNativeAlgo::PyBoost::BumpVersionAsync(op->outputs()[0]->version());
  }
}
```

**功能说明**:
- 检查是否启用 BPROP 展开器 (`bprop_expander`)
- 检查是否需要计算梯度 (`NeedAutoGrad()`)
- 构造输出值包装器 (`MakeOutput`)
- 如需要梯度，调用 `DoGradStackExtInner`

---

### 反向第 3 层：DoGradStackExtInner - OpGradInfo 构造

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc:8586-8596`

```cpp
void DoGradStackExtInner(const kernel::pyboost::OpPtr &op,
                         const mindspore::ValueTuplePtr &tensors_tensor,
                         const mindspore::Int64ImmPtr &dim_tensor,
                         const ValuePtr &output_value) {
  MS_LOG(DEBUG) << "In DoGradStackExt";
  static auto op_type = kernel::pyboost::GetOpTypeFromOpdef(ops::gStackExt);
  auto grad_info = std::make_shared<OpGradInfo>(op_type,
                                                prim::kPrimStackExt,
                                                std::vector<ValuePtr>{tensors_tensor, dim_tensor},
                                                output_value);
  AutoGradUtil::SetInferOutputToGrad(grad_info, op);
  PyNativeAlgo::PyBoost::DoGrad(op, grad_info, GetAsyncStatus());
  MS_LOG(DEBUG) << "Out DoGradStackExt";
}
```

**功能说明**:
- 构造 `OpGradInfo` 对象，包含：
  - 操作类型 (`op_type`)
  - 算子原语 (`prim::kPrimStackExt`)
  - 输入参数列表 (`tensors_tensor`, `dim_tensor`)
  - 输出值 (`output_value`)
- 设置推理输出到梯度信息
- 调用 `DoGrad` 进入自动求导引擎

---

### 反向第 4 层：REG_BPROP_BUILDER

**文件**: `mindspore/ccsrc/frontend/expander/grad/grad_array_ops.cc:1198-1227`

```cpp
REG_BPROP_BUILDER("StackExt").FreeUselessValues_IO({i0, i1}, {}).SetBody(BODYFUNC(ib) {
  const auto &x = ib->GetInput(i0);
  auto x_shapes = ib->GetShapes(x);
  auto x_size = x_shapes.size();
  const auto &dout = ib->GetInput(i3);
  const auto &axis_node = ib->GetInput(i1);
  auto input_shape = ib->GetShape(dout);
  if (input_shape.empty()) {
    MS_EXCEPTION(ValueError) << "For gradient of 'Stack', 'x' can not be empty";
  }
  if (IsDynamicRank(input_shape)) {
    MS_EXCEPTION(ValueError) << "For gradient of 'Stack', DynamicRank is not supported";
  }
  auto axis_res = GetScalarValue<int64_t>(axis_node->BuildValue());
  if (!axis_res.has_value()) {
    MS_EXCEPTION(ValueError) << "For gradient of 'Stack', 'dim' can not be empty";
  }
  auto axis = axis_res.value();
  if (axis < 0) {
    axis += SizeToLong(input_shape.size());
  }
  auto ret = ib->UnstackExtView(dout, ib->Value(axis));
  NodePtrList res;
  for (size_t i = 0; i < x_size; ++i) {
    auto input = ib->TupleGetItem(x, i);
    auto input_dtype = ib->GetDtype(input);
    res.push_back(ib->Cast(ib->TupleGetItem(ret, i), input_dtype));
  }
  return {ib->MakeTuple(res), ib->OutZeros(axis_node)};
});
```

**梯度计算逻辑**:
1. 获取前向输入 `x` (tensor 列表) 和 `axis`
2. 获取上游梯度 `dout`
3. 对 `dout` 执行 `UnstackExtView` 操作，沿 `axis` 维度拆分
4. 对每个输入 tensor，从 unstack 结果中获取对应梯度
5. 类型转换后组装为 tuple 返回
6. `axis` 参数无梯度，返回 `OutZeros`

---

### 反向梯度计算数学原理

**Stack 操作**:
- Stack 将多个输入张量沿新轴（`axis`）拼接
- 输入: `[T_1, T_2, ..., T_n]`，每个 `T_i` 形状为 `(d_0, d_1, ..., d_k)`
- 输出形状: `(d_0, ..., d_{axis}, n, d_{axis}, ..., d_k)`

**梯度回传**:
- Stack 的反向操作是 Unstack
- 上游梯度 `dout` 的形状与 Stack 输出相同
- 通过 `UnstackExtView(dout, axis)` 将 `dout` 沿 `axis` 维度拆分为 `n` 个张量
- 每个输入 `T_i` 收到对应的梯度 `dout_i`

**数学表达**:
```
Forward:  y = stack([x_1, x_2, ..., x_n], axis)
Backward: dx_i = unstack(dy, axis)[i]
```

其中 `unstack` 是 `stack` 的逆操作，将梯度沿拼接维度均匀分配回各输入。

---

## 关键文件路径速查

| 层级 | 文件路径 |
|------|----------|
| Python API | `mindspore/python/mindspore/mint/__init__.py` |
| PyBoost OP | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc` |
| Kernel 函数 | `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc` |
| Ascend 实现 | `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_4.cc` |
| aclnn 映射配置 | `mindspore/python/mindspore/ops_generate/pyboost/aclnn_config.yaml` |
| 反向定义（梯度函数） | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc` |
| BPROP Builder | `mindspore/ccsrc/frontend/expander/grad/grad_array_ops.cc` |
