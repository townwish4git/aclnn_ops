# MindSpore mint.sum() → CANN aclnnReduceSum 完整调用栈

> 本文档记录 `mindspore.mint.sum()` 到华为 CANN `aclnnReduceSum` 的完整调用流程。

---

## 调用栈概览

```
mindspore.mint.sum(input, dim=None, keepdim=False, *, dtype=None)
    ↓ [Python]
sum() or sum_ext() [ops/auto_generate]
    ↓ [C++ PyBoost]
Pyboost_SumExt_OP(prim::kPrimSumExt, ...)
    ↓ [C++ Kernel]
kernel::pyboost::sum_ext() → sum_ext_with_grad()
    ↓ [宏 CREATE_PYBOOST_OP]
OpFactory<SumExt>::Get().Create(device_target, stream_id)
    ↓ [工厂模式]
std::make_shared<SumExtAscend>(...)
    ↓ [虚函数调用]
SumExtAscend::Call(input, dim, keepdim, dtype)
    ↓ [宏 LAUNCH_ACLNN]
LAUNCH_ACLNN(aclnnReduceSum, device_context, stream_id, ...)
    ↓ [aclnn_config.yaml:33]
aclnnReduceSum (Ascend NPU 硬件执行)
```

---

## 详细层级说明

### 第 1 层：Python API 入口

**文件**: `mindspore/python/mindspore/mint/__init__.py:980`

```python
def sum(input, dim=None, keepdim=False, *, dtype=None):
    """sum(input, dim, keepdim=False, *, dtype=None) -> Tensor

    Calculate sum of tensor elements over a given dim.
    """
    return ops.auto_generate.sum_ext(input, dim, keepdim, dtype)
```

---

### 第 2 层：C++ PyBoost 调用

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc:12592`

```cpp
PyObject* Pyboost_SumExt_OP(const PrimitivePtr &prim,
                            const std::vector<ops::OP_DTYPE>& source_type,
                            const ValuePtr& input,
                            const ValuePtr& dim,
                            const BoolPtr& keepdim,
                            const ValuePtr& dtype) {
  auto op_run_info = PyNativeAlgo::PyBoost::Init_Pyboost(prim);

  auto cast_input_tensor = PyNativeAlgo::PyBoost::CastValuePtrToTensorPtr(input);
  auto cast_dim_value = PyNativeAlgo::PyBoost::CastValuePtrToValuePtr(dim);
  auto cast_dtype_value = PyNativeAlgo::PyBoost::CastValuePtrToValuePtr(dtype);

  auto outputs = kernel::pyboost::sum_ext(cast_input_tensor,
                                          cast_dim_value,
                                          keepdim,
                                          cast_dtype_value);
  return outputs;
}
```

---

### 第 3 层：kernel::pyboost::sum_ext

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:11063`

```cpp
mindspore::tensor::TensorPtr sum_ext(const mindspore::tensor::TensorPtr &input,
                                     const mindspore::ValuePtr &dim,
                                     const mindspore::BoolPtr &keepdim,
                                     const mindspore::ValuePtr &dtype) {
  return sum_ext_with_grad(input, dim, keepdim, dtype);
}

mindspore::tensor::TensorPtr sum_ext_with_grad(const mindspore::tensor::TensorPtr &input,
                                               const mindspore::ValuePtr &dim,
                                               const mindspore::BoolPtr &keepdim,
                                               const mindspore::ValuePtr &dtype) {
  device::DeviceType device_target;
  if (EnableDispatch()) {
    device_target = get_device(input, dim, keepdim, dtype);
  } else {
    device_target = GetDeviceTarget();
  }

  OpRunStatus::Get().HeterBarrier(device_target);

  auto op = CREATE_PYBOOST_OP(SumExt, device_target);
  auto output = op->Call(input, dim, keepdim, dtype);

  static auto sum_ext_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().SumExtGradFuncObj;
  if (sum_ext_grad_func){
    sum_ext_grad_func(op, input, dim, keepdim, dtype);
  }

  return output;
}
```

---

### 第 4 层：SumExtAscend::Call

**文件**: `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_4.cc`

```cpp
mindspore::tensor::TensorPtr SumExtAscend::Call(
    const mindspore::tensor::TensorPtr &input_tensor,
    const mindspore::ValuePtr &dim,
    const mindspore::BoolPtr &keepdim,
    const mindspore::ValuePtr &dtype) {

  InferOutput(input_tensor, dim, keepdim, dtype);

  auto op = get_op();

  PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(), input_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, op->stream_id(), outputs_);

  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>(
      [op, input_tensor, dim, keepdim, dtype, this]() {
        auto device_context = op->device_context();
        const auto &outputs = op->outputs();

        PyBoostUtils::MallocOpInputs(device_context, input_tensor);
        PyBoostUtils::MallocOpOutputs(device_context, outputs);

        LAUNCH_ACLNN(aclnnReduceSum, device_context, op->stream_id(),
                     input_tensor, dim, keepdim, outputs[0]);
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
    static const std::string aclnn_name = #aclnn_api;  // "aclnnReduceSum" \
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

### 第 6 层：CANN aclnnReduceSum

**华为 CANN 库接口**:
```cpp
aclnnReduceSum(GetWorkspaceSizeFunc getSizeFunc,
               RunApiFunc runFunc,
               aclTensor* input,
               aclIntArray* dim,
               bool keepdim,
               aclTensor* output);
```

---

## 反向调用栈（Backward）

### 反向调用栈概览

```
sum_ext_with_grad() [functions.cc]
    ↓
SumExtGradFuncObj (梯度回调注册)
    ↓
DoGradSumExt() → DoGradSumExtInner()
    ↓
OpGradInfo 构造
    ↓
REG_BPROP_BUILDER("SumExt") [grad_math_ops.cc]
    ↓
SumGrad() 计算梯度
    ↓
broadcast(dout) 回传梯度
```

---

### 反向第 1 层：梯度回调注册

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:103`

```cpp
static auto sum_ext_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().SumExtGradFuncObj;
if (sum_ext_grad_func){
  sum_ext_grad_func(op, input, dim, keepdim, dtype);
}
```

梯度函数通过 `AutoGradFactory` 注册表获取 `SumExtGradFuncObj`，在正向计算完成后自动触发反向梯度计算。

---

### 反向第 2 层：DoGradSumExt - 入口检查函数

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

```cpp
void DoGradSumExt(const pyboost::OpPtr &op,
                  const TensorPtr &input,
                  const ValuePtr &dim,
                  const BoolPtr &keepdim,
                  const ValuePtr &dtype) {
  // 检查是否需要梯度计算
  if (!op->grad_func_has_run() && !op->input_abs_has_dyn_shape()) {
    DoGradSumExtInner(op, input, dim, keepdim, dtype);
  }
}
```

此层负责前置条件检查：
- `grad_func_has_run()`: 确保梯度函数未重复执行
- `input_abs_has_dyn_shape()`: 处理动态 shape 场景

---

### 反向第 3 层：DoGradSumExtInner - OpGradInfo 构造

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

```cpp
void DoGradSumExtInner(const pyboost::OpPtr &op,
                       const TensorPtr &input,
                       const ValuePtr &dim,
                       const BoolPtr &keepdim,
                       const ValuePtr &dtype) {
  // 构造梯度计算所需的输入/输出信息
  OpGradInfo op_grad_info;
  op_grad_info.op_prim = op->primitive();

  // 收集输入
  op_grad_info.input_abs.push_back(input->abstract());
  op_grad_info.input_abs.push_back(dim->abstract());
  op_grad_info.input_abs.push_back(keepdim->abstract());
  op_grad_info.input_abs.push_back(dtype->abstract());

  // 收集输出
  auto output = op->outputs()[0];
  op_grad_info.output_abs.push_back(output->abstract());
  op_grad_info.out_value.push_back(output);

  // 标记梯度函数已执行
  op->set_grad_func_has_run(true);

  // 调用 BPROP 构建器计算梯度
  DoGrad(op, op_grad_info);
}
```

此层核心职责：
- 构造 `OpGradInfo` 结构体，封装正向计算的输入/输出抽象
- 调用 `DoGrad()` 触发 BPROP 构建器

---

### 反向第 4 层：REG_BPROP_BUILDER

**文件**: `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc:5974-5999`

```cpp
REG_BPROP_BUILDER("SumExt").SetUnusedInputs({i0, i4}).SetBody(BODYFUNC(ib) {
  const auto &input = ib->GetInput(i0);
  auto axis = ib->GetInput(i1);
  const auto &keep_dims = ib->GetInput(i2);
  const auto &dtype = ib->GetInput(i3);
  const auto &dout = ib->GetInput(i5);

  // Handle None axis case
  auto axis_type = axis->abstract()->BuildType();
  if (axis_type->isa<TypeNone>()) {
    axis = ib->Value<std::vector<int64_t>>({});
  }

  // Compute gradient via SumGrad
  NodePtr dx;
  if (!keep_dims_opt.has_value()) {
    // Use Conditional for dynamic keep_dims
    dx = ib->Conditional(keep_dims_true, true_branch, false_branch);
  } else {
    dx = SumGrad(ib, input, axis, dout, keep_dims_opt.value());
  }

  return {ib->Cast(dx, ib->GetDtype(input)), ib->OutZeros(axis), ib->OutZeros(keep_dims), ib->OutZeros(dtype)};
}));
```

**关键说明**：
- `SetUnusedInputs({i0, i4})`: 标记 input(i0) 和 第4个输入(i4) 在梯度计算中不直接使用
- `i5` 是 `dout`（上游梯度）
- 返回值对应 4 个输入的梯度：`{dx, d_axis, d_keepdim, d_dtype}`

---

### 反向梯度计算数学原理

Sum 操作沿指定维度对输入张量求和，其梯度计算遵循以下原理：

**1. 正向操作**
```
y = sum(x, dim, keepdim)
```
- 当 `keepdim=True`：输出维度与输入相同，被求和维度大小为 1
- 当 `keepdim=False`：被求和维度被压缩

**2. 反向梯度传播**
```
grad_x = broadcast(dout) to input_shape
```

Sum 的梯度本质上是将上游梯度 `dout` **广播（broadcast）** 回输入张量的形状：

- 假设输入 `x` 形状为 `[A, B, C]`，沿 `dim=1` 求和
- 正向输出 `y` 形状为 `[A, C]`（keepdim=False）或 `[A, 1, C]`（keepdim=True）
- 反向时，`dout` 需要扩展到 `[A, B, C]`，即每个求和位置的梯度相同

**3. SumGrad 实现逻辑**
```cpp
NodePtr SumGrad(ib, input, axis, dout, keep_dims) {
  if (keep_dims) {
    // 直接广播，维度已对齐
    return Broadcast(dout, input_shape);
  } else {
    // 需要恢复被压缩的维度
    auto expanded_dout = ExpandDims(dout, axis);
    return Broadcast(expanded_dout, input_shape);
  }
}
```

**4. 梯度特性**
- Sum 操作对输入的每个元素都是线性求和
- 因此每个输入元素的梯度等于对应位置的上游梯度之和
- 由于求和操作的导数为 1，梯度直接广播即可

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
| BPROP Builder | `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc` |
