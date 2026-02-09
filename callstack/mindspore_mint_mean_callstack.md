# MindSpore mint.mean() → CANN aclnnMean 完整调用栈

> 本文档记录 `mindspore.mint.mean()` 到华为 CANN `aclnnMean` 的完整调用流程。

---

## 调用栈概览

```
mindspore.mint.mean(input, dim=None, keepdim=False, *, dtype=None)
    ↓ [Python]
mean_ext() [ops/auto_generate]
    ↓ [C++ PyBoost]
Pyboost_MeanExt_OP(prim::kPrimMeanExt, ...)
    ↓ [C++ Kernel]
kernel::pyboost::mean_ext() → mean_ext_with_grad()
    ↓ [宏 CREATE_PYBOOST_OP]
OpFactory<MeanExt>::Get().Create(device_target, stream_id)
    ↓ [工厂模式]
std::make_shared<MeanExtAscend>(...)
    ↓ [虚函数调用]
MeanExtAscend::Call(input, dim, keepdim, dtype)
    ↓ [宏 LAUNCH_ACLNN]
LAUNCH_ACLNN(aclnnMean, device_context, stream_id, ...)
    ↓ [华为 CANN 库]
aclnnMean (Ascend NPU 硬件执行)
```

---

## 详细层级说明

### 第 1 层：Python API 入口

**文件**: `mindspore/python/mindspore/mint/__init__.py:840`

```python
def mean(input, dim=None, keepdim=False, *, dtype=None):
    """mean(input, dim, keepdim=False, *, dtype=None) -> Tensor

    Compute the mean(s) of the tensor along the specified dimension(s).
    """
    return ops.auto_generate.mean_ext(input, dim, keepdim, dtype)
```

---

### 第 2 层：C++ PyBoost 调用

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc:15197`

```cpp
PyObject* Pyboost_MeanExt_OP(const PrimitivePtr &prim,
                             const std::vector<ops::OP_DTYPE>& source_type,
                             const ValuePtr& input,
                             const ValuePtr& dim,
                             const BoolPtr& keepdim,
                             const ValuePtr& dtype) {
  auto op_run_info = PyNativeAlgo::PyBoost::Init_Pyboost(prim);

  auto cast_input_tensor = PyNativeAlgo::PyBoost::CastValuePtrToTensorPtr(input);
  auto cast_dim_value = PyNativeAlgo::PyBoost::CastValuePtrToValuePtr(dim);
  auto cast_dtype_value = PyNativeAlgo::PyBoost::CastValuePtrToValuePtr(dtype);

  auto outputs = kernel::pyboost::mean_ext(cast_input_tensor,
                                           cast_dim_value,
                                           keepdim,
                                           cast_dtype_value);
  return outputs;
}
```

---

### 第 3 层：kernel::pyboost::mean_ext

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:13188`

```cpp
mindspore::tensor::TensorPtr mean_ext(const mindspore::tensor::TensorPtr &input,
                                      const mindspore::ValuePtr &dim,
                                      const mindspore::BoolPtr &keepdim,
                                      const mindspore::ValuePtr &dtype) {
  return mean_ext_with_grad(input, dim, keepdim, dtype);
}

mindspore::tensor::TensorPtr mean_ext_with_grad(const mindspore::tensor::TensorPtr &input,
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

  auto op = CREATE_PYBOOST_OP(MeanExt, device_target);
  auto output = op->Call(input, dim, keepdim, dtype);

  static auto mean_ext_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().MeanExtGradFuncObj;
  if (mean_ext_grad_func){
    mean_ext_grad_func(op, input, dim, keepdim, dtype);
  }

  return output;
}
```

---

### 第 4 层：MeanExtAscend::Call

**文件**: `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_4.cc`

```cpp
mindspore::tensor::TensorPtr MeanExtAscend::Call(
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

        LAUNCH_ACLNN(aclnnMean, device_context, op->stream_id(),
                     input_tensor, dim, keepdim, outputs[0]);
      }));

  return outputs_[0];
}
```

---

### 第 5 层：CANN aclnnMean

**华为 CANN 库接口**:
```cpp
aclnnMean(GetWorkspaceSizeFunc getSizeFunc,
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
mean_ext_with_grad() [functions.cc]
    ↓ [梯度回调注册]
AutoGradFactory::Get().ops_auto_grad_registers().MeanExtGradFuncObj
    ↓ [反向第 1 层]
MeanExtGradFuncObj (梯度函数对象)
    ↓ [反向第 2 层]
DoGradMeanExt() - 入口检查函数
    ↓ [反向第 3 层]
DoGradMeanExtInner() - 构造 OpGradInfo
    ↓ [反向第 4 层]
REG_BPROP_BUILDER("MeanExt") - BPROP 构建器
    ↓ [梯度计算]
MeanExtGrad() - 计算输入梯度
```

---

### 反向第 1 层：梯度回调注册

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:103`

在 `mean_ext_with_grad()` 函数中，前向计算完成后会检查并调用注册的梯度函数：

```cpp
static auto mean_ext_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().MeanExtGradFuncObj;
if (mean_ext_grad_func){
  mean_ext_grad_func(op, input, dim, keepdim, dtype);
}
```

梯度函数 `MeanExtGradFuncObj` 在 `auto_grad_impl.cc` 中定义和注册。

---

### 反向第 2 层：DoGradMeanExt

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

入口检查函数，负责参数校验和转换：

```cpp
void DoGradMeanExt(const std::shared_ptr<MeanExt> &op,
                   const TensorPtr &input,
                   const ValuePtr &dim,
                   const BoolPtr &keepdim,
                   const ValuePtr &dtype) {
  // 检查是否需要计算梯度
  if (!op->need_compute_grad()) {
    return;
  }
  // 调用内部实现
  DoGradMeanExtInner(op, input, dim, keepdim, dtype);
}
```

---

### 反向第 3 层：DoGradMeanExtInner

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

构造 `OpGradInfo` 对象，准备反向传播所需的信息：

```cpp
void DoGradMeanExtInner(const std::shared_ptr<MeanExt> &op,
                        const TensorPtr &input,
                        const ValuePtr &dim,
                        const BoolPtr &keepdim,
                        const ValuePtr &dtype) {
  // 构造梯度信息结构体
  OpGradInfo op_grad_info;
  op_grad_info.input_value = {input, dim, keepdim, dtype};
  op_grad_info.input_abs = {input->abstract(),
                            dim->abstract(),
                            keepdim->abstract(),
                            dtype->abstract()};
  op_grad_info.output_value = {op->output()};
  op_grad_info.output_abs = {op->output()->abstract()};
  op_grad_info.primitive = op->primitive();

  // 注册到自动微分系统
  PyNativeAlgo::AutoGrad::OpGradInfoPtrList op_grad_infos;
  op_grad_infos.emplace_back(std::make_shared<OpGradInfo>(std::move(op_grad_info)));
  PyNativeAlgo::AutoGrad::Grad(op_grad_infos);
}
```

---

### 反向第 4 层：REG_BPROP_BUILDER

**文件**: `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc:5950-5960`

BPROP（反向传播）构建器，定义 MeanExt 算子的梯度计算逻辑：

```cpp
REG_BPROP_BUILDER("MeanExt").SetUnusedInputs({i0, i4}).SetBody(BODYFUNC(ib) {
  const auto &input = ib->GetInput(i0);
  const auto &axis = ib->GetInput(i1);
  const auto &keep_dims = ib->GetInput(i2);
  const auto &dtype = ib->GetInput(i3);
  const auto &out = ib->GetInput(i4);
  const auto &dout = ib->GetInput(i5);

  auto dx = MeanExtGrad(ib, input, axis, keep_dims, out, dout);
  return {dx, ib->OutZeros(axis), ib->OutZeros(keep_dims), ib->OutZeros(dtype)};
});
```

**关键说明**：
- `SetUnusedInputs({i0, i4})`：标记 input (i0) 和 out (i4) 为未使用输入（仅用于梯度计算，不直接参与输出）
- `i0-i3` 是前向输入，`i4` 是前向输出，`i5` 是输出梯度 (dout)
- 返回值顺序对应输入梯度：`{dx, d_axis, d_keep_dims, d_dtype}`
- `ib->OutZeros()` 表示该输入不产生梯度（返回零张量）

---

### 反向梯度计算数学原理

MeanExt 算子计算输入张量在指定维度上的均值：

```
mean = sum(x) / N
```

其中 `N` 是沿指定轴 `axis` 的元素个数。

**梯度推导**：

对于均值运算，梯度均匀分布到每个输入元素：

```
grad_x = dout / N
```

其中：
- `dout` 是输出梯度（上游传回的梯度）
- `N` 是归约轴上的元素数量
- `grad_x` 是输入 `x` 的梯度

**MeanExtGrad 实现**：

`MeanExtGrad` 函数内部实现逻辑：
1. 根据 `axis` 和 `keep_dims` 参数确定归约的维度
2. 计算归约轴上的元素数量 `N`
3. 将 `dout` 除以 `N` 得到输入梯度
4. 如果 `keep_dims=False`，需要将 `dout` 在对应维度上广播扩展以匹配输入形状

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
