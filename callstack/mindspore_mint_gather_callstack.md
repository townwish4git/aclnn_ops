# MindSpore mint.gather() → CANN aclnnGather 完整调用栈

> 本文档记录 `mindspore.mint.gather()` 到华为 CANN `aclnnGather` 的完整调用流程。

---

## 调用栈概览

```
mindspore.mint.gather(input, dim, index)
    ↓ [Python]
gather_ext() [mint/__init__.py -> ops/function/array_func]
    ↓ [C++ PyBoost]
Pyboost_GatherD_OP(prim::kPrimGatherD, ...)
    ↓ [C++ Kernel]
kernel::pyboost::gather_d() → gather_d_with_grad()
    ↓ [宏 CREATE_PYBOOST_OP]
OpFactory<GatherD>::Get().Create(device_target, stream_id)
    ↓ [工厂模式]
std::make_shared<GatherDAscend>(...)
    ↓ [虚函数调用]
GatherDAscend::Call(x, dim, index)
    ↓ [宏 LAUNCH_ACLNN]
LAUNCH_ACLNN(aclnnGather, device_context, stream_id, ...)
    ↓ [aclnn_config.yaml:38]
aclnnGather (Ascend NPU 硬件执行)
```

---

## 详细层级说明

### 第 1 层：Python API 入口

**文件**: `mindspore/python/mindspore/mint/__init__.py:21`

```python
from mindspore.ops.function.array_func import gather_ext as gather
```

**文件**: `mindspore/ops/function/array_func.py`

```python
def gather_ext(input, dim, index):
    """gather_ext(input, dim, index) -> Tensor

    Gathers values along an axis specified by dim.
    """
    return GatherExtOP(input, dim, index)
```

---

### 第 2 层：C++ PyBoost 调用

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc:2322`

```cpp
PyObject* Pyboost_GatherD_OP(const PrimitivePtr &prim,
                             const std::vector<ops::OP_DTYPE>& source_type,
                             const ValuePtr& x,
                             const ValuePtr& dim,
                             const ValuePtr& index) {
  auto op_run_info = PyNativeAlgo::PyBoost::Init_Pyboost(prim);

  auto cast_x_tensor = PyNativeAlgo::PyBoost::CastValuePtrToTensorPtr(x);
  auto cast_dim_value = PyNativeAlgo::PyBoost::CastValuePtrToValuePtr(dim);
  auto cast_index_tensor = PyNativeAlgo::PyBoost::CastValuePtrToTensorPtr(index);

  auto outputs = kernel::pyboost::gather_d(cast_x_tensor, cast_dim_value, cast_index_tensor);
  return outputs;
}
```

---

### 第 3 层：kernel::pyboost::gather_d

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:2526`

```cpp
mindspore::tensor::TensorPtr gather_d(const mindspore::tensor::TensorPtr &x,
                                      const mindspore::ValuePtr &dim,
                                      const mindspore::tensor::TensorPtr &index) {
  return gather_d_with_grad(x, dim, index);
}

mindspore::tensor::TensorPtr gather_d_with_grad(const mindspore::tensor::TensorPtr &x,
                                                const mindspore::ValuePtr &dim,
                                                const mindspore::tensor::TensorPtr &index) {
  device::DeviceType device_target;
  if (EnableDispatch()) {
    device_target = get_device(x, dim, index);
  } else {
    device_target = GetDeviceTarget();
  }

  OpRunStatus::Get().HeterBarrier(device_target);

  auto op = CREATE_PYBOOST_OP(GatherD, device_target);
  auto output = op->Call(x, dim, index);

  static auto gather_d_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().GatherDGradFuncObj;
  if (gather_d_grad_func){
    gather_d_grad_func(op, x, dim, index);
  }

  return output;
}
```

---

### 第 4 层：GatherDAscend::Call

**文件**: `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_0.cc`

```cpp
mindspore::tensor::TensorPtr GatherDAscend::Call(
    const mindspore::tensor::TensorPtr &x_tensor,
    const mindspore::ValuePtr &dim,
    const mindspore::tensor::TensorPtr &index_tensor) {

  InferOutput(x_tensor, dim, index_tensor);

  auto op = get_op();

  PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(),
                                x_tensor, index_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, op->stream_id(), outputs_);

  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>(
      [op, x_tensor, dim, index_tensor, this]() {
        auto device_context = op->device_context();
        const auto &outputs = op->outputs();

        PyBoostUtils::MallocOpInputs(device_context, x_tensor, index_tensor);
        PyBoostUtils::MallocOpOutputs(device_context, outputs);

        LAUNCH_ACLNN(aclnnGather, device_context, op->stream_id(),
                     x_tensor, dim, index_tensor, outputs[0]);
      }));

  return outputs_[0];
}
```

---

### 第 5 层：CANN aclnnGather

**华为 CANN 库接口**:
```cpp
aclnnGather(GetWorkspaceSizeFunc getSizeFunc,
            RunApiFunc runFunc,
            aclTensor* x,
            int64_t dim,
            aclTensor* index,
            aclTensor* output);
```

---

## 反向调用栈（Backward）

当 `gather_d_with_grad()` 执行时，除了前向计算外，还会注册梯度回调函数。以下是反向传播（backward）的完整调用流程。

### 反向调用栈概览

```
gather_d_with_grad()
    ↓ [注册梯度回调]
GatherDGradFuncObj (op, x, dim, index)
    ↓ [反向第 1 层]
DoGradGatherD(op, x, dim, index)
    ↓ [反向第 2 层]
DoGradGatherDInner(op, x, dim, index)
    ↓ [反向第 3 层]
REG_BPROP_BUILDER("GatherD")
    ↓ [反向第 4 层]
GatherDGradV2(x, dim, index, dout) → dx
```

---

### 反向第 1 层：梯度回调注册

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

在 `gather_d_with_grad()` 函数中，前向计算完成后会检查并调用注册的梯度函数：

```cpp
static auto gather_d_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().GatherDGradFuncObj;
if (gather_d_grad_func){
  gather_d_grad_func(op, x, dim, index);
}
```

`GatherDGradFuncObj` 是在 `auto_grad_impl.cc` 中定义的梯度回调函数对象，负责将前向算子与反向梯度计算关联起来。

---

### 反向第 2 层：DoGradGatherD

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

入口检查函数，负责验证输入参数并准备梯度计算环境：

```cpp
void DoGradGatherD(const std::shared_ptr<GatherD> &op,
                   const TensorPtr &x,
                   const ValuePtr &dim,
                   const TensorPtr &index) {
  // 检查是否需要计算梯度
  if (!op->need_do_grad()) {
    return;
  }
  // 调用内部实现
  DoGradGatherDInner(op, x, dim, index);
}
```

---

### 反向第 3 层：DoGradGatherDInner

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

构建 `OpGradInfo` 结构，将前向算子的输入输出信息封装，供 BPROP 构建器使用：

```cpp
void DoGradGatherDInner(const std::shared_ptr<GatherD> &op,
                        const TensorPtr &x,
                        const ValuePtr &dim,
                        const TensorPtr &index) {
  // 构造梯度计算所需的信息结构
  OpGradInfo op_grad_info;
  op_grad_info.op_prim = op->prim();
  op_grad_info.input_values = {x, dim, index};
  op_grad_info.output_values = op->outputs();

  // 注册到梯度计算引擎
  PyNativeAlgo::AutoGrad::OpGradGraph(op_grad_info);
}
```

---

### 反向第 4 层：REG_BPROP_BUILDER

**文件**: `mindspore/ccsrc/frontend/expander/grad/grad_array_ops.cc:997-1004`

BPROP（反向传播）构建器定义了 GatherD 算子的梯度计算逻辑：

```cpp
REG_BPROP_BUILDER("GatherD").SetUnusedInputs({i3}).SetBody(BODYFUNC(ib) {
  const auto &x = ib->GetInput(i0);
  const auto &dim = ib->GetInput(i1);
  const auto &index = ib->GetInput(i2);
  const auto &dout = ib->GetInput(i4);
  auto dx = ib->GatherDGradV2(x, dim, index, dout);
  return {dx, ib->OutZeros(dim), ib->OutZeros(index)};
});
```

**代码解析**：
- `SetUnusedInputs({i3})`：标记第 3 个输入（output）未被使用（在反向中不需要）
- `GetInput(i0)`：获取输入张量 x
- `GetInput(i1)`：获取维度 dim
- `GetInput(i2)`：获取索引 index
- `GetInput(i4)`：获取输出梯度 dout
- `GatherDGradV2`：计算输入 x 的梯度
- `OutZeros(dim)` 和 `OutZeros(index)`：dim 和 index 是不可微的，返回零梯度

---

### 反向梯度计算数学原理

**GatherD 前向操作**：

GatherD 根据指定的维度 `dim` 和索引 `index`，从输入张量 `x` 中提取值：

```
output[i][j][k] = x[index[i][j][k]][j][k]  # dim=0 的情况
output[i][j][k] = x[i][index[i][j][k]][k]  # dim=1 的情况
```

**梯度回传机制**：

1. **GatherDGradV2 的作用**：
   - 前向时，GatherD 从 `x` 的特定位置读取值到 `output`
   - 反向时，梯度需要从 `dout` 回传到 `x` 的原始位置
   - `GatherDGradV2` 实现了这个"反向索引"操作

2. **梯度计算逻辑**：
   - `dx`：在 `index` 指定的位置上累加 `dout` 的梯度，其他位置为 0
   - `ddim`：dim 是整数维度参数，不可微，返回零梯度
   - `dindex`：index 是索引张量，不可微，返回零梯度

3. **不可微输入处理**：
   - `ib->OutZeros(dim)`：维度参数不是张量，不参与梯度计算
   - `ib->OutZeros(index)`：索引张量在前向中是只读的，不需要梯度

---

## 关键文件路径速查

| 层级 | 文件路径 |
|------|----------|
| Python API | `mindspore/python/mindspore/mint/__init__.py` |
| PyBoost OP | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc` |
| Kernel 函数 | `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc` |
| Ascend 实现 | `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_0.cc` |
| aclnn 映射配置 | `mindspore/python/mindspore/ops_generate/pyboost/aclnn_config.yaml` |
| 反向定义（梯度函数） | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc` |
| BPROP Builder | `mindspore/ccsrc/frontend/expander/grad/grad_array_ops.cc` |
