# MindSpore mint.matmul() → CANN aclnnMatmul 完整调用栈

> 本文档记录 `mindspore.mint.matmul()` 到华为 CANN `aclnnMatmul` 的完整调用流程。

---

## 调用栈概览

```
mindspore.mint.matmul(input, other)
    ↓ [Python]
matmul() [ops/functional]
    ↓ [C++ PyBoost]
Pyboost_MatMul_OP(prim::kPrimMatMul, ...)
    ↓ [C++ Kernel]
kernel::pyboost::matmul() → matmul_with_grad()
    ↓ [宏 CREATE_PYBOOST_OP]
OpFactory<MatMul>::Get().Create(device_target, stream_id)
    ↓ [工厂模式]
std::make_shared<MatMulAscend>(...)
    ↓ [虚函数调用]
MatMulAscend::Call(input, mat2, transpose_a, transpose_b)
    ↓ [宏 LAUNCH_ACLNN]
LAUNCH_ACLNN(aclnnMatmul, device_context, stream_id, ...)
    ↓ [aclnn_config.yaml:14]
aclnnMatmul (Ascend NPU 硬件执行)
```

---

## 详细层级说明

### 第 1 层：Python API 入口

**文件**: `mindspore/python/mindspore/mint/__init__.py:89`

```python
from mindspore.ops.functional import matmul
```

---

### 第 2 层：C++ PyBoost 调用

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc`

```cpp
PyObject* Pyboost_MatMul_OP(const PrimitivePtr &prim,
                            const std::vector<ops::OP_DTYPE>& source_type,
                            const ValuePtr& input,
                            const ValuePtr& mat2,
                            const BoolPtr& transpose_a,
                            const BoolPtr& transpose_b) {
  auto op_run_info = PyNativeAlgo::PyBoost::Init_Pyboost(prim);

  auto cast_input_tensor = PyNativeAlgo::PyBoost::CastValuePtrToTensorPtr(input);
  auto cast_mat2_tensor = PyNativeAlgo::PyBoost::CastValuePtrToTensorPtr(mat2);

  auto outputs = kernel::pyboost::matmul(cast_input_tensor,
                                         cast_mat2_tensor,
                                         transpose_a,
                                         transpose_b);
  return outputs;
}
```

---

### 第 3 层：kernel::pyboost::matmul

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:7176`

```cpp
mindspore::tensor::TensorPtr matmul(const mindspore::tensor::TensorPtr &input,
                                    const mindspore::tensor::TensorPtr &mat2,
                                    const mindspore::BoolPtr &transpose_a,
                                    const mindspore::BoolPtr &transpose_b) {
  return matmul_with_grad(input, mat2, transpose_a, transpose_b);
}

mindspore::tensor::TensorPtr matmul_with_grad(const mindspore::tensor::TensorPtr &input,
                                              const mindspore::tensor::TensorPtr &mat2,
                                              const mindspore::BoolPtr &transpose_a,
                                              const mindspore::BoolPtr &transpose_b) {
  device::DeviceType device_target;
  if (EnableDispatch()) {
    device_target = get_device(input, mat2);
  } else {
    device_target = GetDeviceTarget();
  }

  OpRunStatus::Get().HeterBarrier(device_target);

  auto op = CREATE_PYBOOST_OP(MatMul, device_target);
  auto output = op->Call(input, mat2, transpose_a, transpose_b);

  static auto matmul_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().MatMulGradFuncObj;
  if (matmul_grad_func){
    matmul_grad_func(op, input, mat2, transpose_a, transpose_b);
  }

  return output;
}
```

---

### 第 4 层：MatMulAscend::Call

**文件**: `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_1.cc:412`

```cpp
mindspore::tensor::TensorPtr MatMulAscend::Call(
    const mindspore::tensor::TensorPtr &input_tensor,
    const mindspore::tensor::TensorPtr &mat2_tensor,
    const mindspore::BoolPtr &transpose_a,
    const mindspore::BoolPtr &transpose_b) {

  InferOutput(input_tensor, mat2_tensor, transpose_a, transpose_b);

  auto op = get_op();

  PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(),
                                input_tensor, mat2_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, op->stream_id(), outputs_);

  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>(
      [op, input_tensor, mat2_tensor, transpose_a, transpose_b, this]() {
        auto device_context = op->device_context();
        const auto &outputs = op->outputs();

        PyBoostUtils::MallocOpInputs(device_context, input_tensor, mat2_tensor);
        PyBoostUtils::MallocOpOutputs(device_context, outputs);

        LAUNCH_ACLNN(aclnnMatmul, device_context, op->stream_id(),
                     input_tensor, mat2_tensor, outputs[0]);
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
    static const std::string aclnn_name = #aclnn_api;  // "aclnnMatmul"   \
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

### 第 6 层：CANN aclnnMatmul

**华为 CANN 库接口**:
```cpp
aclnnMatmul(GetWorkspaceSizeFunc getSizeFunc,
            RunApiFunc runFunc,
            aclTensor* input,
            aclTensor* mat2,
            aclTensor* output);
```

---

## 反向调用栈（Backward）

### 反向调用栈概览

```
matmul_with_grad() [functions.cc]
    ↓ [梯度回调检查]
matmul_grad_func(op, input, mat2, transpose_a, transpose_b)
    ↓ [C++ PyBoost AutoGrad]
DoGradMatMul(op, input, mat2, transpose_a, transpose_b)
    ↓ [梯度计算入口检查]
DoGradMatMulInner(op, input, mat2, transpose_a, transpose_b, output_value)
    ↓ [构造梯度信息并执行]
OpGradInfo → PyNativeAlgo::PyBoost::DoGrad()
    ↓ [BPROP Builder 注册]
REG_BPROP_BUILDER("MatMul") [grad_math_ops.cc]
    ↓ [实际梯度计算]
dx = matmul(dout, w^T) or matmul(dout^T, w)  // 取决于 transpose 标志
dw = matmul(x^T, dout) or matmul(x, dout^T)  // 取决于 transpose 标志
```

---

### 反向第 1 层：梯度回调注册

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:97-100`

在 `matmul_with_grad()` 函数中，前向计算完成后，会检查并调用注册的梯度回调函数：

```cpp
static auto matmul_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().MatMulGradFuncObj;
if (matmul_grad_func){
  matmul_grad_func(op, input, mat2, transpose_a, transpose_b);
}
```

这里的 `matmul_grad_func` 是在 `auto_grad_impl.cc` 中注册的 `DoGradMatMul` 函数。

---

### 反向第 2 层：DoGradMatMul

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc:7084-7101`

这是梯度计算的入口检查函数，负责判断是否需要进行梯度计算：

```cpp
void DoGradMatMul(const kernel::pyboost::OpPtr &op,
                  const mindspore::tensor::TensorPtr &input_tensor,
                  const mindspore::tensor::TensorPtr &mat2_tensor,
                  const mindspore::BoolImmPtr &transpose_a_tensor,
                  const mindspore::BoolImmPtr &transpose_b_tensor) {
  static bool is_inplace_op = kernel::pyboost::GetOpTypeFromOpdef(ops::gMatMul) == OperatorType::kInplaceOp;
  static bool bprop_expander = true;
  static bool non_differentiable = false;
  if (!bprop_expander || non_differentiable) {
    return;
  }

  bool require_grad = NeedAutoGrad();

  auto output_value = AutoGradUtil::MakeOutput(require_grad, op);

  if (require_grad) {
    DoGradMatMulInner(op, input_tensor, mat2_tensor, transpose_a_tensor, transpose_b_tensor, output_value);
  } else if (is_inplace_op) {
    PyNativeAlgo::PyBoost::BumpVersionAsync(op->outputs()[0]->version());
  }
}
```

**关键逻辑**:
- 检查 `bprop_expander` 和 `non_differentiable` 标志
- 调用 `NeedAutoGrad()` 判断是否需要计算梯度
- 如果需要梯度，调用 `DoGradMatMulInner` 执行实际计算

---

### 反向第 3 层：DoGradMatMulInner

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc:7072-7082`

该函数构造 `OpGradInfo` 对象，包含前向计算的所有信息，然后调用梯度计算框架：

```cpp
void DoGradMatMulInner(const kernel::pyboost::OpPtr &op,
                       const mindspore::tensor::TensorPtr &input_tensor,
                       const mindspore::tensor::TensorPtr &mat2_tensor,
                       const mindspore::BoolImmPtr &transpose_a_tensor,
                       const mindspore::BoolImmPtr &transpose_b_tensor,
                       const ValuePtr &output_value) {
  MS_LOG(DEBUG) << "In DoGradMatMul";
  static auto op_type = kernel::pyboost::GetOpTypeFromOpdef(ops::gMatMul);
  auto grad_info = std::make_shared<OpGradInfo>(op_type,
                                                prim::kPrimMatMul,
                                                std::vector<ValuePtr>{input_tensor, mat2_tensor, transpose_a_tensor, transpose_b_tensor},
                                                output_value);
  AutoGradUtil::SetInferOutputToGrad(grad_info, op);
  PyNativeAlgo::PyBoost::DoGrad(op, grad_info, GetAsyncStatus());
  MS_LOG(DEBUG) << "Out DoGradMatMul";
}
```

**关键逻辑**:
- 创建 `OpGradInfo` 对象，包含：
  - `op_type`: 算子类型
  - `prim::kPrimMatMul`: 算子原语
  - 输入张量列表：`{input_tensor, mat2_tensor, transpose_a_tensor, transpose_b_tensor}`
  - `output_value`: 前向输出值
- 调用 `PyNativeAlgo::PyBoost::DoGrad()` 触发实际的反向传播计算

---

### 反向第 4 层：REG_BPROP_BUILDER

**文件**: `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc:1031-1102`

这是 MatMul 算子的 BPROP（反向传播）Builder 注册，定义了实际的梯度计算逻辑：

```cpp
REG_BPROP_BUILDERS_BEGIN(GradMathOps)
REG_BPROP_BUILDER("MatMul").FreeUselessValues(FreeTensorsOfMul).SetBody(BODYFUNC(ib) {
  const auto &x = ib->GetInput(i0);     // 第一个输入矩阵
  const auto &w = ib->GetInput(i1);     // 第二个输入矩阵
  const auto &trans_a = ib->GetInput(i2);  // transpose_a 标志
  const auto &trans_b = ib->GetInput(i3);  // transpose_b 标志
  auto ta_opt = mindspore::GetScalarValue<bool>(trans_a->BuildValue());
  auto tb_opt = mindspore::GetScalarValue<bool>(trans_b->BuildValue());

  if (!ta_opt.has_value() || !tb_opt.has_value()) {
    MS_LOG_EXCEPTION << "For MatMul, got invalid 'transpose_a' or 'transpose_b'.";
  }
  auto ta = ta_opt.value();  // transpose_a 的实际值
  auto tb = tb_opt.value();  // transpose_b 的实际值

  auto x_type = ib->GetDtype(x);
  auto w_type = ib->GetDtype(w);
  const auto &dout = ib->GetInput(i5);  // 上游梯度
  NodePtr dx;
  NodePtr dw;

  // 复数类型处理（需要共轭变换）
  if (((*x_type) == (*kComplex64) && (*w_type) == (*kComplex64)) ||
      ((*x_type) == (*kComplex128) && (*w_type) == (*kComplex128))) {
    if (x->need_compute_grad_out()) {
      if (ta) {
        dx = ib->MatMul(w, (ib->Emit("Conj", {dout})), (ta && tb), (ta || (!tb)));
        dx = ib->Emit("Conj", {dx});
      } else {
        dx = ib->MatMul((ib->Emit("Conj", {dout})), w, (ta && tb), (ta || (!tb)));
        dx = ib->Emit("Conj", {dx});
      }
    } else {
      dx = ib->OutZeros(x);
    }
    if (w->need_compute_grad_out()) {
      if (tb) {
        dw = ib->MatMul((ib->Emit("Conj", {dout})), x, ((!ta) || tb), (ta && tb));
        dw = ib->Emit("Conj", {dw});
      } else {
        dw = ib->MatMul((ib->Emit("Conj", {x})), dout, ((!ta) || tb), (ta && tb));
      }
    } else {
      dw = ib->OutZeros(w);
    }
    return {dx, dw, ib->OutZeros(trans_a), ib->OutZeros(trans_b)};
  }

  // 非复数类型处理
  if (x->need_compute_grad_out()) {
    if (ta) {
      dx = ib->MatMul(w, dout, (ta && tb), (ta || (!tb)));
    } else {
      dx = ib->MatMul(dout, w, (ta && tb), (ta || (!tb)));
    }
  } else {
    dx = ib->OutZeros(x);
  }
  if (w->need_compute_grad_out()) {
    if (tb) {
      dw = ib->MatMul(dout, x, ((!ta) || tb), (ta && tb));
    } else {
      dw = ib->MatMul(x, dout, ((!ta) || tb), (ta && tb));
    }
  } else {
    dw = ib->OutZeros(w);
  }
  return {dx, dw, ib->OutZeros(trans_a), ib->OutZeros(trans_b)};
});
```

**关键逻辑解析**:

1. **输入获取**: 获取输入矩阵 `x`、`w`，以及 `transpose_a` 和 `transpose_b` 标志
2. **复数处理**: 对于复数类型，需要额外的共轭（Conj）操作
3. **dx 计算** (x 的梯度):
   - 如果 `transpose_a = false`: `dx = matmul(dout, w, ...)`  // dout @ w^T
   - 如果 `transpose_a = true`: `dx = matmul(w, dout, ...)`   // w @ dout^T
4. **dw 计算** (w 的梯度):
   - 如果 `transpose_b = false`: `dw = matmul(x, dout, ...)`  // x^T @ dout
   - 如果 `transpose_b = true`: `dw = ib->MatMul(dout, x, ...)`  // dout^T @ x
5. **返回值**: `{dx, dw, ib->OutZeros(trans_a), ib->OutZeros(trans_b)}`
   - 最后两个是 transpose 标志的梯度（标量，始终为零）

---

### 反向梯度计算数学原理

对于矩阵乘法 `Z = matmul(X, W, transpose_a, transpose_b)`，其梯度计算遵循链式法则。

#### 标准情况（transpose_a=False, transpose_b=False）

当 `Z = X @ W` 时（@ 表示矩阵乘法）：

```
Z[i,j] = sum_k X[i,k] * W[k,j]
```

**X 的梯度**:
```
dX = dZ @ W^T

即: dX[i,k] = sum_j dZ[i,j] * W[k,j]
```

**W 的梯度**:
```
dW = X^T @ dZ

即: dW[k,j] = sum_i X[i,k] * dZ[i,j]
```

#### 带转置标志的一般情况

| transpose_a | transpose_b | 前向计算 | dX (dx) | dW (dw) |
|-------------|-------------|----------|---------|---------|
| False | False | Z = X @ W | dZ @ W^T | X^T @ dZ |
| False | True | Z = X @ W^T | dZ @ W | X^T @ dZ |
| True | False | Z = X^T @ W | W @ dZ^T | X @ dZ |
| True | True | Z = X^T @ W^T | W @ dZ | X @ dZ^T |

#### 代码中的 transpose 参数解释

在 `ib->MatMul(a, b, transpose_a, transpose_b)` 调用中：

**dx 计算**:
```cpp
if (ta) {  // transpose_a = true
  dx = ib->MatMul(w, dout, (ta && tb), (ta || (!tb)));
  // 相当于: dx = matmul(w, dout^T) 或根据 tb 调整
} else {   // transpose_a = false
  dx = ib->MatMul(dout, w, (ta && tb), (ta || (!tb)));
  // 相当于: dx = matmul(dout, w^T)
}
```

**dw 计算**:
```cpp
if (tb) {  // transpose_b = true
  dw = ib->MatMul(dout, x, ((!ta) || tb), (ta && tb));
  // 相当于: dw = matmul(dout^T, x)
} else {   // transpose_b = false
  dw = ib->MatMul(x, dout, ((!ta) || tb), (ta && tb));
  // 相当于: dw = matmul(x^T, dout)
}
```

#### 维度推导示例

假设：
- X: [M, K]
- W: [K, N]
- Z = X @ W: [M, N]
- dZ: [M, N]

则：
- dX = dZ @ W^T: [M, N] @ [N, K] = [M, K]  ✓ 与 X 同维度
- dW = X^T @ dZ: [K, M] @ [M, N] = [K, N]  ✓ 与 W 同维度

---

## 关键文件路径速查

| 层级 | 文件路径 |
|------|----------|
| Python API | `mindspore/python/mindspore/mint/__init__.py` |
| PyBoost OP | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc` |
| Kernel 函数 | `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc` |
| Ascend 实现 | `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_1.cc` |
| aclnn 映射配置 | `mindspore/python/mindspore/ops_generate/pyboost/aclnn_config.yaml` |
| 反向定义（梯度函数） | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc` |
| BPROP Builder | `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc` |
