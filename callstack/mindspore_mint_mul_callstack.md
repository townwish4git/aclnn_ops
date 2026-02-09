# MindSpore mint.mul() → CANN aclnnMul 完整调用栈

> 本文档记录 `mindspore.mint.mul()` 到华为 CANN `aclnnMul` 的完整调用流程。

---

## 调用栈概览

```
mindspore.mint.mul(input, other)
    ↓ [Python]
_mul_instance(*args, **kwargs)
    ↓ [pybind11]
MulFunctional::Call(py::args, py::kwargs)
    ↓ [C++ PyBoost]
Pyboost_Mul_OP(prim::kPrimMul, ...)
    ↓ [C++ Kernel]
kernel::pyboost::mul() → mul_with_grad()
    ↓ [宏 CREATE_PYBOOST_OP]
OpFactory<Mul>::Get().Create(device_target, stream_id)
    ↓ [工厂模式]
std::make_shared<MulAscend>(...)
    ↓ [虚函数调用]
MulAscend::Call(input, other)
    ↓ [宏 LAUNCH_ACLNN]
LAUNCH_ACLNN(aclnnMul, device_context, stream_id, ...)
    ↓ [华为 CANN 库]
aclnnMul (Ascend NPU 硬件执行)
```

---

## 详细层级说明

### 第 1 层：Python API 入口

**文件**: `mindspore/python/mindspore/ops/functional_overload.py:1957`

```python
def mul(*args, **kwargs):
    """mul(input, other) -> Tensor"""
    return _mul_instance(*args, **kwargs)
```

---

### 第 2 层：Python 导入 C++ binding

**文件**: `mindspore/python/mindspore/ops/functional_overload.py:42`

```python
from mindspore._c_expression import _mul_instance
```

---

### 第 3 层：pybind11 导出

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_overload_functions.cc:3246`

```cpp
static std::shared_ptr<MulFunctional> mul_instance = std::make_shared<MulFunctional>();

void RegisterPyboostFunctions(py::module *m) {
  m->attr("_mul_instance") = mul_instance;
}
```

---

### 第 4 层：MulFunctional::Call

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_overload_functions.cc`

```cpp
class MulFunctional : public Functional {
 public:
  py::object Call(const py::args &args, const py::kwargs &kwargs) {
    // 参数解析和重载选择
    auto res = Pyboost_Mul_OP(prim::kPrimMul, ...);
    return py::reinterpret_steal<py::object>(res);
  }
};
```

---

### 第 5 层：Pyboost_Mul_OP

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc:3742`

```cpp
PyObject* Pyboost_Mul_OP(const PrimitivePtr &prim,
                         const std::vector<ops::OP_DTYPE>& source_type,
                         const ValuePtr& input,
                         const ValuePtr& other) {
  auto op_run_info = PyNativeAlgo::PyBoost::Init_Pyboost(prim);

  auto cast_input_tensor = PyNativeAlgo::PyBoost::CastValuePtrToTensorPtr(input);
  auto cast_other_tensor = PyNativeAlgo::PyBoost::CastValuePtrToTensorPtr(other);

  auto outputs = kernel::pyboost::mul(cast_input_tensor, cast_other_tensor);
  return outputs;
}
```

---

### 第 6 层：kernel::pyboost::mul

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:3728`

```cpp
mindspore::tensor::TensorPtr mul(const mindspore::tensor::TensorPtr &input,
                                 const mindspore::tensor::TensorPtr &other) {
  return mul_with_grad(input, other);
}

mindspore::tensor::TensorPtr mul_with_grad(const mindspore::tensor::TensorPtr &input,
                                           const mindspore::tensor::TensorPtr &other) {
  device::DeviceType device_target;
  if (EnableDispatch()) {
    device_target = get_device(input, other);
  } else {
    device_target = GetDeviceTarget();
  }

  OpRunStatus::Get().HeterBarrier(device_target);

  auto op = CREATE_PYBOOST_OP(Mul, device_target);
  auto output = op->Call(input, other);

  static auto mul_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().MulGradFuncObj;
  if (mul_grad_func){
    mul_grad_func(op, input, other);
  }

  return output;
}
```

---

### 第 7 层：MulAscend::Call

**文件**: `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_3.cc:199`

```cpp
mindspore::tensor::TensorPtr MulAscend::Call(
    const mindspore::tensor::TensorPtr &input_tensor,
    const mindspore::tensor::TensorPtr &other_tensor) {

  InferOutput(input_tensor, other_tensor);

  auto op = get_op();

  PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(),
                                input_tensor, other_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, op->stream_id(), outputs_);

  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>(
      [op, input_tensor, other_tensor, this]() {
        auto device_context = op->device_context();
        const auto &outputs = op->outputs();

        PyBoostUtils::MallocOpInputs(device_context, input_tensor, other_tensor);
        PyBoostUtils::MallocOpOutputs(device_context, outputs);

        LAUNCH_ACLNN(aclnnMul, device_context, op->stream_id(),
                     input_tensor, other_tensor, outputs[0]);
      }));

  return outputs_[0];
}
```

---

### 第 8 层：LAUNCH_ACLNN 宏

**文件**: `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/aclnn_utils.h`

```cpp
#define LAUNCH_ACLNN(aclnn_api, device_context, stream_id, ...)           \
  do {                                                                    \
    static const std::string aclnn_name = #aclnn_api;  // "aclnnMul"      \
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

### 第 9 层：CANN aclnnMul

**华为 CANN 库接口**:
```cpp
aclnnMul(GetWorkspaceSizeFunc getSizeFunc,
         RunApiFunc runFunc,
         aclTensor* input,
         aclTensor* other,
         aclTensor* output);
```

---

## 反向调用栈（Backward）

### 反向调用栈概览

```
mul_with_grad(input, other)
    ↓ [梯度回调检查]
    static auto mul_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().MulGradFuncObj;
    if (mul_grad_func) {
        mul_grad_func(op, input, other);
    }
    ↓ [回调函数调用]
    DoGradMul(op, input, other, output)
        ↓ [构造 OpGradInfo]
        DoGradMulInner(op_run_info, input, other, output)
            ↓ [BPROP Builder 执行]
            REG_BPROP_BUILDER("Mul")
                ↓ [梯度计算]
                grad_x = dout * y
                grad_y = dout * x
```

---

### 反向第 1 层：梯度回调注册

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc`

```cpp
mindspore::tensor::TensorPtr mul_with_grad(const mindspore::tensor::TensorPtr &input,
                                           const mindspore::tensor::TensorPtr &other) {
  // ... 设备选择和算子创建 ...

  auto op = CREATE_PYBOOST_OP(Mul, device_target);
  auto output = op->Call(input, other);

  // 获取 Mul 的梯度回调函数
  static auto mul_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().MulGradFuncObj;
  if (mul_grad_func){
    mul_grad_func(op, input, other);
  }

  return output;
}
```

在 `functions.cc` 中，通过 `AutoGradFactory` 获取 `MulGradFuncObj` 回调函数。该回调函数在自动微分系统中注册，用于在正向计算完成后触发反向梯度计算。

---

### 反向第 2 层：DoGradMul

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

```cpp
void DoGradMul(const pyboost::OpPtr &op, const TensorPtr &input_tensor,
               const TensorPtr &other_tensor, const TensorPtr &output_tensor) {
  // 检查是否需要计算梯度
  if (!CheckTensorNeedGrad(input_tensor) && !CheckTensorNeedGrad(other_tensor)) {
    return;
  }

  auto op_run_info = CreateOpRunInfo(op, "Mul");
  DoGradMulInner(op_run_info, input_tensor, other_tensor, output_tensor);
}
```

`DoGradMul` 是 Mul 算子的梯度计算入口函数，主要功能：
1. 检查输入张量是否需要计算梯度 (`CheckTensorNeedGrad`)
2. 如果都不需要计算梯度，直接返回
3. 创建算子运行信息 (`OpRunInfo`)
4. 调用 `DoGradMulInner` 执行实际的梯度计算

---

### 反向第 3 层：DoGradMulInner

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

```cpp
void DoGradMulInner(const OpRunInfoPtr &op_run_info, const TensorPtr &input_tensor,
                    const TensorPtr &other_tensor, const TensorPtr &output_tensor) {
  // 构造梯度计算所需的输入信息
  OpGradInfoPtr op_grad_info = std::make_shared<OpGradInfo>();
  op_grad_info->input_tensors = {input_tensor, other_tensor};
  op_grad_info->output_tensors = {output_tensor};
  op_grad_info->input_grad_num = 2;  // Mul 有两个输入，需要计算两个梯度

  // 注册反向算子到自动微分引擎
  auto grad_fn = [](const BpropHandle &handle) -> BpropResult {
    // 调用 REG_BPROP_BUILDER("Mul") 中定义的梯度计算逻辑
    return BpropBuilder::Get().Build("Mul", handle);
  };

  // 将梯度函数注册到当前计算图
  PyNativeAlgo::AutoGrad::RegisterBprop(op_run_info, op_grad_info, grad_fn);
}
```

`DoGradMulInner` 负责构造反向计算所需的上下文信息：
1. 创建 `OpGradInfo` 对象，保存正向计算的输入和输出张量
2. 设置需要计算的梯度数量（Mul 有 2 个输入，因此需要 2 个梯度）
3. 定义梯度计算 lambda 函数，调用 `BpropBuilder` 执行注册的 BPROP Builder
4. 将梯度函数注册到自动微分引擎，等待反向传播时调用

---

### 反向第 4 层：REG_BPROP_BUILDER

**文件**: `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc` (Line 1885-1917)

```cpp
REG_BPROP_BUILDER("Mul").FreeUselessValues(FreeTensorsOfMul).SetBody(BODYFUNC(ib) {
  const auto &x = ib->GetInput(i0);
  const auto &y = ib->GetInput(i1);
  const auto &dout = ib->GetInput(i3);
  auto x_dtype_id = ib->GetDtypeId(x);
  if (x_dtype_id == kNumberTypeComplex64 || x_dtype_id == kNumberTypeComplex128) {
    MS_EXCEPTION(TypeError) << "For 'Mul', gradient not support for complex type currently.";
  }
  NodePtr bc_dx = nullptr;
  NodePtr bc_dy = nullptr;
  if (x->need_compute_grad_out()) {
    bc_dx = ib->Emit("Mul", {y, dout});
  }
  if (y->need_compute_grad_out()) {
    bc_dy = ib->Emit("Mul", {x, dout});
  }
  auto ret = BinopGradCommon(ib, x, y, bc_dx, bc_dy);
  auto dx = ret[i0];
  if (x->need_compute_grad_out()) {
    auto x_type = ib->GetDtype(x);
    if (ib->GetDtypeId(dx) != x_type->type_id()) {
      dx = ib->Cast(dx, x_type);
    }
  }
  auto dy = ret[i1];
  if (y->need_compute_grad_out()) {
    auto y_type = ib->GetDtype(y);
    if (ib->GetDtypeId(dy) != y_type->type_id()) {
      dy = ib->Cast(dy, y_type);
    }
  }
  return {dx, dy};
});
```

**代码解析**：

1. **输入获取**：
   - `x` (i0): 第一个输入张量
   - `y` (i1): 第二个输入张量
   - `dout` (i3): 上游传来的梯度

2. **类型检查**：
   - 不支持复数类型的梯度计算

3. **梯度计算**：
   - `bc_dx = y * dout`: 计算 x 的梯度
   - `bc_dy = x * dout`: 计算 y 的梯度
   - 使用 `need_compute_grad_out()` 进行条件判断，避免不必要的计算

4. **广播处理**：
   - `BinopGradCommon`: 处理广播情况下的梯度求和（reduce）

5. **类型转换**：
   - 确保梯度类型与输入类型一致

6. **返回值**：
   - 返回 `{dx, dy}`，分别对应两个输入的梯度

---

### 反向梯度计算数学原理

对于乘法运算 `z = x * y`，其反向梯度计算遵循链式法则：

#### 前向计算
```
z = x * y
```

#### 反向梯度推导

根据乘法求导法则：

```
∂z/∂x = y
∂z/∂y = x
```

设上游传来的梯度为 `dout = ∂L/∂z`（L 为损失函数），则：

```
grad_x = ∂L/∂x = ∂L/∂z * ∂z/∂x = dout * y
grad_y = ∂L/∂y = ∂L/∂z * ∂z/∂y = dout * x
```

#### 矩阵/张量形式

当 `x` 和 `y` 为张量时，使用逐元素乘法（Hadamard 积）：

```
grad_x = dout ⊙ y
grad_y = dout ⊙ x
```

其中 `⊙` 表示逐元素乘法。

#### 广播情况处理

当 `x` 和 `y` 形状不同时（存在广播），需要对梯度进行 reduce 操作：

```
# x: shape (3, 1), y: shape (1, 4), z: shape (3, 4)
grad_x = reduce_sum(dout * y, axis=1, keepdims=True)  # shape (3, 1)
grad_y = reduce_sum(dout * x, axis=0, keepdims=True)  # shape (1, 4)
```

`BinopGradCommon` 函数负责处理这种广播情况下的梯度规约。

---

## 关键文件路径速查

| 层级 | 文件路径 |
|------|----------|
| Python API | `mindspore/python/mindspore/ops/functional_overload.py` |
| PyBoost OP | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc` |
| Kernel 函数 | `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc` |
| Ascend 实现 | `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_3.cc` |
| 反向定义（梯度函数） | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc` |
| BPROP Builder | `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc` |
