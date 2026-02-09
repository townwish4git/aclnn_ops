# MindSpore mint.div() → CANN aclnnDiv 完整调用栈

> 本文档记录 `mindspore.mint.div()` 到华为 CANN `aclnnDiv` 的完整调用流程。

---

## 调用栈概览

```
mindspore.mint.div(input, other)
    ↓ [Python]
_div_instance(*args, **kwargs)
    ↓ [pybind11]
DivFunctional::Call(py::args, py::kwargs)
    ↓ [C++ PyBoost]
Pyboost_Div_OP(prim::kPrimDiv, ...)
    ↓ [C++ Kernel]
kernel::pyboost::div() → div_with_grad()
    ↓ [宏 CREATE_PYBOOST_OP]
OpFactory<Div>::Get().Create(device_target, stream_id)
    ↓ [工厂模式]
std::make_shared<DivAscend>(...)
    ↓ [虚函数调用]
DivAscend::Call(input, other)
    ↓ [宏 LAUNCH_ACLNN]
LAUNCH_ACLNN(aclnnDiv, device_context, stream_id, ...)
    ↓ [华为 CANN 库]
aclnnDiv (Ascend NPU 硬件执行)
```

---

## 详细层级说明

### 第 1 层：Python API 入口

**文件**: `mindspore/python/mindspore/ops/functional_overload.py:1677`

```python
def div(*args, **kwargs):
    """div(input, other) -> Tensor"""
    return _div_instance(*args, **kwargs)
```

---

### 第 2 层：Python 导入 C++ binding

**文件**: `mindspore/python/mindspore/ops/functional_overload.py:42`

```python
from mindspore._c_expression import _div_instance
```

---

### 第 3 层：pybind11 导出

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_overload_functions.cc`

```cpp
static std::shared_ptr<DivFunctional> div_instance = std::make_shared<DivFunctional>();

void RegisterPyboostFunctions(py::module *m) {
  m->attr("_div_instance") = div_instance;
}
```

---

### 第 4 层：DivFunctional::Call

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_overload_functions.cc:2854`

```cpp
class DivFunctional : public Functional {
 public:
  py::object Call(const py::args &args, const py::kwargs &kwargs) {
    static mindspore::pynative::PythonArgParser parser({
      "Div(tensor input, tensor other)",
      "DivScalar(tensor input, scalar other)"
    }, "div");

    auto parse_args = parser.Parse(args.ptr(), kwargs.ptr(), false);
    auto backend = DeviceManagerConf::GetInstance()->device_type();

    switch (parse_args.GetOvertLoadIndex()) {
      case 0: {  // Div
        auto res = Pyboost_Div_OP(prim::kPrimDiv, ...);
        return py::reinterpret_steal<py::object>(res);
      }
      case 1: {  // DivScalar
        auto res = Pyboost_DivScalar_OP(prim::kPrimDivScalar, ...);
        return py::reinterpret_steal<py::object>(res);
      }
    }
  }
};
```

---

### 第 5 层：Pyboost_Div_OP

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc:12022`

```cpp
PyObject* Pyboost_Div_OP(const PrimitivePtr &prim,
                         const std::vector<ops::OP_DTYPE>& source_type,
                         const ValuePtr& input,
                         const ValuePtr& other) {
  auto op_run_info = PyNativeAlgo::PyBoost::Init_Pyboost(prim);

  auto cast_input_tensor = PyNativeAlgo::PyBoost::CastValuePtrToTensorPtr(input);
  auto cast_other_tensor = PyNativeAlgo::PyBoost::CastValuePtrToTensorPtr(other);

  auto outputs = kernel::pyboost::div(cast_input_tensor, cast_other_tensor);
  return outputs;
}
```

---

### 第 6 层：kernel::pyboost::div

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:10617`

```cpp
mindspore::tensor::TensorPtr div(const mindspore::tensor::TensorPtr &input,
                                 const mindspore::tensor::TensorPtr &other) {
  return div_with_grad(input, other);
}

mindspore::tensor::TensorPtr div_with_grad(const mindspore::tensor::TensorPtr &input,
                                           const mindspore::tensor::TensorPtr &other) {
  device::DeviceType device_target;
  if (EnableDispatch()) {
    device_target = get_device(input, other);
  } else {
    device_target = GetDeviceTarget();
  }

  OpRunStatus::Get().HeterBarrier(device_target);

  auto op = CREATE_PYBOOST_OP(Div, device_target);
  auto output = op->Call(input, other);

  static auto div_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().DivGradFuncObj;
  if (div_grad_func){
    div_grad_func(op, input, other);
  }

  return output;
}
```

---

### 第 7 层：DivAscend::Call

**文件**: `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_3.cc:3709`

```cpp
mindspore::tensor::TensorPtr DivAscend::Call(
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

        LAUNCH_ACLNN(aclnnDiv, device_context, op->stream_id(),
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
    static const std::string aclnn_name = #aclnn_api;  // "aclnnDiv"      \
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

### 第 9 层：CANN aclnnDiv

**华为 CANN 库接口**:
```cpp
aclnnDiv(GetWorkspaceSizeFunc getSizeFunc,
         RunApiFunc runFunc,
         aclTensor* input,
         aclTensor* other,
         aclTensor* output);
```

---

## 反向调用栈（Backward）

### 反向调用栈概览

```
div_with_grad(input, other)
    ↓ [梯度回调]
    div_grad_func(op, input, other)
    ↓ [C++ PyNative]
    DoGradDiv(op_run_info, input, other, output)
    ↓ [内部处理]
    DoGradDivInner(op_run_info, input, other, output)
    ↓ [BPROP Builder]
    REG_BPROP_BUILDER("Div")  // 梯度计算实现
```

---

### 反向第 1 层：梯度回调注册

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:10617`

```cpp
mindspore::tensor::TensorPtr div_with_grad(const mindspore::tensor::TensorPtr &input,
                                           const mindspore::tensor::TensorPtr &other) {
  // ... 前向调用 ...

  static auto div_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().DivGradFuncObj;
  if (div_grad_func){
    div_grad_func(op, input, other);
  }

  return output;
}
```

---

### 反向第 2 层：DoGradDiv

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

```cpp
void DoGradDiv(const OpRunInfoPtr &op_run_info,
               const TensorPtr &input,
               const TensorPtr &other,
               const TensorPtr &output) {
  if (!op_run_info->requires_grad()) {
    return;
  }
  DoGradDivInner(op_run_info, input, other, output);
}
```

---

### 反向第 3 层：DoGradDivInner

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

```cpp
void DoGradDivInner(const OpRunInfoPtr &op_run_info,
                    const TensorPtr &input,
                    const TensorPtr &other,
                    const TensorPtr &output) {
  OpGradInfoPtr op_grad_info = std::make_shared<OpGradInfo>();
  op_grad_info->input_value = {input, other};
  op_grad_info->input_unused = {false, false};
  op_grad_info->output_value = {output};
  op_grad_info->out_grads = {nullptr};
  op_grad_info->input_grads = {nullptr, nullptr};
  op_grad_info->need_grad_input_index = {0, 1};
  op_grad_info->grad_flags = {input->need_compute_grad_out(),
                              other->need_compute_grad_out()};

  // 注册反向梯度计算
  PyNativeAlgo::PyBoost::Grad::BuildOpGradInfo(op_run_info, op_grad_info);
}
```

---

### 反向第 4 层：REG_BPROP_BUILDER

**文件**: `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc:2097-2116`

```cpp
REG_BPROP_BUILDER("Div").FreeUselessValues(FreeTensorsOfDiv).SetBody(BODYFUNC(ib) {
  const auto &x = ib->GetInput(i0);
  const auto &y = ib->GetInput(i1);
  const auto &out = ib->GetInput(i2);
  const auto &dout = ib->GetInput(i3);
  NodePtr bc_dx = nullptr;
  NodePtr bc_dy = nullptr;
  auto x_dtype_id = ib->GetDtypeId(x);
  bc_dx = ib->Div(dout, y);
  if (y->need_compute_grad_out()) {
    bc_dy = -dout * ib->Div(out, y);
  }
  auto result = BinopGradCommon(ib, x, y, bc_dx, bc_dy);
  bool is_complex = (x_dtype_id == kNumberTypeComplex64 || x_dtype_id == kNumberTypeComplex128);
  if (is_complex) {
    result[i0] = ib->Conj(result[i0]);
    result[i1] = y->need_compute_grad_out() ? ib->Conj(result[i1]) : ib->OutZeros(y);
  }
  return result;
});
```

---

### 反向梯度计算数学原理

对于除法操作 `output = x / y`，其梯度计算推导如下：

**前向计算**:
```
output = x / y
```

**梯度推导**:

根据链式法则，设上游梯度为 `dout`（即 `dL/doutput`）：

1. **对 x 的梯度**:
```
grad_x = dL/dx = dL/doutput * doutput/dx
       = dout * (1/y)
       = dout / y
```

2. **对 y 的梯度**:
```
grad_y = dL/dy = dL/doutput * doutput/dy
       = dout * (-x / (y * y))
       = -dout * (x / y) / y
       = -dout * output / y
```

**代码实现对应**:
- `bc_dx = ib->Div(dout, y)` 对应 `grad_x = dout / y`
- `bc_dy = -dout * ib->Div(out, y)` 对应 `grad_y = -dout * output / y`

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
