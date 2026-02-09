# MindSpore mint.cos() → CANN aclnnCos 完整调用栈

> 本文档记录 `mindspore.mint.cos()` 到华为 CANN `aclnnCos` 的完整调用流程。

**注意**: cos 算子的调用流程与 add/sub/clamp 等不同，它不经过 `functional_overload.py` 中的 `_xxx_instance` 机制，而是直接通过 `Primitive` 类调用 PyBoost。

---

## 调用栈概览

```
mindspore.mint.cos(input)
    ↓ [Python]
ops.functional.cos() / cos_op()
    ↓ [Primitive.__call__]
Cos.__call__(input) [gen_ops_prim.py]
    ↓ [直接调用 pyboost]
pyboost_cos(self, [input]) [来自 _c_expression]
    ↓ [pybind11 导出]
mindspore::pynative::Pyboost_Cos() [pyboost_registry.cc]
    ↓
Pyboost_Cos_Base() [pyboost_api.cc]
    ↓
Pyboost_Cos_OP() [pyboost_core.cc]
    ↓ [C++ Kernel]
kernel::pyboost::cos() → cos_with_grad()
    ↓ [宏 CREATE_PYBOOST_OP]
OpFactory<Cos>::Get().Create(device_target, stream_id)
    ↓ [工厂模式]
std::make_shared<CosAscend>(...)
    ↓ [虚函数调用]
CosAscend::Call(input)
    ↓ [宏 LAUNCH_ACLNN]
LAUNCH_ACLNN(aclnnCos, device_context, stream_id, ...)
    ↓ [华为 CANN 库]
aclnnCos (Ascend NPU 硬件执行)
```

---

## 详细层级说明

### 第 1 层：Python API 入口

**文件**: `mindspore/python/mindspore/mint/__init__.py:146`

```python
from mindspore.ops.functional import cos
```

**说明**: cos 是从 `ops.functional` 导入的，而不是通过 `functional_overload.py` 中的 `_cos_instance` 机制。

---

### 第 2 层：Primitive 类调用

**文件**: `mindspore/python/mindspore/ops/auto_generate/gen_ops_prim.py:7633-7658`

```python
class Cos(Primitive):
    def __init__(self):
        pass

    def __call__(self, input):
        res = pyboost_cos(self, [input])
        if not jit_context():
            return res
        if jit_context().compiled:
            return jit_context().default_output()
        return jit_context().run_op(self, res, input)

cos_op = Cos()
```

**文件**: `mindspore/python/mindspore/ops/auto_generate/gen_ops_prim.py:169`

```python
from mindspore._c_expression import pyboost_cos
```

**说明**: cos 通过 `Primitive` 子类 `Cos` 的 `__call__` 方法直接调用从 C++ 导出的 `pyboost_cos` 函数，**不经过** `functional_overload.py` 中的 `_xxx_instance` 和 `XxxFunctional::Call` 机制。

---

### 第 3 层：pybind11 导出函数

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_registry.cc:16785`

```cpp
// pybind11 导出，将 Python 的 pyboost_cos 映射到 C++ 的 Pyboost_Cos
m->def("pyboost_cos", &mindspore::pynative::Pyboost_Cos, "Encrypt the data.");
```

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_registry.cc:4008-4019`

```cpp
// C++ 被导出的函数
py::object Pyboost_Cos(const py::args &args) {
  if (args.size() != kIndex2) {
    MS_LOG(EXCEPTION) << "Two args are needed by RunOp"
                      << ", but got " << args.size();
  }
  const auto &prim = PyNativeAlgo::PyBoost::ConvertPrimitive(args[0]);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     prim->name(), false, true);
  auto res = Pyboost_Cos_Base(prim, args[1].ptr());  // 调用 Base 函数
  trace::CapturePy(args.ptr(), &res);
  return py::reinterpret_steal<py::object>(res);
}
```

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_api.cc:3360-3373`

```cpp
// Base 函数，处理参数解析和 fallback
PyObject* Pyboost_Cos_Base(const PrimitivePtr &prim, PyObject* args) {
#ifndef ENABLE_TEST
  static pynative::Converter converter(&ops::gCos);
  // ... 参数解析 ...
  return Pyboost_Cos_OP(prim, converter.source_type(), input);  // 调用 OP 函数
#else
  // ...
#endif
}
```

**说明**:
- Python 的 `pyboost_cos` 通过 pybind11 导出，链接到 C++ 的 `mindspore::pynative::Pyboost_Cos`
- `Pyboost_Cos` 调用 `Pyboost_Cos_Base` 进行参数解析
- `Pyboost_Cos_Base` 调用 `Pyboost_Cos_OP` 执行实际计算

---

### 第 4 层：C++ PyBoost OP 函数

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc:4730`

```cpp
PyObject* Pyboost_Cos_OP(const PrimitivePtr &prim,
                         const std::vector<ops::OP_DTYPE>& source_type,
                         const ValuePtr& x) {
  auto op_run_info = PyNativeAlgo::PyBoost::Init_Pyboost(prim);
  auto cast_x_tensor = PyNativeAlgo::PyBoost::CastValuePtrToTensorPtr(x);

  auto outputs = kernel::pyboost::cos(cast_x_tensor);
  return outputs;
}
```

---

### 第 5 层：kernel::pyboost::cos

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:4482`

```cpp
mindspore::tensor::TensorPtr cos(const mindspore::tensor::TensorPtr &x) {
  return cos_with_grad(x);
}

mindspore::tensor::TensorPtr cos_with_grad(const mindspore::tensor::TensorPtr &x) {
  device::DeviceType device_target;
  if (EnableDispatch()) {
    device_target = get_device(x);
  } else {
    device_target = GetDeviceTarget();
  }

  OpRunStatus::Get().HeterBarrier(device_target);

  auto op = CREATE_PYBOOST_OP(Cos, device_target);
  auto output = op->Call(x);

  static auto cos_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().CosGradFuncObj;
  if (cos_grad_func){
    cos_grad_func(op, x);
  }

  return output;
}
```

---

### 第 6 层：CosAscend::Call

**文件**: `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_3.cc:699`

```cpp
mindspore::tensor::TensorPtr CosAscend::Call(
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

        LAUNCH_ACLNN(aclnnCos, device_context, op->stream_id(),
                     x_tensor, outputs[0]);
      }));

  return outputs_[0];
}
```

---

### 第 7 层：CANN aclnnCos

**华为 CANN 库接口**:
```cpp
aclnnCos(GetWorkspaceSizeFunc getSizeFunc,
         RunApiFunc runFunc,
         aclTensor* x,
         aclTensor* output);
```

---

## 反向调用栈（Backward）

### 反向调用栈概览

```
cos_with_grad(x)
    ↓ [梯度回调检查]
  static auto cos_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().CosGradFuncObj
    ↓ [如果 require_grad 为 true]
  cos_grad_func(op, x) → DoGradCos(op, x)
    ↓ [检查是否需要梯度计算]
  DoGradCosInner(op, x, output_value)
    ↓ [构造 OpGradInfo]
  PyNativeAlgo::PyBoost::DoGrad(op, grad_info, async_status)
    ↓ [BPROP 展开器]
  REG_BPROP_BUILDER("Cos") → 计算 grad_x = dout * (-sin(x))
```

---

### 反向第 1 层：梯度回调注册

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc:17220`

```cpp
// 在初始化时注册 Cos 的梯度函数到全局工厂
const_cast<kernel::pyboost::CosGradFunc&>(
  kernel::pyboost::AutoGradFactory::Get().ops_auto_grad_registers().CosGradFuncObj
) = kernel::pyboost::CosGradFunc(DoGradCos);
```

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:4474-4477`

```cpp
// cos_with_grad 函数中获取并使用注册的梯度回调
static auto cos_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().CosGradFuncObj;
if (cos_grad_func){
  cos_grad_func(op, input);
}
```

**说明**: 在 MindSpore 启动时，所有算子的梯度函数会通过全局注册机制注册到 `AutoGradFactory` 中。`cos_with_grad` 在执行正向计算后，会检查是否需要计算梯度，如果需要则调用注册的 `CosGradFunc`。

---

### 反向第 2 层：DoGradCos

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc:4223-4240`

```cpp
void DoGradCos(const kernel::pyboost::OpPtr &op, const mindspore::tensor::TensorPtr &input_tensor) {
  static bool is_inplace_op = kernel::pyboost::GetOpTypeFromOpdef(ops::gCos) == OperatorType::kInplaceOp;
  static bool bprop_expander = true;
  static bool non_differentiable = false;
  if (!bprop_expander || non_differentiable) {
    return;
  }

  bool require_grad = NeedAutoGrad();

  auto output_value = AutoGradUtil::MakeOutput(require_grad, op);

  if (require_grad) {
    DoGradCosInner(op, input_tensor, output_value);
  } else if (is_inplace_op) {
    PyNativeAlgo::PyBoost::BumpVersionAsync(op->outputs()[0]->version());
  }
}
```

**说明**: `DoGradCos` 是梯度计算的入口函数，负责：
1. 检查是否启用 BPROP 展开器 (`bprop_expander`)
2. 检查算子是否可微 (`non_differentiable`)
3. 检查是否需要梯度计算 (`NeedAutoGrad()`)
4. 如果需要梯度，调用 `DoGradCosInner` 进行实际的梯度计算

---

### 反向第 3 层：DoGradCosInner

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc:4211-4221`

```cpp
void DoGradCosInner(const kernel::pyboost::OpPtr &op,
                    const mindspore::tensor::TensorPtr &input_tensor,
                    const ValuePtr &output_value) {
  MS_LOG(DEBUG) << "In DoGradCos";
  static auto op_type = kernel::pyboost::GetOpTypeFromOpdef(ops::gCos);
  auto grad_info = std::make_shared<OpGradInfo>(op_type,
                                                prim::kPrimCos,
                                                std::vector<ValuePtr>{input_tensor},
                                                output_value);
  AutoGradUtil::SetInferOutputToGrad(grad_info, op);
  PyNativeAlgo::PyBoost::DoGrad(op, grad_info, GetAsyncStatus());
  MS_LOG(DEBUG) << "Out DoGradCos";
}
```

**说明**: `DoGradCosInner` 负责构造 `OpGradInfo` 结构体，其中包含：
- `op_type`: 算子类型 (kCos)
- `prim::kPrimCos`: Cos 算子的 Primitive 对象
- `input_tensor`: 输入张量 x
- `output_value`: 正向计算的输出值

然后通过 `PyNativeAlgo::PyBoost::DoGrad` 将梯度计算任务分派给 BPROP 展开器。

---

### 反向第 4 层：REG_BPROP_BUILDER

**文件**: `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc:2330-2340`

```cpp
REG_BPROP_BUILDER("Cos").SetUnusedInputs({i1}).SetBody(BODYFUNC(ib) {
  const auto &x = ib->GetInput(i0);
  const auto &dout = ib->GetInput(i2);
  auto x_dtype_id = ib->GetDtypeId(x);
  if (IsComplexType(x_dtype_id)) {
    auto dx = ib->Mul(dout, ib->Neg(ib->Conj(ib->Sin(x))));
    return {dx};
  }
  auto dx = ib->Mul(dout, ib->Neg(ib->Sin(x)));
  return {dx};
});
```

**说明**: 这是 Cos 算子的 BPROP (反向传播) Builder 定义：
- `SetUnusedInputs({i1})`: 标记第 1 个输入（output）未被使用，因为 Cos 的梯度计算只需要输入 x 和梯度 dout
- `i0`: 输入 x
- `i2`: 上游传来的梯度 dout
- 对于实数类型：`dx = dout * (-sin(x))`
- 对于复数类型：`dx = dout * (-conj(sin(x)))`

---

### 反向梯度计算数学原理

Cos 算子的梯度计算公式：

```
正向计算:  output = cos(x)

反向梯度:  grad_x = dout * d(cos(x))/dx
                 = dout * (-sin(x))
                 = -dout * sin(x)
```

其中：
- `dout` 是上游算子传来的梯度 (upstream gradient)
- `sin(x)` 是 Cos 函数的导数
- 对于复数类型，需要取共轭：`grad_x = dout * (-conj(sin(x)))`

**梯度推导过程**：

```
f(x) = cos(x)
f'(x) = -sin(x)  [三角函数导数公式]

根据链式法则：
grad_x = dout * f'(x) = dout * (-sin(x))
```

---

## 两种调用模式对比

MindSpore mint 模块中的算子存在**两种**不同的调用模式：

### 模式一：Functional + pybind11 重载（如 add, sub, clamp）

```
mindspore.mint.add()
    ↓
functional_overload.py: _add_instance()  [从 _c_expression 导入]
    ↓
pybind11: AddFunctional::Call()  [解析参数重载]
    ↓
Pyboost_AddExt_OP()
```

**特点**:
- 通过 `functional_overload.py` 定义 Python API
- 使用 pybind11 导出 C++ 类 `XxxFunctional`
- 支持参数重载解析（如 AddScalar vs AddExt）
- 适用于参数类型多样的算子

**代表算子**: `add`, `sub`, `mul`, `div`, `clamp`

### 模式二：Primitive 直接调用（如 cos, sin, exp）

```
mindspore.mint.cos()
    ↓
ops.functional.cos / cos_op
    ↓
Cos.__call__()  [Primitive 子类]
    ↓
pyboost_cos()  [从 _c_expression 导入]
    ↓
mindspore::pynative::Pyboost_Cos()  [pybind11 导出]
    ↓
Pyboost_Cos_Base()  [参数解析/fallback]
    ↓
Pyboost_Cos_OP()  [核心实现]
```

**特点**:
- 通过 `gen_ops_prim.py` 中的 `Primitive` 子类定义
- Python 的 `pyboost_xxx` 通过 pybind11 导出，链接到 C++ 的 `mindspore::pynative::Pyboost_Xxx`
- 不经过 pybind11 的 `XxxFunctional` 层
- 代码路径更简洁
- 适用于参数单一的算子

**pyboost_cos 的链接关系**:
```
Python: pyboost_cos
    ↓ pybind11 m->def()
C++: mindspore::pynative::Pyboost_Cos (pyboost_registry.cc)
    ↓
C++: Pyboost_Cos_Base (pyboost_api.cc)
    ↓
C++: Pyboost_Cos_OP (pyboost_core.cc)
```

**代表算子**: `cos`, `sin`, `exp`, `log`, `sqrt`

---

## 关键文件路径速查

| 层级 | 文件路径 |
|------|----------|
| Python API | `mindspore/python/mindspore/mint/__init__.py` |
| Primitive 定义 | `mindspore/python/mindspore/ops/auto_generate/gen_ops_prim.py` |
| pybind11 导出 | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_registry.cc` |
| PyBoost Base | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_api.cc` |
| PyBoost OP | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc` |
| Kernel 函数 | `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc` |
| Ascend 实现 | `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_3.cc` |
| 反向定义（梯度函数） | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc` |
| BPROP Builder | `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc` |
