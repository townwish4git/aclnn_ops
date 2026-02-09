# MindSpore mint.sub() → CANN aclnnSub 完整调用栈

> 本文档记录 `mindspore.mint.sub()` 到华为 CANN `aclnnSub` 的完整调用流程。

---

## 调用栈概览

```
mindspore.mint.sub(input, other, alpha=1)
    ↓ [Python]
_sub_instance(*args, **kwargs)
    ↓ [pybind11]
SubFunctional::Call(py::args, py::kwargs)
    ↓ [C++ PyBoost]
Pyboost_Sub_OP(prim::kPrimSub, ...)
    ↓ [C++ Kernel]
kernel::pyboost::sub() → sub_with_grad()
    ↓ [宏 CREATE_PYBOOST_OP]
OpFactory<Sub>::Get().Create(device_target, stream_id)
    ↓ [工厂模式 - 查找注册表]
执行注册时保存的 lambda 函数
    ↓ [多态创建]
std::make_shared<SubAscend>(...)
    ↓ [虚函数调用]
SubAscend::Call(input, other)
    ↓ [宏 LAUNCH_ACLNN]
LAUNCH_ACLNN(aclnnSub, device_context, stream_id, ...)
    ↓ [宏 DISPATCH_LAUNCH_KERNEL]
DISPATCH_LAUNCH_KERNEL(...)
    ↓ [宏 RUN_OP_API_ASYNC]
RUN_OP_API_ASYNC("aclnnSub", ...)
    ↓ [华为 CANN 库]
aclnnSub (Ascend NPU 硬件执行)
```

---

## 详细层级说明

### 第 1 层：Python API 入口

**文件**: `mindspore/python/mindspore/ops/functional_overload.py:557`

```python
def sub(*args, **kwargs):
    """sub(input, other, *, alpha=1) -> Tensor"""
    return _sub_instance(*args, **kwargs)
```

**说明**: `mindspore.mint.sub()` 从 `functional_overload` 模块导入。

---

### 第 2 层：Python 导入 C++ binding

**文件**: `mindspore/python/mindspore/ops/functional_overload.py:42`

```python
from mindspore._c_expression import _sub_instance
```

---

### 第 3 层：pybind11 导出

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_overload_functions.cc:1449`

```cpp
// 创建静态实例
static std::shared_ptr<SubFunctional> sub_instance = std::make_shared<SubFunctional>();

// PYBIND11_MODULE 中导出
void RegisterPyboostFunctions(py::module *m) {
  (void)py::class_<SubFunctional, Functional, std::shared_ptr<SubFunctional>>
    (*m, "SubFunctional_")
    .def("__call__", &SubFunctional::Call, "Call Sub functional.");

  m->attr("_sub_instance") = sub_instance;  // Python 中的 _sub_instance
}
```

---

### 第 4 层：SubFunctional::Call

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_overload_functions.cc`

```cpp
class SubFunctional : public Functional {
 public:
  py::object Call(const py::args &args, const py::kwargs &kwargs) {
    static mindspore::pynative::PythonArgParser parser({
      "SubScalar(tensor|number input, number|!tensor other, *, number alpha=1)",
      "SubExt(tensor|number input, tensor|number other, *, number alpha=1)"
    }, "sub");

    auto parse_args = parser.Parse(args.ptr(), kwargs.ptr(), false);
    auto backend = DeviceManagerConf::GetInstance()->device_type();

    switch (parse_args.GetOvertLoadIndex()) {
      case 0: {  // SubScalar
        auto res = Pyboost_SubScalar_OP(...);
        return py::reinterpret_steal<py::object>(res);
      }
      case 1: {  // SubExt
        auto res = Pyboost_Sub_OP(prim::kPrimSub,
                                  parse_args.src_types_,
                                  parse_args.Convert<Value>(0),
                                  parse_args.Convert<Value>(1),
                                  parse_args.Convert<Scalar>(2));
        return py::reinterpret_steal<py::object>(res);
      }
    }
  }
};
```

**关键逻辑**: 根据参数类型选择重载（SubScalar 或 SubExt）。

---

### 第 5 层：Pyboost_Sub_OP

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc:8422`

```cpp
PyObject* Pyboost_Sub_OP(const PrimitivePtr &prim,
                         const std::vector<ops::OP_DTYPE>& source_type,
                         const ValuePtr& input,
                         const ValuePtr& other,
                         const ScalarPtr& alpha) {
  auto op_run_info = PyNativeAlgo::PyBoost::Init_Pyboost(prim);

  // ValuePtr -> TensorPtr 转换
  auto cast_input_tensor = PyNativeAlgo::PyBoost::CastValuePtrToTensorPtr(input);
  auto cast_other_tensor = PyNativeAlgo::PyBoost::CastValuePtrToTensorPtr(other);
  auto cast_alpha = PyNativeAlgo::PyBoost::CastValuePtrToScalarPtr(alpha);

  // 调用 kernel 层
  auto outputs = kernel::pyboost::sub(cast_input_tensor,
                                      cast_other_tensor,
                                      cast_alpha);
  return outputs;
}
```

---

### 第 6 层：kernel::pyboost::sub

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:7568`

```cpp
mindspore::tensor::TensorPtr sub(const mindspore::tensor::TensorPtr &input,
                                 const mindspore::tensor::TensorPtr &other,
                                 const mindspore::ScalarPtr &alpha) {
  return sub_with_grad(input, other, alpha);
}
```

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc`

```cpp
mindspore::tensor::TensorPtr sub_with_grad(const mindspore::tensor::TensorPtr &input,
                                           const mindspore::tensor::TensorPtr &other,
                                           const mindspore::ScalarPtr &alpha) {
  // 确定目标设备
  device::DeviceType device_target;
  if (EnableDispatch()) {
    device_target = get_device(input, other, alpha);
  } else {
    device_target = GetDeviceTarget();
  }

  OpRunStatus::Get().HeterBarrier(device_target);

  // 【关键】工厂模式创建算子对象
  auto op = CREATE_PYBOOST_OP(Sub, device_target);

  // 多态调用
  auto output = op->Call(input, other, alpha);

  // 【关键】注册梯度回调（反向传播入口）
  static auto sub_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().SubGradFuncObj;
  if (sub_grad_func){
    sub_grad_func(op, input, other, alpha);
  }

  return output;
}
```

---

### 第 7 层：CREATE_PYBOOST_OP 宏 → OpFactory::Create

**文件**: `mindspore/ccsrc/include/pynative/utils/pyboost/op_register.h:74-75`

```cpp
#define CREATE_PYBOOST_OP(NAME, DEVICE) \
  mindspore::kernel::pyboost::OpFactory<mindspore::kernel::pyboost::NAME>::Get().Create(DEVICE, CurrentStream::id())
```

---

### 第 8 层：MS_REG_PYBOOST_OP 注册机制

**文件**: `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_1.cc:462`

```cpp
// 程序启动时静态初始化
MS_REG_PYBOOST_OP(Ascend, Sub);
```

**展开后**:
```cpp
static const OpRegister<Sub> g_SubAscend_PyBoost_reg(
  device::DeviceType::kAscend,
  []() {
    return std::make_shared<SubAscend>(
      prim::kPrimSub,
      runtime::OpRunner::GetDeviceContext(device::DeviceType::kAscend)
    );
  }
);
```

---

### 第 9 层：SubAscend::Call

**文件**: `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_1.cc:462`

```cpp
mindspore::tensor::TensorPtr SubAscend::Call(
    const mindspore::tensor::TensorPtr &input_tensor,
    const mindspore::tensor::TensorPtr &other_tensor,
    const mindspore::ScalarPtr &alpha) {

  InferOutput(input_tensor, other_tensor, alpha);

  auto op = get_op();

  PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(),
                                input_tensor, other_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, op->stream_id(), outputs_);

  // 异步执行
  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>(
      [op, input_tensor, other_tensor, alpha, this]() {
        auto device_context = op->device_context();
        const auto &outputs = op->outputs();

        PyBoostUtils::MallocOpInputs(device_context, input_tensor, other_tensor);
        PyBoostUtils::MallocOpOutputs(device_context, outputs);

        // 调用 ACLNN
        LAUNCH_ACLNN(aclnnSub, device_context, op->stream_id(),
                     input_tensor, other_tensor, alpha, outputs[0]);
      }));

  return outputs_[0];
}
```

---

### 第 10 层：LAUNCH_ACLNN 宏

**文件**: `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/aclnn_utils.h:139-185`

```cpp
#define LAUNCH_ACLNN(aclnn_api, device_context, stream_id, ...)           \
  do {                                                                    \
    static const std::string aclnn_name = #aclnn_api;  // "aclnnSub"      \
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

### 第 11 层：CANN aclnnSub

**华为 CANN 库接口**:
```cpp
aclnnSub(GetWorkspaceSizeFunc getSizeFunc,
         RunApiFunc runFunc,
         aclTensor* input,
         aclTensor* other,
         aclScalar* alpha,
         aclTensor* output);
```

---

## 反向调用栈（Backward）

> 本章节记录 `Sub` 算子的反向传播（梯度计算）完整调用流程。

### 反向调用栈概览

```
sub_with_grad() [正向结束时注册梯度回调]
    ↓ [注册梯度回调]
sub_grad_func(op, input, other, alpha)  // SubGradFuncObj
    ↓ [C++ PyBoost 梯度框架]
DoGradSub(op, input, other, alpha)
    ↓ [检查是否需要梯度]
DoGradSubInner(op, input, other, alpha, output_value)
    ↓ [构建梯度信息]
PyNativeAlgo::PyBoost::DoGrad(op, grad_info, async_status)
    ↓ [梯度扩展器框架]
REG_BPROP_BUILDER("Sub")  // 执行 BPROP 构建器
    ↓ [计算梯度]
dout = 上游梯度
    ↓
dx = dout           (input的梯度)
dy = -dout          (other的梯度，取负)
    ↓ [BinopGradCommon处理广播]
返回 {dx_cast, dy_cast}
```

---

### 反向第 1 层：梯度回调注册

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc`

```cpp
// 注册梯度回调
static auto sub_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().SubGradFuncObj;
if (sub_grad_func){
  sub_grad_func(op, input, other, alpha);
}
```

**说明**: 正向计算完成后，立即注册梯度回调函数。`SubGradFuncObj` 是在程序启动时通过 `AutoGradFactory` 注册的梯度函数指针。

---

### 反向第 2 层：DoGradSub

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

```cpp
void DoGradSub(const kernel::pyboost::OpPtr &op,
               const mindspore::tensor::TensorPtr &input_tensor,
               const mindspore::tensor::TensorPtr &other_tensor,
               const mindspore::ScalarPtr &alpha_tensor) {
  // 检查是否需要自动求导
  bool require_grad = NeedAutoGrad();
  auto output_value = AutoGradUtil::MakeOutput(require_grad, op);

  if (require_grad) {
    DoGradSubInner(op, input_tensor, other_tensor, alpha_tensor, output_value);
  }
}
```

**关键逻辑**:
1. 检查是否需要自动求导 (`NeedAutoGrad()`)
2. 如果需要梯度，调用 `DoGradSubInner`

---

### 反向第 3 层：DoGradSubInner

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

```cpp
void DoGradSubInner(const kernel::pyboost::OpPtr &op,
                    const mindspore::tensor::TensorPtr &input_tensor,
                    const mindspore::tensor::TensorPtr &other_tensor,
                    const mindspore::ScalarPtr &alpha_tensor,
                    const ValuePtr &output_value) {
  // 构建梯度信息对象
  auto grad_info = std::make_shared<OpGradInfo>(op_type,
                                                prim::kPrimSub,
                                                std::vector<ValuePtr>{input_tensor, other_tensor, alpha_tensor},
                                                output_value);
  AutoGradUtil::SetInferOutputToGrad(grad_info, op);

  // 调用梯度计算
  PyNativeAlgo::PyBoost::DoGrad(op, grad_info, GetAsyncStatus());
}
```

**说明**: 构建 `OpGradInfo` 对象，包含算子类型、原语、输入输出值，然后调用 `DoGrad` 触发实际的梯度计算。

---

### 反向第 4 层：REG_BPROP_BUILDER (BPROP 构建器)

**文件**: `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc:1934-1947`

```cpp
REG_BPROP_BUILDER("Sub").FreeUselessValues_IO({i0, i1}, {}).SetBody(BODYFUNC(ib) {
  const auto &x = ib->GetInput(i0);      // input
  const auto &y = ib->GetInput(i1);      // other
  const auto &dout = ib->GetInput(i3);   // 上游梯度

  NodePtr dx = nullptr;
  NodePtr dy = nullptr;

  // input 的梯度：直接传递 dout
  if (x->need_compute_grad_out()) {
    dx = dout;
  }

  // other 的梯度：-dout（取负）
  if (y->need_compute_grad_out()) {
    dy = ib->Neg(dout);
  }

  // 处理广播和类型转换
  return BinopGradCommon(ib, x, y, dx, dy);
});
```

---

### 反向梯度计算数学原理

**Sub 运算定义**:
```
output = input - other  (当 alpha=1 时)
output = input - alpha * other
```

**梯度推导**:
- 对 `input` 求导: `∂output/∂input = 1` → `grad_input = dout * 1 = dout`
- 对 `other` 求导: `∂output/∂other = -alpha` → `grad_other = -dout * alpha`
- 对 `alpha` 求导: 标量不参与反向传播 → `grad_alpha = 0`

**处理广播**: 使用 `BinopGradCommon` 处理输入形状不同的情况（广播机制），它会自动将梯度规约到输入的原始形状。

---

## 核心机制说明

### 工厂模式 + 注册机制

```
程序启动时：
MS_REG_PYBOOST_OP(Ascend, Sub)
    ↓
OpRegister<Sub>(kAscend, creator_lambda)
    ↓
OpFactory<Sub>::Get().Register(kAscend, creator_lambda)
    ↓
op_creator_[kAscend] = creator_lambda

运行时：
CREATE_PYBOOST_OP(Sub, kAscend)
    ↓
OpFactory<Sub>::Get().Create(kAscend, stream_id)
    ↓
iter = op_creator_.find(kAscend)
    ↓
op = iter->second()  // 执行 lambda
    ↓
return std::make_shared<SubAscend>(...)
```

### 类继承关系

```
pyboost::OpRunner (基类)
    ↑
pyboost::Sub (纯虚接口类)
    ↑
pyboost::SubAscend (Ascend 具体实现)
```

---

## 关键文件路径速查

| 层级 | 文件路径 |
|------|----------|
| Python API | `mindspore/python/mindspore/ops/functional_overload.py` |
| pybind11 导出 | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_overload_functions.cc` |
| PyBoost OP | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc` |
| Kernel 函数 | `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc` |
| Ascend 实现 | `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_1.cc` |
| ACLNN 宏 | `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/aclnn_utils.h` |
| aclnn 映射配置 | `mindspore/python/mindspore/ops_generate/pyboost/aclnn_config.yaml` |
| **反向定义（梯度函数）** | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc` |
| **BPROP Builder** | `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc` |
