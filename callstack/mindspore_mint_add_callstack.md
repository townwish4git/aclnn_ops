# MindSpore mint.add() → CANN aclnnAdd 完整调用栈

> 本文档记录 `mindspore.mint.add()` 到华为 CANN `aclnnAdd` 的完整调用流程，可作为查询其他算子调用流程的参考模板。

---

## 调用栈概览

```
mindspore.mint.add(input, other, alpha=1)
    ↓ [Python]
_add_instance(*args, **kwargs)
    ↓ [pybind11]
AddFunctional::Call(py::args, py::kwargs)
    ↓ [C++ PyBoost]
Pyboost_AddExt_OP(prim::kPrimAddExt, ...)
    ↓ [C++ Kernel]
kernel::pyboost::add_ext() → add_ext_with_grad()
    ↓ [宏 CREATE_PYBOOST_OP]
OpFactory<AddExt>::Get().Create(device_target, stream_id)
    ↓ [工厂模式 - 查找注册表]
执行注册时保存的 lambda 函数
    ↓ [多态创建]
std::make_shared<AddExtAscend>(...)
    ↓ [虚函数调用]
AddExtAscend::Call(input, other, alpha)
    ↓ [调用 InferOutput]
OpRunner::InferOutput()  # infershape/infertype
    ↓ [三种推断方式]
DoGeneralInfer / InferBySimple / InferByOpDef
    ↓ [宏 LAUNCH_ACLNN]
LAUNCH_ACLNN(aclnnAdd, device_context, stream_id, ...)
    ↓ [宏 DISPATCH_LAUNCH_KERNEL]
DISPATCH_LAUNCH_KERNEL(...)
    ↓ [宏 RUN_OP_API_ASYNC]
RUN_OP_API_ASYNC("aclnnAdd", ...)
    ↓ [华为 CANN 库]
aclnnAdd (Ascend NPU 硬件执行)
```

---

## 详细层级说明

### 第 1 层：Python API 入口

**文件**: `mindspore/python/mindspore/ops/functional_overload.py:1606`

```python
def add(*args, **kwargs):
    """add(input, other, *, alpha=1) -> Tensor"""
    return _add_instance(*args, **kwargs)
```

**说明**: `mindspore.mint.add()` 从 `functional_overload` 模块导入。

---

### 第 2 层：Python 导入 C++ binding

**文件**: `mindspore/python/mindspore/ops/functional_overload.py:42`

```python
from mindspore._c_expression import _add_instance
```

---

### 第 3 层：pybind11 导出

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_overload_functions.cc:2852,3960-3963`

```cpp
// 创建静态实例
static std::shared_ptr<AddFunctional> add_instance = std::make_shared<AddFunctional>();

// PYBIND11_MODULE 中导出
void RegisterPyboostFunctions(py::module *m) {
  (void)py::class_<AddFunctional, Functional, std::shared_ptr<AddFunctional>>
    (*m, "AddFunctional_")
    .def("__call__", &AddFunctional::Call, "Call Add functional.");

  m->attr("_add_instance") = add_instance;  // Python 中的 _add_instance
}
```

---

### 第 4 层：Python 调用触发 C++ Call

```
Python: _add_instance(*args, **kwargs)
    ↓
pybind11: 识别到 _add_instance 是 std::shared_ptr<AddFunctional>
    ↓
pybind11: 查找 __call__ 方法（绑定到 &AddFunctional::Call）
    ↓
C++: AddFunctional::Call(py::args, py::kwargs)
```

---

### 第 5 层：AddFunctional::Call

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_overload_functions.cc:2744-2849`

```cpp
class AddFunctional : public Functional {
 public:
  py::object Call(const py::args &args, const py::kwargs &kwargs) {
    static mindspore::pynative::PythonArgParser parser({
      "AddScalar(tensor|number input, number|!tensor other, *, number alpha=1)",
      "AddExt(tensor|number input, tensor|number other, *, number alpha=1)"
    }, "add");

    auto parse_args = parser.Parse(args.ptr(), kwargs.ptr(), false);
    auto backend = DeviceManagerConf::GetInstance()->device_type();

    switch (parse_args.GetOvertLoadIndex()) {
      case 0: {  // AddScalar
        auto res = Pyboost_AddScalar_OP(...);
        return py::reinterpret_steal<py::object>(res);
      }
      case 1: {  // AddExt
        auto res = Pyboost_AddExt_OP(prim::kPrimAddExt,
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

**关键逻辑**: 根据参数类型选择重载（AddScalar 或 AddExt）。

---

### 第 6 层：Pyboost_AddExt_OP

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc:5218-5250`

```cpp
PyObject* Pyboost_AddExt_OP(const PrimitivePtr &prim,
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
  auto outputs = kernel::pyboost::add_ext(cast_input_tensor,
                                          cast_other_tensor,
                                          cast_alpha);
  return outputs;
}
```

---

### 第 7 层：kernel::pyboost::add_ext

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:4917-4918`

```cpp
mindspore::tensor::TensorPtr add_ext(const mindspore::tensor::TensorPtr &input,
                                     const mindspore::tensor::TensorPtr &other,
                                     const mindspore::ScalarPtr &alpha) {
  return add_ext_with_grad(input, other, alpha);
}
```

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:4894-4916`

```cpp
mindspore::tensor::TensorPtr add_ext_with_grad(const mindspore::tensor::TensorPtr &input,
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
  auto op = CREATE_PYBOOST_OP(AddExt, device_target);

  // 多态调用
  auto output = op->Call(input, other, alpha);

  // 【关键】注册梯度回调（反向传播入口）
  static auto add_ext_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().AddExtGradFuncObj;
  if (add_ext_grad_func){
    add_ext_grad_func(op, input, other, alpha);
  }

  return output;
}
```

**说明**: 此处通过 `AddExtGradFuncObj` 注册梯度回调函数，是**反向传播的入口点**。详见下方的"反向调用栈"章节。

---

### 第 8 层：CREATE_PYBOOST_OP 宏 → OpFactory::Create

**文件**: `mindspore/ccsrc/include/pynative/utils/pyboost/op_register.h:74-75`

```cpp
#define CREATE_PYBOOST_OP(NAME, DEVICE) \
  mindspore::kernel::pyboost::OpFactory<mindspore::kernel::pyboost::NAME>::Get().Create(DEVICE, CurrentStream::id())
```

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/template/pyboost_op_register.tpl:30-38`

```cpp
template <typename T>
std::shared_ptr<T> OpFactory<T>::Create(device::DeviceType device, uint32_t stream_id) {
  // 在注册表中查找对应设备的创建函数
  auto iter = op_creator_.find(device);
  if (iter == op_creator_.end()) {
    MS_LOG(EXCEPTION) << "Not found op " << typeid(T).name() << " on device " << device;
  }

  // 调用创建函数（返回 AddExtAscend 对象）
  auto op = iter->second();
  op->set_stream_id(stream_id);
  return op;
}
```

---

### 第 9 层：MS_REG_PYBOOST_OP 注册机制

**文件**: `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_3.cc:888`

```cpp
// 程序启动时静态初始化
MS_REG_PYBOOST_OP(Ascend, AddExt);
```

**文件**: `mindspore/ccsrc/include/pynative/utils/pyboost/op_register.h:67-72`

```cpp
#define MS_REG_PYBOOST_OP(DEVICE, clazz)                                       \
  static_assert(std::is_base_of<OpRunner, clazz>::value, " must be base of OpRunner"); \
  static const OpRegister<clazz> g_##clazz##DEVICE##_##_PyBoost_reg(           \
    device::DeviceType::k##DEVICE, []() {                                      \
      return std::make_shared<clazz##DEVICE>(                                  \
        prim::kPrim##clazz,                                                    \
        runtime::OpRunner::GetDeviceContext(device::DeviceType::k##DEVICE));   \
    });
```

**展开后**:
```cpp
static const OpRegister<AddExt> g_AddExtAscend_PyBoost_reg(
  device::DeviceType::kAscend,
  []() {
    return std::make_shared<AddExtAscend>(
      prim::kPrimAddExt,
      runtime::OpRunner::GetDeviceContext(device::DeviceType::kAscend)
    );
  }
);
```

**注册流程**:
```cpp
OpRegister<AddExt>(kAscend, creator_lambda)
    → OpFactory<AddExt>::Get().Register(kAscend, creator_lambda)
    → op_creator_[kAscend] = creator_lambda
```

---

### 第 10 层：AddExtAscend::Call

**文件**: `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_3.cc:851-888`

```cpp
mindspore::tensor::TensorPtr AddExtAscend::Call(
    const mindspore::tensor::TensorPtr &input_tensor,
    const mindspore::tensor::TensorPtr &other_tensor,
    const mindspore::ScalarPtr &alpha) {

  // 【关键】执行输出推断（infershape/infertype）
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
        LAUNCH_ACLNN(aclnnAdd, device_context, op->stream_id(),
                     input_tensor, other_tensor, alpha, outputs[0]);
      }));

  return outputs_[0];
}
```

---

### 第 10.5 层：InferOutput（infershape/infertype）

**文件**: `mindspore/ccsrc/include/pynative/utils/pyboost/op_runner.h:92-115`

```cpp
template <typename... T>
void InferOutput(T &...args) {
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyBoostInferOutput,
                                     primitive_->name(), false);
  // 尝试方式1: 使用预注册的通用推断信息
  if (output_value_simple_info_ = ops::DoGeneralInfer(primitive_, args...); output_value_simple_info_ != nullptr) {
    MS_LOG(DEBUG) << "Op " << primitive_->name() << " infer by infer_info, get output "
                  << ValueSimpleInfoToString(*output_value_simple_info_);
    PyBoostUtils::CreateOutputTensor(output_value_simple_info_, &outputs_);
    return;
  }
  // 尝试方式2: 使用简单推断函数
  else if (output_value_simple_info_ = ops::InferBySimple(primitive_, args...);
           output_value_simple_info_ != nullptr) {
    MS_LOG(DEBUG) << "Op " << primitive_->name() << " infer by simple, get output "
                  << ValueSimpleInfoToString(*output_value_simple_info_);
    PyBoostUtils::CreateOutputTensor(output_value_simple_info_, &outputs_);
    return;
  }

  // 方式3: 基于 OpDef 的抽象推断（最通用但较慢）
  GenerateInputAbstract(args...);
  output_abs_ = PyBoostUtils::InferByOpDef(primitive_, input_abs_);
  MS_EXCEPTION_IF_NULL(output_abs_);
  MS_LOG(DEBUG) << "PyBoost infer by abstract, get output " << output_abs_->ToString();
  PyBoostUtils::CreateOutputTensor(output_abs_, &outputs_);
  kAbstractConverter.CacheAbstract(output_abs_);
}
```

**说明**:
- `InferOutput` 是 `OpRunner` 基类的模板方法，负责**输出形状（shape）和数据类型（dtype）的推断**
- 三种推断方式按优先级尝试：
  1. **DoGeneralInfer**: 使用预注册的推断信息（最快）
  2. **InferBySimple**: 使用简单推断函数（模板特化）
  3. **InferByOpDef**: 基于 OpDef 的通用抽象推断（兜底方案）
- 推断完成后，调用 `CreateOutputTensor` 创建输出 Tensor（此时数据尚未计算，只有 shape/dtype 信息）

**关键概念**:
- **infershape**: 计算输出张量的形状（shape）
- **infertype**: 确定输出张量的数据类型（dtype）
- 输出 Tensor 在此阶段被创建，但内容是空的，实际计算在异步的 `LAUNCH_ACLNN` 中执行

---

### 第 11 层：LAUNCH_ACLNN 宏

**文件**: `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/aclnn_utils.h:139-185`

```cpp
#define LAUNCH_ACLNN(aclnn_api, device_context, stream_id, ...)           \
  do {                                                                    \
    static const std::string aclnn_name = #aclnn_api;  // "aclnnAdd"      \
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

### 第 12 层：DISPATCH_LAUNCH_KERNEL

**文件**: `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/aclnn_utils.h:37-51`

```cpp
#define DISPATCH_LAUNCH_KERNEL(device_context, aclnn_name, ws_ptr, ws_size, \
                               executor, stream, release_func, update_func) \
  mindspore::runtime::OpExecutor::DispatchLaunchTask(                        \
    [dev_ctx = device_context, workspace = ws_ptr, ws_size, executor,       \
     stream, release_func, update_func]() {                                  \
      dev_ctx->device_res_manager_->BindDeviceToCurrentThread(false);        \
      if (update_func != nullptr) { update_func(); }                         \
      RUN_OP_API_ASYNC(aclnn_name, workspace, ws_size, executor, stream,     \
                       release_func);                                        \
    });
```

---

### 第 13 层：RUN_OP_API_ASYNC

**文件**: `mindspore/ops/kernel/ascend/acl_ir/op_api_exec.h:462-478`

```cpp
#define RUN_OP_API_ASYNC(aclnn_api, workspace_addr, workspace_size, \
                         executor, acl_stream, release_func)        \
  do {                                                              \
    static const auto op_api_func =                               \
        mindspore::device::ascend::GetOpApiFunc(aclnn_api.c_str());\
    auto run_api_func = reinterpret_cast<RunApiFunc>(op_api_func); \
    auto api_ret = run_api_func(workspace_addr, workspace_size,    \
                                executor, acl_stream);             \
  } while (false)
```

---

### 第 14 层：CANN aclnnAdd

**华为 CANN 库接口**:
```cpp
aclnnAdd(GetWorkspaceSizeFunc getSizeFunc,
         RunApiFunc runFunc,
         aclTensor* input,
         aclTensor* other,
         aclScalar* alpha,
         aclTensor* output);
```

---

## 核心机制说明

### 1. 工厂模式 + 注册机制

```
程序启动时：
MS_REG_PYBOOST_OP(Ascend, AddExt)
    ↓
OpRegister<AddExt>(kAscend, creator_lambda)
    ↓
OpFactory<AddExt>::Get().Register(kAscend, creator_lambda)
    ↓
op_creator_[kAscend] = creator_lambda

运行时：
CREATE_PYBOOST_OP(AddExt, kAscend)
    ↓
OpFactory<AddExt>::Get().Create(kAscend, stream_id)
    ↓
iter = op_creator_.find(kAscend)
    ↓
op = iter->second()  // 执行 lambda
    ↓
return std::make_shared<AddExtAscend>(...)
```

### 2. 类继承关系

```
pyboost::OpRunner (基类)
    ↑
pyboost::AddExt (纯虚接口类)
    ↑
pyboost::AddExtAscend (Ascend 具体实现)
    ↑
pyboost::AddExtCPU (CPU 具体实现)
    ↑
pyboost::AddExtGPU (GPU 具体实现)
```

### 3. 异步执行流程

```
AddExtAscend::Call()
    ↓
PyBoostUtils::DispatchRun(PyBoostDeviceTask)
    ↓
runtime::OpExecutor::DispatchLaunchTask(lambda)
    ↓
[异步线程]
    ↓
BindDeviceToCurrentThread()
    ↓
RUN_OP_API_ASYNC(aclnnAdd, ...)
    ↓
aclnnAdd()  // CANN 执行
```

---

## 查询其他算子的方法

### 1. 确定算子名称
- Python 接口名: `mindspore.mint.xxx`
- 对应的 C++ 类名: `XxxExt`, `XxxScalar` 等

### 2. 查找关键文件

| 查询目标 | 文件/目录 | 搜索关键词 |
|---------|----------|-----------|
| Python API | `mindspore/python/mindspore/ops/functional_overload.py` | `def xxx` |
| pybind11 导出 | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_overload_functions.cc` | `class XxxFunctional` |
| PyBoost OP | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc` | `Pyboost_Xxx_OP` |
| Kernel 函数 | `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc` | `xxx_ext()` |
| Ascend 实现 | `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_*.cc` | `XxxAscend::Call` |
| 注册宏 | 同上 | `MS_REG_PYBOOST_OP(Ascend, Xxx)` |
| aclnn 映射 | `mindspore/python/mindspore/ops_generate/pyboost/aclnn_config.yaml` | `Xxx: 'aclnnXxx'` |
| **反向定义（梯度函数类型）** | `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/auto_grad_op_reg.h` | `XxxGradFunc` |
| **反向实现（梯度函数）** | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc` | `DoGradXxx` |
| **BPROP Builder（核心梯度逻辑）** | `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc` | `REG_BPROP_BUILDER("Xxx")` |

### 3. 替换模板

将本文档中的 `AddExt` 替换为目标算子名，按相同层级追踪即可。

---

## 反向调用栈（Backward）

> 本章节记录 `AddExt` 算子的反向传播（梯度计算）完整调用流程。

### 反向调用栈概览

```
add_ext_with_grad() [正向结束时注册梯度回调]
    ↓ [注册梯度回调]
add_ext_grad_func(op, input, other, alpha)  // AddExtGradFuncObj
    ↓ [C++ PyBoost 梯度框架]
DoGradAddExt(op, input, other, alpha)
    ↓ [检查是否需要梯度]
DoGradAddExtInner(op, input, other, alpha, output_value)
    ↓ [构建梯度信息]
PyNativeAlgo::PyBoost::DoGrad(op, grad_info, async_status)
    ↓ [梯度扩展器框架]
REG_BPROP_BUILDER("AddExt")  // 执行 BPROP 构建器
    ↓ [计算梯度]
dout = 上游梯度
    ↓
dx = dout  (input的梯度)
dy = dout * alpha  (other的梯度，乘以alpha系数)
    ↓ [BinopGradCommon处理广播]
返回 {dx_cast, dy_cast, ib->OutZeros(alpha)}
```

---

### 反向第 1 层：梯度回调注册

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:4903-4906`

```cpp
// 注册梯度回调
static auto add_ext_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().AddExtGradFuncObj;
if (add_ext_grad_func){
  add_ext_grad_func(op, input, other, alpha);
}
```

**说明**: 正向计算完成后，立即注册梯度回调函数。`AddExtGradFuncObj` 是在程序启动时通过 `AutoGradFactory` 注册的梯度函数指针。

---

### 反向第 2 层：DoGradAddExt

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc:4609-4622`

```cpp
void DoGradAddExt(const kernel::pyboost::OpPtr &op,
                  const mindspore::tensor::TensorPtr &input_tensor,
                  const mindspore::tensor::TensorPtr &other_tensor,
                  const mindspore::ScalarPtr &alpha_tensor) {
  static bool is_inplace_op = kernel::pyboost::GetOpTypeFromOpdef(ops::gAddExt) == OperatorType::kInplaceOp;
  static bool bprop_expander = true;
  static bool non_differentiable = false;
  if (!bprop_expander || non_differentiable) {
    return;
  }

  bool require_grad = NeedAutoGrad();

  auto output_value = AutoGradUtil::MakeOutput(require_grad, op);

  if (require_grad) {
    DoGradAddExtInner(op, input_tensor, other_tensor, alpha_tensor, output_value);
  } else if (is_inplace_op) {
    PyNativeAlgo::PyBoost::BumpVersionAsync(op->outputs()[0]->version());
  }
}
```

**关键逻辑**:
1. 检查是否需要自动求导 (`NeedAutoGrad()`)
2. 如果需要梯度，调用 `DoGradAddExtInner`
3. 如果是原地操作且不需要梯度，增加版本号

---

### 反向第 3 层：DoGradAddExtInner

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc:4593-4608`

```cpp
void DoGradAddExtInner(const kernel::pyboost::OpPtr &op,
                       const mindspore::tensor::TensorPtr &input_tensor,
                       const mindspore::tensor::TensorPtr &other_tensor,
                       const mindspore::ScalarPtr &alpha_tensor,
                       const ValuePtr &output_value) {
  MS_LOG(DEBUG) << "In DoGradAddExt";
  static auto op_type = kernel::pyboost::GetOpTypeFromOpdef(ops::gAddExt);

  // 构建梯度信息对象
  auto grad_info = std::make_shared<OpGradInfo>(op_type,
                                                prim::kPrimAddExt,
                                                std::vector<ValuePtr>{input_tensor, other_tensor, alpha_tensor},
                                                output_value);
  AutoGradUtil::SetInferOutputToGrad(grad_info, op);

  // 调用梯度计算
  PyNativeAlgo::PyBoost::DoGrad(op, grad_info, GetAsyncStatus());
  MS_LOG(DEBUG) << "Out DoGradAddExt";
}
```

**说明**: 构建 `OpGradInfo` 对象，包含算子类型、原语、输入输出值，然后调用 `DoGrad` 触发实际的梯度计算。

---

### 反向第 4 层：REG_BPROP_BUILDER (BPROP 构建器)

**文件**: `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc:1710-1740`

```cpp
REG_BPROP_BUILDER("AddExt").FreeUselessValues_IO({i0, i1}, {}).SetBody(BODYFUNC(ib) {
  const auto &x = ib->GetInput(i0);      // input
  const auto &y = ib->GetInput(i1);      // other
  const auto &alpha = ib->GetInput(i2);  // alpha scalar

  const auto &dout = ib->GetInput(i4);   // 上游梯度
  NodePtr dx = nullptr;
  NodePtr dy = nullptr;

  // input 的梯度：直接传递 dout
  if (x->need_compute_grad_out()) {
    dx = dout;
  }

  // other 的梯度：dout * alpha
  if (y->need_compute_grad_out()) {
    auto alpha_opt = GetAlpha(alpha);
    if (!alpha_opt.has_value()) {
      dy = ib->Muls(dout, alpha);  // alpha 不是常量1，需要乘法
    } else {
      if (alpha_opt.value() == 1) {
        dy = dout;  // alpha = 1，直接传递
      } else {
        dy = ib->Muls(dout, alpha);  // alpha != 1，需要乘法
      }
    }
  }

  // 处理广播和类型转换
  std::vector<NodePtr> ret = BinopGradCommon(ib, x, y, dx, dy);
  auto dx_cast = x->need_compute_grad_out() ? ib->Cast(ret[0], ib->GetDtype(x)) : ib->OutZeros(x);
  auto dy_cast = y->need_compute_grad_out() ? ib->Cast(ret[1], ib->GetDtype(y)) : ib->OutZeros(y);

  ib->MarkSharedGradTensor(dx, dy);

  // 返回三个梯度：input_grad, other_grad, alpha_grad(为零)
  return {dx_cast, dy_cast, ib->OutZeros(alpha)};
});
```

---

### 反向梯度计算数学原理

**AddExt 运算定义**:
```
output = input + alpha * other
```

**梯度推导**:
- 对 `input` 求导: `∂output/∂input = 1` → `grad_input = dout * 1 = dout`
- 对 `other` 求导: `∂output/∂other = alpha` → `grad_other = dout * alpha`
- 对 `alpha` 求导: 标量不参与反向传播 → `grad_alpha = 0`

**处理广播**: 使用 `BinopGradCommon` 处理输入形状不同的情况（广播机制），它会自动将梯度规约到输入的原始形状。

---

## 关键文件路径速查

| 层级 | 文件路径 |
|------|----------|
| Python API | `mindspore/python/mindspore/ops/functional_overload.py` |
| pybind11 导出 | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_overload_functions.cc` |
| PyBoost OP | `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc` |
| Kernel 函数 | `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc` |
| 工厂/注册头文件 | `mindspore/ccsrc/include/pynative/utils/pyboost/op_register.h` |
| 工厂实现模板 | `mindspore/ccsrc/pynative/utils/pyboost/template/pyboost_op_register.tpl` |
| Ascend 实现 | `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_*.cc` |
| Ascend 头文件 | `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/*.h` |
| ACLNN 宏 | `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/aclnn_utils.h` |
| CANN 执行 | `mindspore/ops/kernel/ascend/acl_ir/op_api_exec.h` |
| aclnn 映射配置 | `mindspore/python/mindspore/ops_generate/pyboost/aclnn_config.yaml` |
