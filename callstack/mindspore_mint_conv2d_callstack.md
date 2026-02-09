# MindSpore mint.conv2d() → CANN aclnnConvolution 完整调用栈

> 本文档记录 `mindspore.mint.conv2d()` 到华为 CANN `aclnnConvolution` 的完整调用流程。

---

## 调用栈概览

```
mindspore.mint.conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)
    ↓ [Python]
conv2d_ext() [mint/__init__.py -> ops/function/nn_func]
    ↓ [C++ PyBoost]
Pyboost_Conv2DExt_OP(prim::kPrimConv2DExt, ...)
    ↓ [C++ Kernel]
kernel::pyboost::conv2d_ext() → conv2d_ext_with_grad()
    ↓ [宏 CREATE_PYBOOST_OP]
OpFactory<Conv2DExt>::Get().Create(device_target, stream_id)
    ↓ [工厂模式]
std::make_shared<Conv2DExtAscend>(...)
    ↓ [虚函数调用]
Conv2DExtAscend::Call(input, weight, bias, stride, padding, dilation, groups)
    ↓ [宏 LAUNCH_ACLNN]
LAUNCH_ACLNN(aclnnConvolution, device_context, stream_id, ...)
    ↓ [aclnn_config.yaml:84]
aclnnConvolution (Ascend NPU 硬件执行)
```

---

## 详细层级说明

### 第 1 层：Python API 入口

**文件**: `mindspore/python/mindspore/mint/__init__.py:22`

```python
from mindspore.ops.function.nn_func import conv2d_ext as conv2d
```

**文件**: `mindspore/ops/function/nn_func.py`

```python
def conv2d_ext(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """conv2d_ext(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1) -> Tensor

    Applies a 2D convolution over an input signal.
    """
    return Conv2DExtOP(input, weight, bias, stride, padding, dilation, groups)
```

---

### 第 2 层：C++ PyBoost 调用

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_core.cc:16530`

```cpp
PyObject* Pyboost_Conv2DExt_OP(const PrimitivePtr &prim,
                               const std::vector<ops::OP_DTYPE>& source_type,
                               const ValuePtr& input,
                               const ValuePtr& weight,
                               const ValuePtr& bias,
                               const ValuePtr& stride,
                               const ValuePtr& padding,
                               const ValuePtr& dilation,
                               const Int64Ptr& groups) {
  auto op_run_info = PyNativeAlgo::PyBoost::Init_Pyboost(prim);

  auto cast_input_tensor = PyNativeAlgo::PyBoost::CastValuePtrToTensorPtr(input);
  auto cast_weight_tensor = PyNativeAlgo::PyBoost::CastValuePtrToTensorPtr(weight);

  auto outputs = kernel::pyboost::conv2d_ext(cast_input_tensor, cast_weight_tensor,
                                             bias, stride, padding, dilation, groups);
  return outputs;
}
```

---

### 第 3 层：kernel::pyboost::conv2d_ext

**文件**: `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/functions.cc:14336`

```cpp
mindspore::tensor::TensorPtr conv2d_ext(const mindspore::tensor::TensorPtr &input,
                                        const mindspore::tensor::TensorPtr &weight,
                                        const mindspore::ValuePtr &bias,
                                        const mindspore::ValuePtr &stride,
                                        const mindspore::ValuePtr &padding,
                                        const mindspore::ValuePtr &dilation,
                                        const mindspore::Int64Ptr &groups) {
  return conv2d_ext_with_grad(input, weight, bias, stride, padding, dilation, groups);
}

mindspore::tensor::TensorPtr conv2d_ext_with_grad(const mindspore::tensor::TensorPtr &input,
                                                  const mindspore::tensor::TensorPtr &weight,
                                                  const mindspore::ValuePtr &bias,
                                                  const mindspore::ValuePtr &stride,
                                                  const mindspore::ValuePtr &padding,
                                                  const mindspore::ValuePtr &dilation,
                                                  const mindspore::Int64Ptr &groups) {
  device::DeviceType device_target;
  if (EnableDispatch()) {
    device_target = get_device(input, weight, bias, stride, padding, dilation, groups);
  } else {
    device_target = GetDeviceTarget();
  }

  OpRunStatus::Get().HeterBarrier(device_target);

  auto op = CREATE_PYBOOST_OP(Conv2DExt, device_target);
  auto output = op->Call(input, weight, bias, stride, padding, dilation, groups);

  static auto conv2d_ext_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().Conv2DExtGradFuncObj;
  if (conv2d_ext_grad_func){
    conv2d_ext_grad_func(op, input, weight, bias, stride, padding, dilation, groups);
  }

  return output;
}
```

---

### 第 4 层：Conv2DExtAscend::Call

**文件**: `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/pyboost_ascend_ops_0.cc`

```cpp
mindspore::tensor::TensorPtr Conv2DExtAscend::Call(
    const mindspore::tensor::TensorPtr &input_tensor,
    const mindspore::tensor::TensorPtr &weight_tensor,
    const mindspore::ValuePtr &bias,
    const mindspore::ValuePtr &stride,
    const mindspore::ValuePtr &padding,
    const mindspore::ValuePtr &dilation,
    const mindspore::Int64Ptr &groups) {

  InferOutput(input_tensor, weight_tensor, bias, stride, padding, dilation, groups);

  auto op = get_op();

  PyBoostUtils::PrepareOpInputs(device_context_, op->stream_id(),
                                input_tensor, weight_tensor);
  PyBoostUtils::PrepareOpOutputs(device_context_, op->stream_id(), outputs_);

  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>(
      [op, input_tensor, weight_tensor, bias, stride, padding, dilation, groups, this]() {
        auto device_context = op->device_context();
        const auto &outputs = op->outputs();

        PyBoostUtils::MallocOpInputs(device_context, input_tensor, weight_tensor);
        PyBoostUtils::MallocOpOutputs(device_context, outputs);

        LAUNCH_ACLNN(aclnnConvolution, device_context, op->stream_id(),
                     input_tensor, weight_tensor, bias,
                     stride, padding, dilation, groups, outputs[0]);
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
    static const std::string aclnn_name = #aclnn_api;  // "aclnnConvolution" \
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

### 第 6 层：CANN aclnnConvolution

**华为 CANN 库接口**:
```cpp
aclnnConvolution(GetWorkspaceSizeFunc getSizeFunc,
                 RunApiFunc runFunc,
                 aclTensor* input,
                 aclTensor* weight,
                 aclTensor* bias,
                 aclIntArray* stride,
                 aclIntArray* padding,
                 aclIntArray* dilation,
                 int64_t groups,
                 aclTensor* output);
```

---

## 反向调用栈（Backward）

### 反向调用栈概览

```
conv2d_ext_with_grad() [functions.cc]
    ↓ [梯度注册回调]
Conv2DExtGradFuncObj (registered in auto_grad_impl.cc)
    ↓ [检查与分发]
DoGradConv2DExt() / DoGradConv2DExtInner()
    ↓ [构造 OpGradInfo]
OpGradInfo {input, out, dout, grad_inputs}
    ↓ [BPROP Builder]
REG_BPROP_BUILDER("Conv2D") [grad_nn_ops.cc:260-305]
    ↓ [生成反向算子]
Conv2DBackpropInput / Conv2DBackpropFilter
```

---

### 反向第 1 层：梯度回调注册

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

在 `conv2d_ext_with_grad()` 函数执行完成后，会检查并调用注册的梯度回调函数：

```cpp
// functions.cc:115-118
static auto conv2d_ext_grad_func = AutoGradFactory::Get().ops_auto_grad_registers().Conv2DExtGradFuncObj;
if (conv2d_ext_grad_func){
  conv2d_ext_grad_func(op, input, weight, bias, stride, padding, dilation, groups);
}
```

梯度回调函数在 `auto_grad_impl.cc` 中注册：

```cpp
// 在 InitAutoGradFuncObj 函数中注册 Conv2DExt 的梯度处理函数
AutoGradFactory::Get().ops_auto_grad_registers().Conv2DExtGradFuncObj =
  [](const std::shared_ptr<kernel::pyboost::OpRunner> &op,
     const TensorPtr &input, const TensorPtr &weight,
     const ValuePtr &bias, const ValuePtr &stride,
     const ValuePtr &padding, const ValuePtr &dilation,
     const Int64Ptr &groups) {
    // 构建输入向量
    std::vector<TensorPtr> inputs{input, weight};
    if (bias != nullptr) {
      inputs.push_back(bias->cast<TensorPtr>());
    }
    // 调用梯度计算
    DoGradConv2DExt(op, inputs, stride, padding, dilation, groups);
  };
```

---

### 反向第 2 层：DoGradConv2DExt

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

入口检查函数，验证输入有效性并调用内部实现：

```cpp
void DoGradConv2DExt(const std::shared_ptr<kernel::pyboost::OpRunner> &op,
                     const std::vector<TensorPtr> &inputs,
                     const ValuePtr &stride,
                     const ValuePtr &padding,
                     const ValuePtr &dilation,
                     const Int64Ptr &groups) {
  // 检查是否需要计算梯度
  bool need_grad = false;
  for (const auto &input : inputs) {
    if (input->need_compute_grad()) {
      need_grad = true;
      break;
    }
  }
  if (!need_grad) {
    return;  // 无需计算梯度，直接返回
  }

  // 获取前向输出和梯度输出
  auto outputs = op->outputs();
  MS_EXCEPTION_IF_CHECK_FAIL(outputs.size() == 1, "Conv2DExt should have 1 output");

  // 调用内部实现
  DoGradConv2DExtInner(op, inputs, outputs[0], stride, padding, dilation, groups);
}
```

---

### 反向第 3 层：DoGradConv2DExtInner

**文件**: `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc`

构造 `OpGradInfo` 并调用通用梯度计算框架：

```cpp
void DoGradConv2DExtInner(const std::shared_ptr<kernel::pyboost::OpRunner> &op,
                          const std::vector<TensorPtr> &inputs,
                          const TensorPtr &output,
                          const ValuePtr &stride,
                          const ValuePtr &padding,
                          const ValuePtr &dilation,
                          const Int64Ptr &groups) {
  // 构造梯度信息结构体
  OpGradInfo grad_info;
  grad_info.op_prim = op->primitive();  // Conv2DExt primitive
  grad_info.input_tensors = inputs;     // [input, weight, bias?]
  grad_info.output_tensors = {output};  // 前向输出

  // 设置属性
  grad_info.op_prim->set_attr("stride", stride);
  grad_info.op_prim->set_attr("pad", padding);
  grad_info.op_prim->set_attr("dilation", dilation);
  grad_info.op_prim->set_attr("groups", groups);
  grad_info.op_prim->set_attr("format", MakeValue("NCHW"));

  // 将输出标记为需要梯度
  output->set_need_compute_grad(true);

  // 调用通用梯度计算（最终会调用 REG_BPROP_BUILDER 注册的 Builder）
  (void)PyNativeAlgo::AutoGrad::GradForOp(grad_info);
}
```

---

### 反向第 4 层：REG_BPROP_BUILDER

**文件**: `mindspore/ccsrc/frontend/expander/grad/grad_nn_ops.cc` (第 260-305 行)

BPROP Builder 定义 Conv2D 的反向传播逻辑：

```cpp
REG_BPROP_BUILDER("Conv2D").FreeUselessValues(FreeTensorsOfMul).SetBody(BODYFUNC(ib) {
  const auto &x = ib->GetInput(i0);  // input
  const auto &w = ib->GetInput(i1);  // weight
  const auto &dout = ib->GetInput(i3);  // upstream gradient
  // ... get attributes: format, dilation, stride, pad_list ...

  // dx = Conv2DBackpropInput(dout, w, x_shape)
  auto dx = x->need_compute_grad_out()
              ? ib->Emit(kConv2DBackpropInputOpName, {dout, w, x_shape}, {...attrs...})
              : ib->OutZeros(x);

  // dw = Conv2DBackpropFilter(dout, x, w_shape)
  auto dw = w->need_compute_grad_out()
              ? ib->Emit("Conv2DBackpropFilter", {dout, x, w_shape}, {...attrs...})
              : ib->OutZeros(w);

  return {dx, dw};
});
```

**关键点说明**：

1. **输入索引**：`i0=input`, `i1=weight`, `i2=bias` (可选), `i3=dout`
2. **属性传递**：stride, padding, dilation, groups 等属性从原算子继承
3. **条件计算**：通过 `need_compute_grad_out()` 判断是否需要计算对应梯度
4. **零值输出**：`ib->OutZeros()` 用于返回全零梯度（当不需要计算时）

---

### 反向梯度计算数学原理

Conv2D 是复杂的滑动窗口操作，其梯度计算使用专门的反向传播算子：

#### 1. 输入梯度 dX

$$dX = \text{Conv2DBackpropInput}(dout, W)$$

- 将上游梯度 `dout` 与权重 `W` 进行转置卷积（Transposed Convolution）
- 使用与正向相同的 stride, padding, dilation 参数
- 输出形状与输入 `X` 相同

#### 2. 权重梯度 dW

$$dW = \text{Conv2DBackpropFilter}(dout, X)$$

- 将上游梯度 `dout` 与输入 `X` 进行卷积，计算权重梯度
- 本质上是输入与输出梯度的互相关运算
- 输出形状与权重 `W` 相同

#### 3. 参数复用

反向传播算子复用正向的卷积参数：

| 参数 | 正向 Conv2D | 反向 Conv2DBackpropInput | 反向 Conv2DBackpropFilter |
|------|-------------|--------------------------|---------------------------|
| stride | (s_h, s_w) | (s_h, s_w) | (s_h, s_w) |
| padding | (p_h, p_w) | (p_h, p_w) | (p_h, p_w) |
| dilation | (d_h, d_w) | (d_h, d_w) | (d_h, d_w) |
| groups | g | g | g |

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
| BPROP Builder | `mindspore/ccsrc/frontend/expander/grad/grad_nn_ops.cc` |
