# CANN ACLNN 算子接入 MindSpore 并暴露为 mindspore.mint.my_custom_op 指南

将一个 CANN ACLNN 算子接入 MindSpore 并暴露为 `mindspore.mint.my_custom_op` 需要改动以下文件：

## 1. 确定接入模式

MindSpore 支持两种主要的算子实现层级，开发者需要了解它们的区别：

### 1.1 PyBoost 模式（即时执行）

**用途**：PyNative（即时执行）模式下的高性能算子执行
**特点**：
- 运行时动态推断输出 Shape/Type，即时分配内存
- 支持异步执行和设备任务调度
- 所有算子最终都通过 PyBoost 层暴露给 Python

**子模式**：
- **自动生成**：配置 `aclnn_config.yaml`，代码生成器自动创建 PyBoost 实现
- **自定义手写**：在 `pyboost_impl/customize/` 中手写 `OpRunner` 子类

### 1.2 Kernel Mod 模式（图编译）

**用途**：Graph（图编译）模式下的算子执行
**特点**：
- Shape/Type 推断在图编译阶段完成，运行时只执行 Launch
- 继承自 `AclnnKernelMod` 基类
- 适用于需要自定义预处理或调用多个 ACLNN 接口的场景

**文件位置**：`kernel_mod_impl/customize/`

### 1.3 重要概念：同名类的区别

**注意**：两个层级可能有**同名但不同**的类：

| 层级 | 类名示例 | 继承基类 | 用途 |
|------|---------|---------|------|
| **PyBoost 层** | `AddExtAscend` | `OpRunner` | 即时执行，包含 `InferOutput()` |
| **Kernel Mod 层** | `AddExtAscend` | `AclnnKernelMod` | 图编译，只实现 `Launch()` |

PyBoost 层的类在 `pyboost_impl/auto_generate/` 或 `pyboost_impl/customize/` 中定义。
Kernel Mod 层的类在 `kernel_mod_impl/customize/` 中定义。

### 1.4 模式选择决策

```
算子是否简单（直接映射单个 ACLNN 接口）？
    ├── 是 → 使用【PyBoost 自动生成模式】
    │         配置 aclnn_config.yaml
    │
    └── 否 → 是否需要支持 Graph 模式？
              ├── 是 → 实现【Kernel Mod + PyBoost】两层
              │         kernel_mod_impl/customize/
              │         pyboost_impl/customize/
              │
              └── 否 → 仅实现【PyBoost 自定义】
                        pyboost_impl/customize/
```

---

## 2. 需要改动的文件清单

### 算子定义（必须）

| 文件 | 用途 |
|------|------|
| `mindspore/ops/op_def/yaml/{op_name}.yaml` | 算子定义（输入、输出、属性）|

### 推理实现（两种模式都需要）

| 文件 | 用途 | 说明 |
|------|------|------|
| `mindspore/ops/infer/ops_func_impl/{op_name}.h` | 输出 shape/data type 推理头文件 | 两种模式共用 |
| `mindspore/ops/infer/ops_func_impl/{op_name}.cc` | 推理实现 | **PyBoost**: 运行时通过 `InferOutput()` 调用<br>**Kernel Mod**: 图编译阶段由框架调用 |

**重要说明**：
- **PyBoost 模式**：必须在算子实现中调用 `InferOutput()`，运行时动态推断输出
- **Kernel Mod 模式**：框架在图编译时调用推理实现，Kernel 内部不需要执行推断
- 推理实现文件是两种模式**共用的基础设施**，都必须提供

### 反向定义（必须，支持自动微分）

| 文件 | 用途 |
|------|------|
| `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc` | BPROP Builder 定义（核心梯度计算逻辑）|

**注意**: 以下反向相关文件由代码自动生成器处理，通常无需手动修改：

| 文件 | 用途 | 说明 |
|------|------|------|
| `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/auto_grad_op_reg.h` | 梯度函数类型定义 | 自动生成 |
| `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/auto_grad_impl.cc` | 梯度函数实现与注册 | 自动生成 |

### Kernel Mod 层（图编译模式，可选）

| 文件 | 用途 | 适用场景 |
|------|------|---------|
| `mindspore/ops/kernel/ascend/aclnn/kernel_mod_impl/customize/{op_name}_ascend.cc` | Kernel Mod 实现 | 需要支持 Graph 模式，或需要自定义预处理 |
| `mindspore/ops/kernel/ascend/aclnn/kernel_mod_impl/customize/{op_name}_ascend.h` | Kernel Mod 头文件 | 继承 `AclnnKernelMod`，实现 `Launch()` 和 `GetWorkSpaceInfo()` |

**注意**：Kernel Mod 层**不需要**实现 `InferOutput()`，因为：
- Shape/Type 推断在图编译阶段已完成
- 输出 tensor 由框架预先分配，通过 `outputs` 参数传入

### PyBoost 层（即时执行，必须）

| 文件 | 用途 | 适用场景 |
|------|------|---------|
| `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/customize/{op_name}.cc` | PyBoost 自定义实现 | 需要自定义预处理或多个 ACLNN 调用 |
| `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/customize/{op_name}.h` | PyBoost 头文件 | 继承 `OpRunner`，实现 `Call()` 方法，必须调用 `InferOutput()` |

**注意**：PyBoost 层**必须**调用 `InferOutput()`：
```cpp
void InferOutput(T &...args)  // 基类 OpRunner 提供
```
运行时动态推断输出 shape/type 并分配内存。

### 自动生成配置（自动生成模式）

| 文件 | 用途 |
|------|------|
| `mindspore/python/mindspore/ops_generate/pyboost/aclnn_config.yaml` | ACLNN 接口映射配置 |

### Python 层暴露到 mint

| 文件 | 用途 |
|------|------|
| `mindspore/python/mindspore/mint/__init__.py` | 将算子暴露到 mint 命名空间 |

---

## 3. 关键代码示例

### 3.1 自动生成模式配置

```yaml
# mindspore/python/mindspore/ops_generate/pyboost/aclnn_config.yaml
MyCustomOp: 'aclnnMyCustomOp'  # MindSpore算子名: aclnn接口名
```

### 3.2 自定义 Kernel Mod 实现（图编译模式）

**注意**：Kernel Mod 层**不需要**实现 `InferOutput()`，Shape/Type 推断在图编译阶段已完成。

```cpp
// mindspore/ops/kernel/ascend/aclnn/kernel_mod_impl/customize/my_custom_op_ascend.h
#include "kernel/ascend/aclnn/kernel_mod_impl/aclnn_kernel_mod.h"

namespace mindspore {
namespace kernel {
namespace my_custom_op {

class MyCustomOpAscend : public AclnnKernelMod {
 public:
  MyCustomOpAscend() : AclnnKernelMod("aclnnMyCustomOp") {}
  ~MyCustomOpAscend() = default;

  // 不需要 InferOutput()！框架在图编译阶段已完成推断
  // 只需要实现 Launch() 和 GetWorkSpaceInfo()
  bool Launch(const std::vector<KernelTensor *> &inputs,
              const std::vector<KernelTensor *> &workspace,
              const std::vector<KernelTensor *> &outputs,
              void *stream_ptr) override;

  void GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                        const std::vector<KernelTensor *> &outputs) override;
};

MS_ACLNN_KERNEL_FACTORY_REG(MyCustomOp, MyCustomOpAscend);

}  // namespace my_custom_op
}  // namespace kernel
}  // namespace mindspore
```

### 3.3 自定义 PyBoost 实现（即时执行模式）

**注意**：PyBoost 层**必须**调用 `InferOutput()` 来运行时推断输出 shape/type。

```cpp
// mindspore/ops/kernel/ascend/aclnn/pyboost_impl/customize/my_custom_op.cc
// mindspore/ops/kernel/ascend/aclnn/pyboost_impl/customize/my_custom_op.h
#include "kernel/ascend/aclnn/pyboost_impl/op_runner.h"

class MyCustomOpAscend : public OpRunner {
 public:
  // 必须实现 Call() 方法，内部调用 InferOutput()
  mindspore::tensor::TensorPtr Call(const TensorPtr &input);
};

// 实现
mindspore::tensor::TensorPtr MyCustomOpAscend::Call(const TensorPtr &input) {
  // 【关键】运行时推断输出 shape/type 并创建输出 tensor
  InferOutput(input);

  // 准备输入输出
  PyBoostUtils::PrepareOpInputs(device_context_, stream_id_, input);
  PyBoostUtils::PrepareOpOutputs(device_context_, stream_id_, outputs_);

  // 异步执行
  PyBoostUtils::DispatchRun(
    std::make_shared<runtime::PyBoostDeviceTask>(
      [this, input]() {
        LAUNCH_ACLNN(aclnnMyCustomOp, device_context_, stream_id_,
                     input, outputs_[0]);
      }));

  return outputs_[0];
}
```

**关键点对比**：

| 特性 | Kernel Mod 层 | PyBoost 层 |
|------|--------------|-----------|
| **基类** | `AclnnKernelMod` | `OpRunner` |
| **InferOutput** | ❌ 不需要 | ✅ 必须调用 |
| **输出分配** | 框架传入 `outputs` 参数 | `InferOutput()` 内部创建 |
| **执行模式** | 图编译（静态） | 即时执行（动态） |

### 3.4 暴露到 mint

```python
# mindspore/python/mindspore/mint/__init__.py
from mindspore.ops.auto_generate import my_custom_op  # 或 from ops.function

__all__ = [
    # ... 其他算子
    'my_custom_op',
]
```

---

### 3.5 反向定义（BPROP Builder）

**文件**: `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc`

```cpp
// 示例：MyCustomOp 的反向定义
// 假设 MyCustomOp 的计算为：output = func(input, other, alpha)

REG_BPROP_BUILDER("MyCustomOp").SetBody(BODYFUNC(ib) {
  // 获取输入
  const auto &x = ib->GetInput(kIndex0);      // 第一个输入
  const auto &y = ib->GetInput(kIndex1);      // 第二个输入
  const auto &alpha = ib->GetInput(kIndex2);  // 属性/标量

  // 获取上游梯度（dout）
  const auto &dout = ib->GetInput(kIndex4);
  NodePtr dx = nullptr;
  NodePtr dy = nullptr;

  // 计算 input 的梯度
  if (x->need_compute_grad_out()) {
    // 根据数学导数公式实现
    dx = ib->Mul(dout, /* 导数计算 */);
  }

  // 计算 other 的梯度
  if (y->need_compute_grad_out()) {
    dy = ib->Mul(dout, /* 导数计算 */);
  }

  // 处理广播和类型转换
  std::vector<NodePtr> ret = BinopGradCommon(ib, x, y, dx, dy);
  auto dx_cast = x->need_compute_grad_out() ? ib->Cast(ret[0], ib->GetDtype(x)) : ib->OutZeros(x);
  auto dy_cast = y->need_compute_grad_out() ? ib->Cast(ret[1], ib->GetDtype(y)) : ib->OutZeros(y);

  // 返回各输入的梯度（顺序与正向输入一致）
  // 标量/属性的梯度通常返回 OutZeros
  return {dx_cast, dy_cast, ib->OutZeros(alpha)};
});
```

**BPROP Builder 常用方法**:

| 方法 | 用途 |
|------|------|
| `ib->GetInput(index)` | 获取第 index 个输入 |
| `ib->Mul(a, b)` | 乘法操作 |
| `ib->Muls(a, scalar)` | 乘标量 |
| `ib->Cast(tensor, dtype)` | 类型转换 |
| `ib->OutZeros(tensor)` | 返回零梯度 |
| `ib->ZerosLike(tensor)` | 创建同形状的零张量 |
| `BinopGradCommon(ib, x, y, dx, dy)` | 处理广播的通用函数 |
| `x->need_compute_grad_out()` | 检查是否需要计算梯度 |

**梯度计算原理**:

对于运算 `output = f(x, y)`，反向传播时：
- `grad_x = dout * ∂f/∂x`
- `grad_y = dout * ∂f/∂y`

其中 `dout` 是上游传来的梯度（`∂loss/∂output`）。

---

## 4. 命名规范

| 组件 | 命名模式 | 示例 |
|------|---------|------|
| MindSpore 算子 | PascalCase | `MyCustomOp` |
| Kernel 类 | `{OpName}Ascend` | `MyCustomOpAscend` |
| PyBoost 函数 | `{OpName}AscendCustomize` | `MyCustomOpAscendCustomize` |
| ACLNN 接口 | `aclnn{OpName}` | `aclnnMyCustomOp` |
| Inplace 算子 | `Inplace{OpName}` | `InplaceMyCustomOp` |
| BPROP Builder | `REG_BPROP_BUILDER("{OpName}")` | `REG_BPROP_BUILDER("MyCustomOp")` |
| 梯度函数（自动生成） | `DoGrad{OpName}` | `DoGradMyCustomOp` |

---

## 5. 完整流程总结

### 5.1 PyBoost 自动生成模式（最简单）

```
1. 定义算子 YAML (op_def/yaml/)
      ↓
2. 实现推理逻辑 (ops/infer/ops_func_impl/)
      ↓
3. 配置 aclnn_config.yaml
      ↓
4. 实现反向定义 (frontend/expander/grad/grad_math_ops.cc)
      ↓
5. 重新编译 MindSpore（自动生成 PyBoost 代码）
      ↓
6. 在 mint/__init__.py 中暴露算子
```

### 5.2 PyBoost 自定义模式（需要自定义逻辑）

```
1. 定义算子 YAML (op_def/yaml/)
      ↓
2. 实现推理逻辑 (ops/infer/ops_func_impl/)
      ↓
3. 手写 PyBoost 自定义实现
   └── pyboost_impl/customize/{op_name}.cc
   └── 【必须调用 InferOutput()】
      ↓
4. 实现反向定义 (frontend/expander/grad/grad_math_ops.cc)
      ↓
5. 重新编译 MindSpore
      ↓
6. 在 mint/__init__.py 中暴露算子
```

### 5.3 Kernel Mod + PyBoost 模式（支持 Graph 模式）

```
1. 定义算子 YAML (op_def/yaml/)
      ↓
2. 实现推理逻辑 (ops/infer/ops_func_impl/)
      ↓
3. 手写 Kernel Mod 实现
   └── kernel_mod_impl/customize/{op_name}_ascend.cc
   └── 【不需要 InferOutput()，框架处理】
      ↓
4. （可选）手写 PyBoost 自定义实现
   └── pyboost_impl/customize/{op_name}.cc
   └── 【必须调用 InferOutput()】
      ↓
5. 实现反向定义 (frontend/expander/grad/grad_math_ops.cc)
      ↓
6. 重新编译 MindSpore
      ↓
7. 在 mint/__init__.py 中暴露算子
```

### 5.4 关键要点总结

**推理实现（ops/infer/）**：
- 两种模式**都需要**，是共用的基础设施
- **PyBoost**：运行时通过 `InferOutput()` 调用
- **Kernel Mod**：图编译阶段由框架调用

**InferOutput 调用位置**：
- **PyBoost 层**：`InferOutput()` 必须在 `Call()` 方法中调用
- **Kernel Mod 层**：不需要实现，框架在编译期处理

**反向定义**：
- 在 `grad_math_ops.cc` 中添加 `REG_BPROP_BUILDER("OpName")`
- 使用 `BinopGradCommon` 处理广播情况
- 非标量返回实际梯度，标量/属性返回 `ib->OutZeros()`
- 自动生成代码（`DoGradXxx` 等）由代码生成器处理

**验证反向是否生效**:
```python
import mindspore
from mindspore import mint

x = mindspore.Tensor([1.0, 2.0], mindspore.float32)
y = mindspore.Tensor([3.0, 4.0], mindspore.float32)
x.requires_grad = True
y.requires_grad = True

out = mint.my_custom_op(x, y)
out.backward()

print(f"x.grad: {x.grad}")  # 应输出有效梯度
print(f"y.grad: {y.grad}")  # 应输出有效梯度
```

---

## 6. 关键文件路径汇总

### 基础架构

| 路径 | 说明 |
|------|------|
| `mindspore/ops/kernel/ascend/aclnn/kernel_mod_impl/aclnn_kernel_mod.h` | Kernel 基类 |
| `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/template/` | PyBoost 模板文件 |
| `mindspore/python/mindspore/ops_generate/pyboost/pyboost_op_cpp_code_generator.py` | 代码生成器 |

### 自动生成文件位置（编译时生成）

| 路径 | 说明 |
|------|------|
| `mindspore/ops/kernel/ascend/aclnn/pyboost_impl/auto_generate/` | 自动生成的 PyBoost 代码 |
| `mindspore/ops/kernel/ascend/aclnn/kernel_mod_impl/aclnn_auto_gen/` | 自动生成的 Kernel 代码 |
| `mindspore/ccsrc/pynative/utils/pyboost/functions/auto_generate/` | 自动生成的梯度函数定义 |
| `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/` | 自动生成的梯度实现与注册 |

### 反向定义（手动实现）

| 路径 | 说明 |
|------|------|
| `mindspore/ccsrc/frontend/expander/grad/grad_math_ops.cc` | BPROP Builder 定义（核心反向逻辑）|
| `mindspore/ccsrc/frontend/expander/grad/` | 其他梯度定义文件目录 |

### Mint 模块

| 路径 | 说明 |
|------|------|
| `mindspore/python/mindspore/mint/__init__.py` | Mint 主入口 |
| `mindspore/python/mindspore/mint/nn/layer/` | NN 层实现 |
| `mindspore/python/mindspore/mint/nn/functional.py` | 函数式接口 |

---

## 7. 常见问题

### Q1: 为什么 Kernel Mod 层不需要实现 `InferOutput()`？

**答**：Kernel Mod 层用于**图编译模式**，其工作流程是：
1. **编译阶段**：框架调用 `ops/infer/ops_func_impl/` 中的推理实现，确定输出 shape/type
2. **运行阶段**：框架根据编译期确定的 shape 预先分配好 `outputs` tensor，通过参数传入 `Launch()`

因此 Kernel Mod 只需要实现实际的计算逻辑（`Launch()`），不需要关心 shape 推断。

### Q2: 为什么 PyBoost 层必须调用 `InferOutput()`？

**答**：PyBoost 层用于**即时执行模式**，其工作流程是：
1. Python 调用算子时，需要**立即**知道输出 shape 来分配内存
2. `InferOutput()` 在运行时动态推断输出 shape/type，并创建输出 tensor
3. 然后才能执行实际的 ACLNN 计算

如果忘记调用 `InferOutput()`，`outputs_` 将为空，导致程序崩溃。

### Q3: `add_ext_aclnn_kernel.cc` 中的 `AddExtAscend` 类为什么没有 `InferOutput()`？

**答**：这是**Kernel Mod 层**的实现：
- 文件路径：`kernel_mod_impl/customize/add_ext_aclnn_kernel.cc`
- 继承基类：`AclnnKernelMod`
- 用途：支持 Graph 模式执行
- 只实现了 `GetWorkSpaceInfo()` 和 `Launch()`

而 PyBoost 层的 `AddExtAscend` 是**另一个类**：
- 文件路径：`pyboost_impl/auto_generate/pyboost_ascend_ops_3.cc`
- 继承基类：`OpRunner`
- 用途：支持 PyNative 模式执行
- 在 `Call()` 方法中调用了 `InferOutput()`

这两个类**同名但不同**，服务于不同层级。

### Q4: 如果算子只在 PyNative 模式下使用，是否需要实现 Kernel Mod 层？

**答**：**不需要**。如果只用于 PyNative 模式：
- 简单算子：使用 PyBoost **自动生成模式**（配置 YAML）
- 复杂算子：使用 PyBoost **自定义模式**（手写 `pyboost_impl/customize/`）

只有需要支持 Graph 模式时，才需要额外实现 Kernel Mod 层。

### Q5: 推理实现（`ops/infer/ops_func_impl/`）在什么情况下会被调用？

**答**：推理实现是**两种模式共用的基础设施**：
- **PyBoost 模式**：运行时通过 `InferOutput()` → `PyBoostUtils::InferByOpDef()` 调用
- **Kernel Mod 模式**：图编译阶段由 MindSpore 框架调用

因此无论使用哪种模式，推理实现文件**都必须提供**。
