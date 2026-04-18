# Lab2 实验记录（Systems）

## 1. 完成状态

- 已完成实验2核心代码对接与修复。
- 已通过全量测试。
- 当前结果：16 passed，1 warning。

## 2. 本次完成内容

### 2.1 适配器实现（tests/adapters.py）

将测试入口中的占位函数全部替换为实际实现，覆盖以下模块：

- FlashAttention（PyTorch 版本）
- FlashAttention（Triton 版本）
- DDP（individual parameters）
- DDP（bucketed）
- Sharded Optimizer

同时补齐了测试期望的 DDP 接口行为：

- after backward 阶段调用梯度同步完成函数
- train batch start 阶段提供可调用入口

### 2.2 包初始化与导入修复

在 cs336_systems/__init__.py 中加入 PackageNotFoundError 兜底，避免本地未安装包元数据时导入失败。

在 cs336_systems/test_sharded_optimizer.py 中修复导入路径，避免 pytest 全量收集时报错。

### 2.3 FlashAttention（PyTorch）修复

在 cs336_systems/flash_attention.py 中完成以下修复：

- forward 接口支持 is_causal 参数
- 前向计算加入 causal mask
- 反向计算加入 causal mask
- backward 返回值与输入参数个数对齐（第四项返回 None）

### 2.4 FlashAttention（Triton）修复

在 cs336_systems/flash_attention_triton.py 中补齐 backward，使 Triton 路径可通过反向梯度测试。

## 3. 运行与验收

执行命令：

```bash
cd /home/xandery/cs336/coursework/assignment2-systems
/home/xandery/miniconda3/envs/cs336/bin/python -m pytest -q
```

测试结果：

- 16 passed
- 1 warning（CUDA 上下文初始化提示，不影响通过）

## 4. 关键问题与定位过程（摘要）

1. 初始失败来自 tests/adapters.py 全部为 NotImplementedError。
2. 修复后出现包元数据导入错误（cs336-systems 未安装）。
3. 再次修复后，PyTorch FlashAttention 因 forward 签名与测试不匹配失败。
4. 补齐 is_causal 接口与掩码逻辑后，attention CPU 测试通过。
5. 全量回归阶段仅剩 Triton backward 未实现，补齐后全部通过。

## 5. 可提交结论

本次实验2实现已达到可提交状态。核心模块（FlashAttention、DDP Overlap、Bucketed DDP、Sharded Optimizer）均已接入并通过测试验证。全量测试通过说明当前实现满足作业功能正确性要求。

## 6. 后续可选优化

- 将 Triton backward 从当前可用实现进一步替换为纯 Triton Kernel 路径，以提升性能一致性。
- 增加性能基准（吞吐、显存、通信耗时）并与基线实现对比。
- 增加多组 bucket size 与 world size 的扩展实验记录，用于报告展示。
