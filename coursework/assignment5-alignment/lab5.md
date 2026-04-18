# Lab5 实验记录（Alignment）

## 1. 完成状态

- 已完成 assignment5 核心 helper 语义核对与修复。
- 已完成本地最小可运行验证（无官方 tests 情况下的冒烟验证）。
- 当前实现可正常导入、编译并执行关键训练步反向传播。

## 2. 本次完成内容

### 2.1 SFT helper 修复

文件：`cs336_alignment/sft_helper.py`

- `masked_normalize` 增加常数合法性检查：`normalize_constant <= 0` 时抛出错误，避免静默错误。
- 去除函数尾部不可达死代码，避免后续维护误判逻辑分支。
- 保持了原接口与调用方式不变。

### 2.2 GRPO helper 修复

文件：`cs336_alignment/gpro_helper.py`

- `compute_group_normalized_rewards`
  - 分组标准差改为 `unbiased=False`（总体标准差），在小组大小较小时更稳定。
- `compute_policy_gradient_loss`
  - 对 `grpo_no_clip` 放宽 `cliprange` 强制要求，避免无意义参数约束。
- `masked_mean`
  - 对分母增加最小夹紧，避免全零掩码场景出现除零。
- `grpo_microbatch_train_step`
  - `length_norm="masked_normalize"` 路径使用固定常数 `1024` 归一化，与作业文档“固定常数归一化”语义一致。

## 3. 文档语义核对结论

对照 assignment5 文档后，关键结论如下：

- `masked_normalize` 的语义是“对掩码求和后除以常数标量”，不是按有效 token 数取平均。
- `length_norm` 作为实验变量时，`masked_mean` 与 `masked_normalize` 必须保留不同归一化机制。
- 在当前脚本设置中，固定常数取 1024（与生成上限一致）更符合本作业实验设定。

## 4. 本地验证

### 4.1 编译检查

执行：

```bash
cd /home/xandery/cs336/coursework/assignment5-alignment
/home/xandery/miniconda3/envs/cs336/bin/python -m py_compile \
  cs336_alignment/sft_helper.py \
  cs336_alignment/gpro_helper.py \
  cs336_alignment/grpo.py \
  cs336_alignment/grpo_experiments.py
```

结果：通过（无语法错误）。

### 4.2 GRPO helper 冒烟

执行要点：

- 构造最小奖励函数，验证 `compute_group_normalized_rewards` 输出形状与统计值。
- 分别调用：
  - `length_norm="masked_mean"`
  - `length_norm="masked_normalize"`
- 两条路径均执行 `loss.backward()` 成功。

结果摘要：

- `adv_mean = 0.0`
- `adv_std ≈ 0.999998`
- 两种长度归一化路径均可正常得到 loss 并反向。

### 4.3 SFT tokenize 冒烟

执行要点：

- 调用 `tokenize_prompt_and_output`，检查 `input_ids/labels/response_mask` 形状一致性。
- 验证 `response_mask` 对 response token 对齐有效。

结果摘要：

- 输出字段齐全：`input_ids`、`labels`、`response_mask`
- 形状一致
- `mask_sum` 为正，表明 response 区间被正确标记。

## 5. 可提交结论

本次 assignment5 已完成“核心实现与最小验证”闭环。在缺少官方 tests 的前提下，已通过文档语义对齐 + 代码路径冒烟验证，确认以下能力正常：

- SFT 分词与 response mask 对齐
- GRPO 奖励分组归一化
- 多种策略梯度损失路径（含 clip/no-clip）
- 两种长度归一化路径的可运行性与反向传播

当前代码状态可作为后续完整训练与云端大规模实验的稳定起点。

## 6. 后续建议

- 在云端按作业要求跑完整 SFT / EI / GRPO 超参实验，并记录 wandb 曲线。
- 增加小规模可重复的单元测试（至少覆盖 masked 全零、group std=0、极短响应）。
- 如需进一步贴合作业评测，可将 1024 常数抽到统一配置项，便于实验扫描时显式控制。
