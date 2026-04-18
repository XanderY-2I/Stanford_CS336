# Lab1 本地执行记录（RTX 4060 Laptop）

## 1. 结论（先看这里）

- 当前环境已经可以使用 CUDA 训练（`Using Device: cuda`）。
- baseline 与 3 个 ablation 在本机都可以跑通训练流程，不存在显存无法运行的问题。
- `no_RMSNorm` 在验证阶段出现 `NaN`，更可能是实验现象（训练稳定性变差），不是硬件故障。

## 2. 本机实测结果（本次实际执行）

- Baseline (`train.py`, 3 epoch): 训练正常，最终 Val Loss = `2.6957`
- Post-Norm (`post_Norm_train.py`, 3 epoch): 训练正常，最终 Val Loss = `2.6876`
- SiLU (`SiLU_train.py`, 3 epoch): 训练正常，最终 Val Loss = `2.8070`
- No-RMSNorm (`not_RMSNorm_train.py`, 2 epoch): 训练过程不稳定，Val Loss = `NaN`

显存占用（脚本统计 `memory_allocated`）大约在 0.86GB 到 1.40GB 区间。

## 3. 本地完整执行顺序（推荐）

1. 先跑 baseline（2-5 epoch）
2. 跑 post-norm（2-5 epoch）
3. 跑 SiLU（2-5 epoch）
4. 跑 no-rmsnorm（先 1-2 epoch 观察 NaN）

## 4. 可直接复制命令

### 4.1 Baseline

```bash
cd /home/xandery/cs336/coursework/assignment1-basics
/home/xandery/miniconda3/envs/cs336/bin/python train.py \
	--epochs 3 \
	--batch_size 16 \
	--context_length 128 \
	--d_model 256 \
	--num_heads 8 \
	--num_layers 6 \
	--lr 3e-4 \
	--min_lr 3e-5 \
	--checkpoint_dir ./ckpt_local_full \
	--data_path Assignment1_Ablations/data.in
```

### 4.2 Ablation: No RMSNorm

```bash
cd /home/xandery/cs336/coursework/assignment1-basics/Assignment1_Ablations
/home/xandery/miniconda3/envs/cs336/bin/python not_RMSNorm_train.py \
	--epochs 2 \
	--batch_size 16 \
	--context_length 128 \
	--d_model 256 \
	--num_heads 8 \
	--num_layers 6 \
	--lr 3e-4 \
	--min_lr 3e-5 \
	--checkpoint_dir ./no_RMSNorm \
	--data_path data.in
```

### 4.3 Ablation: Post-Norm

```bash
cd /home/xandery/cs336/coursework/assignment1-basics/Assignment1_Ablations
/home/xandery/miniconda3/envs/cs336/bin/python post_Norm_train.py \
	--epochs 3 \
	--batch_size 16 \
	--context_length 128 \
	--d_model 256 \
	--num_heads 8 \
	--num_layers 6 \
	--lr 3e-4 \
	--min_lr 3e-5 \
	--checkpoint_dir ./post_Norm \
	--data_path data.in
```

### 4.4 Ablation: SiLU

```bash
cd /home/xandery/cs336/coursework/assignment1-basics/Assignment1_Ablations
/home/xandery/miniconda3/envs/cs336/bin/python SiLU_train.py \
	--epochs 3 \
	--batch_size 16 \
	--context_length 128 \
	--d_model 256 \
	--num_heads 8 \
	--num_layers 6 \
	--lr 3e-4 \
	--min_lr 3e-5 \
	--checkpoint_dir ./SiLU \
	--data_path data.in
```

## 5. 实验记录模板（跑完直接填）

### Baseline
- Epoch: 3
- 最终 Train Loss: 2.6115
- 最终 Val Loss: 2.6957
- 观察: 收敛稳定，PPL 持续下降。

### No RMSNorm
- Epoch: 2
- 最终 Train Loss: 0.0000（日志统计失真）
- 最终 Val Loss: NaN
- 是否出现 NaN: 是
- 观察: 第 1 轮验证已 NaN，第 2 轮训练统计塌陷，说明无归一化配置明显不稳定。

### Post-Norm
- Epoch: 3
- 最终 Train Loss: 2.6048
- 最终 Val Loss: 2.6876
- 观察: 与 baseline 接近，验证略优。

### SiLU
- Epoch: 3
- 最终 Train Loss: 2.7510
- 最终 Val Loss: 2.8070
- 观察: 可稳定收敛，但最终验证略差于 baseline/post-norm。

## 6. 说明

- 如果你只做“可跑通 + 对比趋势”，本地即可完成。
- 如果你想拉长 epoch、扩大数据，优先迁移到云平台以节省时间。

## 7. 可提交结论（可直接使用）

本实验在本地 RTX 4060 Laptop GPU 上完成了 baseline 与 3 组消融对比，训练均采用相同的数据与主要超参数设置（除消融项外保持一致）。从最终验证损失来看，Post-Norm（2.6876）略优于 Baseline（2.6957），说明在本任务当前配置下，后归一化结构有轻微收益；SiLU 版本（2.8070）可稳定收敛，但整体性能弱于 Baseline，表明将 SwiGLU 替换为 SiLU 在当前模型规模与训练轮数下没有带来提升。No-RMSNorm 版本在验证阶段持续出现 NaN，且后续训练统计异常，说明移除归一化会显著破坏训练稳定性。

综合来看，本实验支持以下结论：
- 归一化层对 Transformer 训练稳定性是关键组件，直接移除会导致训练崩溃。
- 在本任务设置中，Post-Norm 与 Baseline 性能接近且略优。
- SwiGLU 在当前设置下优于纯 SiLU 变体，体现了门控结构对表达能力与优化过程的价值。

## 8. 局限与后续计划

- 当前对比基于固定 epoch（2-3）与固定学习率调度，结论主要反映中短程训练行为。
- 若需要更强说服力，可在云端增加训练轮数，并重复 2-3 次不同随机种子后报告均值与方差。
- 对 No-RMSNorm 可尝试更小学习率与更强梯度裁剪进行稳定性补充实验，但不改变其核心结论：无归一化显著不稳定。

## 9. 如何判断是否符合预期结果

可按“先看可运行性，再看消融逻辑一致性”的方式判断。

### 9.1 可运行性判定

- 训练与验证都能完整结束，不中途报错退出。
- 每个 epoch 都有可解释的 Train Loss 与 Val Loss。
- 输出了 checkpoint 与曲线文件。
- 生成脚本可加载对应 checkpoint 并正常生成文本。

### 9.2 消融逻辑判定

- Baseline: 应稳定收敛，Train/Val Loss 持续下降。
- Post-Norm: 应与 Baseline 接近，可能略优或略差，但应稳定。
- SiLU: 应可收敛，但不保证优于 Baseline。
- No-RMSNorm: 稳定性显著下降是合理现象，出现 NaN 或发散可视为有效实验结论。

### 9.3 本实验判定结论

- Baseline、Post-Norm、SiLU 均稳定收敛。
- No-RMSNorm 出现 NaN，符合“去除 block 内归一化会显著降低稳定性”的预期。
- 因此本组实验整体符合预期结果。

## 10. 关于 No-RMSNorm 的说明

README 中“完全移除归一化层”的表述与代码实现存在细微差异。

- 实际实现中移除的是 Transformer block 内的 `norm1/norm2`。
- 模型末尾的 `norm_final` 仍保留。

因此更准确的描述应是：No-RMSNorm 版本移除了 block 内归一化，而非移除全模型全部归一化。
