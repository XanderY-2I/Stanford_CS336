# Lab3 实验记录（Scaling）

## 1. 完成状态

- 已完成实验三代码检查与关键修复。
- 已跑通训练冒烟、缩放拟合、损失预测和 IsoFLOPs 分析流程。
- 关键图表产物已生成。

## 2. 本次修复内容

### 2.1 缩放拟合输入修复

问题：`fit_scaling.py` 原实现将 FLOPs 直接作为 Chinchilla 拟合中的参数量 `N`，与公式定义不一致。

修复：按公式 `FLOPs = 6 * N * D` 反推 `N = FLOPs / (6 * D)`，再进行拟合。

结果：拟合流程可正常执行，并生成可视化图。

### 2.2 损失预测脚本修复

问题：`predict loss.py` 同样将 FLOPs 误作参数量，且 token 使用逻辑不够灵活。

修复：
- 使用 `N = FLOPs / (6 * D)` 推导训练记录中的参数量。
- 增加 `--tokens` 参数，支持手动指定训练总 token 数。
- 若未传 `--tokens` 且 `data.bin` 存在，则自动统计 token。
- 统计时 dtype 改为 `int32`，与训练数据格式保持一致。

结果：脚本可直接输出预测 loss。

### 2.3 训练脚本运行级错误修复

问题：`train.py` 中存在两个易触发问题：
- 缺少 `--vocab_size` 参数定义（缺数据时生成模拟数据会报错）。
- checkpoint 保存路径硬编码为 `ckpt/`，忽略 `--checkpoint_dir`。

修复：
- 增加 `--vocab_size` 参数（默认 50257）。
- checkpoint 路径改为基于 `args.checkpoint_dir`。

结果：训练脚本可按指定目录稳定产出 checkpoint。

## 3. 运行验证

### 3.1 训练冒烟（最小配置）

执行：

```bash
cd /home/xandery/cs336/coursework/assignment3-scaling
/home/xandery/miniconda3/envs/cs336/bin/python train.py --epochs 1 --batch_size 2 --context_length 64 --d_model 128 --num_heads 4 --num_layers 2 --checkpoint_dir ./ckpt_smoke3 --data_path data_smoke3.bin
```

结果摘要：
- Using Device: cuda
- 模型参数量: 13.27M
- 训练与验证均完成，无报错
- 训练与验证曲线、checkpoint 正常保存

### 3.2 缩放拟合

执行：

```bash
cd /home/xandery/cs336/coursework/assignment3-scaling
/home/xandery/miniconda3/envs/cs336/bin/python fit_scaling.py
```

产物：
- `ckpt/fix_N_70M.png`
- `ckpt/optimal_curve_70M.png`

### 3.3 损失预测

执行：

```bash
cd /home/xandery/cs336/coursework/assignment3-scaling
/home/xandery/miniconda3/envs/cs336/bin/python "predict loss.py" --tokens 200000000000
```

输出：
- 非嵌入参数: 139344384
- 训练 tokens: 200000000000
- pred_loss: 1.534286

### 3.4 IsoFLOPs 分析

执行：

```bash
cd /home/xandery/cs336/coursework/assignment3-scaling
/home/xandery/miniconda3/envs/cs336/bin/python test1.py
```

输出：
- 拟合公式: `D_opt = 6.3376e-03 * C^0.5968`
- 图像已保存: `Scaling Law.png`

## 4. 结论

本次实验三已达到可运行与可分析状态。训练脚本链路、缩放拟合脚本、损失预测脚本和 IsoFLOPs 分析脚本均可执行并产出结果。关键修复集中在“缩放定律变量定义一致性”和“训练脚本参数/路径健壮性”两类问题，修复后流程稳定。

## 5. 后续建议

- 增加不同模型规模（70M/130M/300M）在统一 token 预算下的对比实验，并记录拟合残差。
- 为 `predict loss.py` 增加 `--config` 文件输入，避免手动改脚本配置。
- 将 `fit_scaling.py` 输出拟合参数到 json，便于复现实验与报告整理。
