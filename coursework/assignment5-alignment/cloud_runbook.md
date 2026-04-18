# Assignment5 + Assignment6 云端完整实验执行清单

## 0. 一键化目标

这份清单的目标是：

- 先确保环境、路径、GPU、依赖都健康
- 再按固定顺序执行 Assignment5: baseline -> SFT -> EI -> GRPO
- 接着执行 Assignment6: lm-eval demo -> evalscope demo
- 最后把结果和日志打包，直接用于写报告

---

## 1. 云端前置检查（强烈建议先跑）

```bash
cd /path/to/assignment5-alignment

# Python / uv
python --version
uv --version

# GPU
nvidia-smi

# 目录存在性
ls -la cs336_alignment
ls -la data/sft
ls -la data/gsm8k
```

如果这里有任何路径缺失，先修复路径再继续，不要直接开跑。

## 2. 环境准备

```bash
cd /path/to/assignment5-alignment
uv sync --no-install-package flash-attn
uv sync
source .venv/bin/activate
```

建议：2 卡训练（policy + vLLM 分卡），每卡 80GB 更稳。

额外建议：

- 使用 `tmux` 或 `screen` 跑长任务，避免 SSH 断连中断
- 所有运行命令都用 `tee` 留日志

## 3. 目录与路径检查

确保以下路径存在并按你机器实际路径修改脚本常量：

- 基础模型：`BASE_MODEL` / `GRPOConfig.base_model`
- 训练数据：`data/sft/sft_gpt-oss-120b.jsonl`、`data/sft/sft_gpt-oss-120b_filtered.jsonl`
- 验证数据：`data/gsm8k/test.jsonl`
- prompt：`cs336_alignment/prompts/r1_zero.prompt`

建议在运行前做一次快速验证：

```bash
python - <<'PY'
from pathlib import Path
paths = [
	'cs336_alignment/prompts/r1_zero.prompt',
	'data/sft/sft_gpt-oss-120b.jsonl',
	'data/sft/sft_gpt-oss-120b_filtered.jsonl',
	'data/gsm8k/test.jsonl',
]
for p in paths:
	print(p, 'OK' if Path(p).exists() else 'MISSING')
PY
```

## 4. 最短可执行命令流（推荐直接照跑）

```bash
cd /path/to/assignment5-alignment
source .venv/bin/activate
mkdir -p logs

# 1) zero-shot baseline
uv run python cs336_alignment/evaluate_math.py 2>&1 | tee logs/01_baseline.log

# 2) SFT sweep
uv run python cs336_alignment/sft_math_reasoning.py 2>&1 | tee logs/02_sft.log

# 3) Expert Iteration
uv run python cs336_alignment/sft_math_reasoning_ei.py 2>&1 | tee logs/03_ei.log

# 4) 看 GRPO 子命令
uv run python cs336_alignment/grpo_experiments.py --help 2>&1 | tee logs/04_grpo_help.log

# 5) GRPO 主实验与消融
uv run python cs336_alignment/grpo_experiments.py lr-sweep         2>&1 | tee logs/05_grpo_lr_sweep.log
uv run python cs336_alignment/grpo_experiments.py baselines        2>&1 | tee logs/06_grpo_baselines.log
uv run python cs336_alignment/grpo_experiments.py length-norm      2>&1 | tee logs/07_grpo_length_norm.log
uv run python cs336_alignment/grpo_experiments.py std-norm         2>&1 | tee logs/08_grpo_std_norm.log
uv run python cs336_alignment/grpo_experiments.py off-policy       2>&1 | tee logs/09_grpo_off_policy.log
uv run python cs336_alignment/grpo_experiments.py off-policy-sweep 2>&1 | tee logs/10_grpo_off_policy_sweep.log
uv run python cs336_alignment/grpo_experiments.py clip-ablation    2>&1 | tee logs/11_grpo_clip_ablation.log
uv run python cs336_alignment/grpo_experiments.py prompt-ablation  2>&1 | tee logs/12_grpo_prompt_ablation.log
```

---

## 5. 后台运行模板（防断连）

```bash
cd /path/to/assignment5-alignment
source .venv/bin/activate
mkdir -p logs

tmux new -s a5

# 在 tmux 里执行
uv run python cs336_alignment/sft_math_reasoning.py 2>&1 | tee logs/02_sft.log

# 退出 tmux: Ctrl+b 然后 d
# 重新进入: tmux attach -t a5
```

## 6. 零样本基线

```bash
uv run python cs336_alignment/evaluate_math.py
```

输出：`results/base/zero_shot_math_evaluation.jsonl`

## 7. SFT 实验（规模 sweep + filtered）

```bash
uv run python cs336_alignment/sft_math_reasoning.py
```

产出：`results/sft_experiments_*` + wandb offline 日志。

## 8. Expert Iteration

```bash
uv run python cs336_alignment/sft_math_reasoning_ei.py
```

关注指标：验证准确率、训练熵变化。

## 9. GRPO 主实验与消融

先看命令：

```bash
uv run python cs336_alignment/grpo_experiments.py --help
```

建议执行顺序：

```bash
# 学习率扫描
uv run python cs336_alignment/grpo_experiments.py lr-sweep

# baseline 对比
uv run python cs336_alignment/grpo_experiments.py baselines

# 长度归一化
uv run python cs336_alignment/grpo_experiments.py length-norm

# 组内标准差归一化
uv run python cs336_alignment/grpo_experiments.py std-norm

# off-policy 与 clip 消融
uv run python cs336_alignment/grpo_experiments.py off-policy
uv run python cs336_alignment/grpo_experiments.py off-policy-sweep
uv run python cs336_alignment/grpo_experiments.py clip-ablation

# prompt 消融
uv run python cs336_alignment/grpo_experiments.py prompt-ablation
```

## 10. 断点续跑策略

如果中断，按“步骤级”续跑，不建议混在同一条命令里重试：

- baseline 中断：重跑 baseline 即可
- SFT 中断：重新跑 SFT 脚本，保留已有 `results/sft_experiments_*`
- EI 中断：重新跑 EI，保留已有 `results/ei_*`
- GRPO 中断：从最后一个未完成子命令继续

建议每次跑前记录当前 git 状态：

```bash
git status
```

## 11. 结果汇总建议

建议每个实验记录以下最小字段：

- 配置：batch、lr、group_size、loss_type、length_norm、std_norm
- 训练：loss、entropy、clip_fraction、mean_ratio
- 验证：answer_accuracy、format_rate
- 产物：对应 `results/.../results.jsonl` 与 wandb run 名称

## 12. 结果打包（提交前）

```bash
cd /path/to/assignment5-alignment
mkdir -p deliverables

# 打包实验日志与关键结果
tar -czf deliverables/a5_results_$(date +%Y%m%d_%H%M).tar.gz \
	logs \
	results \
	wandb \
	lab5.md \
	cloud_runbook.md
```

## 13. Assignment6 环境准备与执行

推荐在独立 conda 环境中运行，避免和 assignment5 的 uv 环境冲突：

```bash
cd /path/to/cs336/coursework/assignment6-evaluation

# 1) 新环境
conda create -n cs336_eval6 python=3.10 -y
conda activate cs336_eval6

# 2) 安装依赖
pip install -U pip
pip install lm-evaluation-harness
pip install evalscope
pip install 'evalscope[app]' -U

# 3) 快速自检
python - <<'PY'
mods = ['lm_eval', 'evalscope']
for m in mods:
    try:
        __import__(m)
        print(m, 'OK')
    except Exception as e:
        print(m, 'MISSING', type(e).__name__)
PY

# 4) 运行 demo
mkdir -p logs
python lm_eval_demo.py 2>&1 | tee logs/01_lm_eval_demo.log
python evalscope_demo.py 2>&1 | tee logs/02_evalscope_demo.log

# 5) 可视化（可选）
evalscope app
```

建议先跑脚本再开 app，避免在 app 阶段发现前置输出缺失。

## 14. Assignment6 断点续跑策略

- lm_eval_demo 中断：重跑 python lm_eval_demo.py
- evalscope_demo 中断：重跑 python evalscope_demo.py
- app 中断：直接重新执行 evalscope app

每次重跑前建议检查目录：

```bash
cd /path/to/cs336/coursework/assignment6-evaluation
ls -la data
ls -la outputs
ls -la logs
```

## 15. 联合打包（A5 + A6 一次交付）

```bash
cd /path/to/cs336/coursework
mkdir -p deliverables

tar -czf deliverables/a5_a6_results_$(date +%Y%m%d_%H%M).tar.gz \
	assignment5-alignment/logs \
	assignment5-alignment/results \
	assignment5-alignment/wandb \
	assignment5-alignment/lab5.md \
	assignment5-alignment/cloud_runbook.md \
	assignment6-evaluation/logs \
	assignment6-evaluation/outputs \
	assignment6-evaluation/lab6.md \
	assignment6-evaluation/README.md
```

## 16. 快速排障（A6 补充）

- 报 lm_eval 缺失：确认当前是 cs336_eval6 环境，重新 pip install lm-evaluation-harness
- 报 evalscope 缺失：重新 pip install evalscope && pip install 'evalscope[app]' -U
- app 打不开：检查端口占用，换端口或确认云主机安全组开放
- 结果目录为空：先看 logs/01_lm_eval_demo.log 与 logs/02_evalscope_demo.log 的首个异常

## 17. 快速排障（A5）

- 报 `vllm` 缺失：确认 `uv sync` 完成且激活 `.venv`
- OOM：降低 `rollout_batch_size`、`train_batch_size`、`vllm_gpu_memory_utilization`
- 两卡冲突：固定 `device_policy` 与 `device_eval` 分离
- 结果抖动大：验证样本数提升到 >=1024，增加评估频率一致性

补充：

- `bitsandbytes` 或 `flash-attn` 报错：确认 CUDA 版本与驱动匹配
- `tokenizer/model path` 错误：优先检查脚本中硬编码的 `BASE_MODEL` 与配置对象中的 `base_model`

## 18. Kaggle 运行范围（精简版）

- 建议在 Kaggle 运行：A6（完整），A1/A3/A4（smoke 或最小验证）。
- 可在 Kaggle 运行：A2 基础测试。
- 不建议在 Kaggle 全量运行：A5 的完整 SFT/EI/GRPO（显存与时长通常不足）。

## 19. 从 GitHub 远程拉取/更新项目（Kaggle）

先在 Kaggle Notebook 设置：

1. `Settings` -> 打开 `Internet`
2. 需要 GPU 时把 `Accelerator` 设为 `GPU`

首次拉取：

```bash
!git clone https://github.com/XanderY-2I/Stanford_CS336.git /kaggle/working/Stanford_CS336
%cd /kaggle/working/Stanford_CS336
!git branch -a
!python -V
!nvidia-smi
```

已存在仓库时更新到最新：

```bash
%cd /kaggle/working/Stanford_CS336
!git fetch --all
!git reset --hard origin/main
!git pull
```

## 20. Kaggle 最短执行命令

### 20.1 A6（推荐完整跑）

```bash
%cd /kaggle/working/Stanford_CS336/coursework/assignment6-evaluation
!pip install -U pip
!pip install lm-evaluation-harness evalscope "evalscope[app]"
!mkdir -p logs
!python lm_eval_demo.py 2>&1 | tee logs/01_lm_eval_demo.log
!python evalscope_demo.py 2>&1 | tee logs/02_evalscope_demo.log
```

### 20.2 A1/A3/A4（最小验证）

```bash
# A1
%cd /kaggle/working/Stanford_CS336/coursework/assignment1-basics
!pip install torch numpy transformers tokenizers tqdm psutil matplotlib
!python train.py --epochs 1 --batch_size 8

# A3
%cd /kaggle/working/Stanford_CS336/coursework/assignment3-scaling
!pip install scipy
!python train.py --epochs 1 --batch_size 4 --d_model 256 --num_layers 8 --num_heads 8

# A4
%cd /kaggle/working/Stanford_CS336/coursework/assignment4-data
!pip install resiliparse langdetect xopen mmh3 pytest
!python -m pytest -q
```

### 20.3 A5（仅 baseline smoke）

```bash
%cd /kaggle/working/Stanford_CS336/coursework/assignment5-alignment
!pip install -U uv
!uv sync --no-install-package flash-attn
!uv sync
!uv run python cs336_alignment/evaluate_math.py
```

## 21. Kaggle 结果打包

```bash
%cd /kaggle/working/Stanford_CS336/coursework
!tar -czf /kaggle/working/cs336_kaggle_results_$(date +%Y%m%d_%H%M).tar.gz \
  assignment6-evaluation/lab6.md \
  assignment6-evaluation/logs \
  assignment6-evaluation/outputs
!ls -lh /kaggle/working/cs336_kaggle_results_*.tar.gz
```

在 Kaggle 右侧 `Output` 面板下载该压缩包。
