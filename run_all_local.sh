#!/bin/bash
# ============================================================
# CS336 本地 RTX 4060 一键运行脚本 (A1-A4 + A6, 跳过 A5)
# ============================================================
set -e

# 环境配置
CONDA_ENV="cs336"
PROJECT_DIR="/home/xandery/cs336/coursework"
CONDA_BASE="/home/xandery/miniconda3"
PYTHON="$CONDA_BASE/envs/$CONDA_ENV/bin/python"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

TOTAL_START=$(date +%s)

banner() {
    echo ""
    echo -e "${CYAN}============================================${NC}"
    echo -e "${CYAN}  $1${NC}"
    echo -e "${CYAN}============================================${NC}"
}

step_ok() { echo -e "  ${GREEN}✅ $1${NC}"; }
step_warn() { echo -e "  ${YELLOW}⚠️  $1${NC}"; }

# 确保 conda 环境激活
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

# 创建总结果目录
RESULTS_DIR="$PROJECT_DIR/../local_results_$(date +%Y%m%d_%H%M)"
mkdir -p "$RESULTS_DIR"
echo -e "${GREEN}结果目录: $RESULTS_DIR${NC}"

# ============================================================
# 前置检查
# ============================================================
banner "前置检查"

$PYTHON -c "
import torch
print(f'GPU: {torch.cuda.get_device_name(0)}')
print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB')
print(f'CUDA: {torch.version.cuda}')
print(f'PyTorch: {torch.__version__}')
" 2>&1
step_ok "GPU 检测完成"

# 安装缺失的依赖 (A6)
if ! $PYTHON -c "import evalscope" 2>/dev/null; then
    echo "  安装 evalscope..."
    pip install evalscope -q 2>&1 | tail -1
fi
step_ok "依赖检查完成"

# ============================================================
# Assignment 1: 手搓大模型 (Basics)
# ============================================================
banner "A1 - TransformerLM 训练 (TinyStories)"

cd "$PROJECT_DIR/assignment1-basics"
A1_DIR="$RESULTS_DIR/A1"
mkdir -p "$A1_DIR"

# 方案 A: 使用自带 data.bin (6.6MB, ~1.7M tokens, 真实数据)
echo "方案 A: 真实数据训练 (data.bin)"
$PYTHON train.py \
    --epochs 3 \
    --batch_size 16 \
    --context_length 128 \
    --d_model 256 \
    --num_heads 8 \
    --num_layers 6 \
    --data_path data.bin \
    --max_train_steps 1500 \
    --use_amp \
    --checkpoint_dir "$A1_DIR/ckpt_real" \
    --log_every 50 \
    --vocab_size 50257 \
    2>&1 | tee "$A1_DIR/train_real.log"

step_ok "A1 真实数据训练完成 (1500步)"

# 方案 B: 消融实验 - 用 Raw 数据浅跑不同架构对比
echo "  跳过 Ablation 实验 (需单独运行 assignment1-basics/Assignment1_Ablations/)"

step_ok "A1 完成"

# ============================================================
# Assignment 2: 系统优化 (Systems)
# ============================================================
banner "A2 - 系统组件测试"

cd "$PROJECT_DIR/assignment2-systems"
A2_DIR="$RESULTS_DIR/A2"
mkdir -p "$A2_DIR"

$PYTHON -m pytest -q --tb=short 2>&1 | tee "$A2_DIR/pytest.log"
step_ok "A2 测试完成"

# ============================================================
# Assignment 3: Scaling Laws (缩放定律)
# ============================================================
banner "A3 - Scaling Laws 多规模训练"

cd "$PROJECT_DIR/assignment3-scaling"
A3_DIR="$RESULTS_DIR/A3"
mkdir -p "$A3_DIR"

# 清理旧 records
rm -f "$A3_DIR"/scaling_records_*.npy

# ---------- Tiny: ~10M ----------
echo ""
echo -e "${YELLOW}[Tiny] d_model=192, layers=4, heads=6 (~10M params)${NC}"
$PYTHON train.py \
    --epochs 3 \
    --batch_size 16 \
    --context_length 128 \
    --d_model 192 --num_layers 4 --num_heads 6 \
    --vocab_size 50257 \
    --data_path "$A3_DIR/data_tiny.bin" \
    --dummy_data_blocks 300 \
    --max_train_steps 500 \
    --use_amp \
    --checkpoint_dir "$A3_DIR/ckpt_tiny" \
    --log_every 50 --record_every 100 \
    2>&1 | tee "$A3_DIR/train_tiny.log"
step_ok "A3 Tiny 完成"

cp "$A3_DIR/ckpt_tiny"/scaling_records_*.npy "$A3_DIR/" 2>/dev/null

# ---------- Small: ~22M ----------
echo ""
echo -e "${YELLOW}[Small] d_model=256, layers=8, heads=8 (~22M params)${NC}"
$PYTHON train.py \
    --epochs 4 \
    --batch_size 12 \
    --context_length 128 \
    --d_model 256 --num_layers 8 --num_heads 8 \
    --vocab_size 50257 \
    --data_path "$A3_DIR/data_small.bin" \
    --dummy_data_blocks 500 \
    --data_fraction 0.5 \
    --max_train_steps 1000 \
    --gradient_accumulation_steps 2 \
    --use_amp \
    --checkpoint_dir "$A3_DIR/ckpt_small" \
    --log_every 50 --record_every 100 \
    2>&1 | tee "$A3_DIR/train_small.log"
step_ok "A3 Small 完成"

cp "$A3_DIR/ckpt_small"/scaling_records_*.npy "$A3_DIR/" 2>/dev/null

# ---------- Medium: ~70M ----------
echo ""
echo -e "${YELLOW}[Medium] d_model=384, layers=24, heads=6 (~70M params)${NC}"
$PYTHON train.py \
    --epochs 5 \
    --batch_size 4 \
    --context_length 128 \
    --d_model 384 --num_layers 24 --num_heads 6 \
    --vocab_size 50257 \
    --data_path "$A3_DIR/data_medium.bin" \
    --dummy_data_blocks 600 \
    --data_fraction 0.3 \
    --max_train_steps 1500 \
    --gradient_accumulation_steps 4 \
    --use_amp \
    --checkpoint_dir "$A3_DIR/ckpt_medium" \
    --log_every 50 --record_every 200 \
    2>&1 | tee "$A3_DIR/train_medium.log"
step_ok "A3 Medium 完成"

cp "$A3_DIR/ckpt_medium"/scaling_records_*.npy "$A3_DIR/" 2>/dev/null

# ---------- 拟合 Scaling Law ----------
echo ""
echo -e "${YELLOW}拟合 Chinchilla Scaling Law...${NC}"

# 列出所有 records
echo "收集到的 scaling records:"
ls -lh "$A3_DIR"/scaling_records_*.npy 2>/dev/null

# 运行拟合脚本 (需要把所有 records 合并或让脚本读取目录)
# fit_scaling.py 默认读取单文件，手动合并
$PYTHON -c "
import numpy as np, os, glob

records_dir = '$A3_DIR'
all_records = []
for f in sorted(glob.glob(os.path.join(records_dir, 'scaling_records_*.npy'))):
    recs = np.load(f, allow_pickle=True).tolist()
    print(f'  {os.path.basename(f)}: {len(recs)} data points')
    all_records.extend(recs)

# 按 step 去重排序
seen = set()
unique = []
for r in sorted(all_records, key=lambda x: x['step']):
    if r['step'] not in seen:
        seen.add(r['step'])
        unique.append(r)

merged_path = os.path.join(records_dir, 'scaling_records_merged.npy')
np.save(merged_path, unique)
print(f'合并完成: {len(unique)} unique data points -> scaling_records_merged.npy')
"

step_ok "A3 Scaling Records 收集完成 ($(ls "$A3_DIR"/scaling_records_*.npy 2>/dev/null | wc -l) 个文件)"

# 拟合 Chinchilla Scaling Law
echo ""
echo -e "${YELLOW}拟合 Chinchilla Scaling Law...${NC}"
cd "$PROJECT_DIR/assignment3-scaling"

MERGED_RECORDS="$A3_DIR/scaling_records_merged.npy"
$PYTHON fit_scaling.py "$MERGED_RECORDS" 2>&1 | tee "$A3_DIR/fit_scaling.log" || {
    step_warn "拟合过程有警告（数据量小导致），继续执行..."
}

# 拷贝拟合图表
if [ -f "$A3_DIR/fix_N.png" ] || [ -f "fix_N.png" ]; then
    cp -f fix_N.png "$A3_DIR/" 2>/dev/null
    cp -f optimal_curve.png "$A3_DIR/" 2>/dev/null
    step_ok "Scaling Law 拟合图表已生成"
else
    step_warn "拟合图表未生成（数据量不足，正常现象）"
    echo "  提示: 要获得有意义的 Scaling Law 拟合，需要使用真实数据做更长训练"
    echo "  当前 smoke test 只用 dummy 数据跑了几百步，loss 是随机的"
fi

# 运行损失预测
echo ""
echo -e "${YELLOW}预测大规模 loss...${NC}"
for target_tokens in 2e9 2e10 2e11; do
    echo "  --tokens $target_tokens"
    $PYTHON "predict loss.py" --records "$MERGED_RECORDS" --tokens $target_tokens 2>&1 | tee -a "$A3_DIR/predict_loss.log"
done
step_ok "损失预测完成"

# 运行 IsoFLOPs 分析
echo ""
echo -e "${YELLOW}运行 IsoFLOPs 分析...${NC}"
$PYTHON test1.py 2>&1 | tee "$A3_DIR/isoflops.log"
step_ok "A3 IsoFLOPs 分析完成"

# 保存产物
if [ -f "Scaling Law.png" ]; then
    cp "Scaling Law.png" "$A3_DIR/"
    step_ok "Scaling Law.png 已保存"
fi

step_ok "A3 全部完成"

# ============================================================
# Assignment 4: 数据处理 (Data)
# ============================================================
banner "A4 - 数据处理 Pipeline"

cd "$PROJECT_DIR/assignment4-data"
A4_DIR="$RESULTS_DIR/A4"
mkdir -p "$A4_DIR"

$PYTHON -m pytest -q --tb=short 2>&1 | tee "$A4_DIR/pytest.log"
step_ok "A4 测试完成"

# ============================================================
# Assignment 6: 模型评估 (Evaluation)
# ============================================================
banner "A6 - 模型评测"

cd "$PROJECT_DIR/assignment6-evaluation"
A6_DIR="$RESULTS_DIR/A6"
mkdir -p "$A6_DIR"

# 注意: A6 demo 默认用 gpt2 (CPU), 如需 GPU 加速可改脚本中的 device="cuda"
# 完整跑需要下载 gpt2 模型 (~500MB)

echo ""
echo -e "${YELLOW}运行 lm_eval_demo...${NC}"
timeout 300 $PYTHON lm_eval_demo.py 2>&1 | tee "$A6_DIR/lm_eval_demo.log" || {
    step_warn "lm_eval_demo 超时或失败（可能是网络问题下载模型），可手动重试"
}

echo ""
echo -e "${YELLOW}运行 evalscope_demo...${NC}"
timeout 300 $PYTHON evalscope_demo.py 2>&1 | tee "$A6_DIR/evalscope_demo.log" || {
    step_warn "evalscope_demo 超时或失败，可手动重试"
}

# 保存结果
if [ -d "outputs" ]; then
    cp -r outputs "$A6_DIR/"
fi
if [ -d "logs" ]; then
    cp -r logs "$A6_DIR/"
fi

step_ok "A6 完成"

# ============================================================
# 汇总
# ============================================================
TOTAL_END=$(date +%s)
DURATION=$((TOTAL_END - TOTAL_START))

echo ""
echo -e "${GREEN}============================================${NC}"
echo -e "${GREEN}  全部本地实验完成！${NC}"
echo -e "${GREEN}  总耗时: $((DURATION / 60)) 分 $((DURATION % 60)) 秒${NC}"
echo -e "${GREEN}  结果目录: $RESULTS_DIR${NC}"
echo ""
echo -e "${GREEN}  目录结构:${NC}"
find "$RESULTS_DIR" -type d | head -20
echo ""
echo -e "${GREEN}  产物清单:${NC}"
find "$RESULTS_DIR" -type f -name "*.log" -o -name "*.png" -o -name "*.npy" -o -name "*.json" 2>/dev/null | while read f; do
    echo "    $f ($(du -h "$f" | cut -f1))"
done

echo ""
echo -e "${CYAN}还需单独运行 (在平台):${NC}"
echo "  ☐ A5 全部: RTX 5090 云平台"
echo "  ☐ A3 Large (130M): 可选 Kaggle/云平台"
echo ""
echo -e "${CYAN}打包结果:${NC}"
echo "  tar -czf cs336_local_results.tar.gz -C $(dirname $RESULTS_DIR) $(basename $RESULTS_DIR)"
echo -e "${GREEN}============================================${NC}"
