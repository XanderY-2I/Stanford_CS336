import numpy as np
import sys
import os
from scaling import *

# 支持命令行传入 records 文件路径
if len(sys.argv) > 1:
    records_path = sys.argv[1]
else:
    # 默认读取合并文件，fallback 到旧路径
    records_path = "ckpt/scaling_records_70M.npy"

if not os.path.exists(records_path):
    print(f"Records 文件不存在: {records_path}")
    print("用法: python fit_scaling.py <records.npy>")
    sys.exit(1)

print(f"加载 records: {records_path}")
data = np.load(records_path, allow_pickle=True)

flops = np.array([d["flops"] for d in data])
losses = np.array([d["loss"] for d in data])
D_data = np.array([d["tokens"] for d in data])
N_data = flops / (6.0 * D_data)

print(f"数据点: {len(data)} | N range: {N_data.min():.2e} - {N_data.max():.2e}")
print(f"Token range: {D_data.min():.2e} - {D_data.max():.2e}")

popt, pcov = fit_chinchilla_scaling(N_data, D_data, losses)

# 使用记录中推导出的非嵌入参数均值作为固定 N
N_fixed = float(np.mean(N_data))

out_dir = os.path.dirname(records_path) or "."

plot_fixed_N(
    flops,
    losses,
    popt,
    N_fixed,
    save_path=os.path.join(out_dir, "fix_N.png")
)

# 使用实际数据范围来外推 (避免极端值导致 overflow)
N_actual_min = max(N_data.min() / 10, 1e5)
N_actual_max = N_data.max() * 100

try:
    plot_optimal_curve(
        popt,
        N_min=N_actual_min,
        N_max=N_actual_max,
        num_points=200,
        save_path=os.path.join(out_dir, "optimal_curve.png")
    )
    print(f"最优曲线已保存: {out_dir}/optimal_curve.png")
except Exception as e:
    print(f"最优曲线绘制失败 (可能是数据量太小): {e}")

print(f"拟合完成! 图表保存到: {out_dir}/fix_N.png")
print(f"拟合参数: {popt}")