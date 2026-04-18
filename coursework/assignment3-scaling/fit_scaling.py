import numpy as np
from scaling import *


data = np.load("ckpt/scaling_records_70M.npy", allow_pickle=True)

flops = np.array([d["flops"] for d in data])
losses = np.array([d["loss"] for d in data])
D_data = np.array([d["tokens"] for d in data])  # 需要你有tokens记录
N_data = flops / (6.0 * D_data)

popt, pcov = fit_chinchilla_scaling(N_data, D_data, losses)

# 使用记录中推导出的非嵌入参数均值作为固定 N
N_fixed = float(np.mean(N_data))

plot_fixed_N(
    flops,
    losses,
    popt,
    N_fixed,
    save_path="ckpt/fix_N_70M.png"
)


plot_optimal_curve(
    popt,
    N_min=1e6,
    N_max=1e10,
    num_points=200,
    save_path="ckpt/optimal_curve_70M.png"
)