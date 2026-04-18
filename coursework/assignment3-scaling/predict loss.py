import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import argparse
import numpy as np
from scaling import *
from model import *


data = np.load("ckpt/scaling_records_70M.npy", allow_pickle=True)

# 记录中没有 params 字段，使用 FLOPs = 6 * N * D 反推出 N
flops_data = np.array([d["flops"] for d in data])
D_data = np.array([d["tokens"] for d in data])  # 需要你有tokens记录
losses = np.array([d["loss"] for d in data])
N_data = flops_data / (6.0 * D_data)

popt, pcov = fit_chinchilla_scaling(N_data, D_data, losses)
E_fit, A_fit, B_fit, alpha_fit, beta_fit = popt

# 模型配置
config = {
    "vocab_size": 50720,
    "context_length": 128,
    "d_model": 512,
    "num_layers": 36,
    "num_heads": 8,
    "d_ff": 512 * 4,
    "attn_pdrop": 0.1,
    "residual_pdrop": 0.1,
}

# 可以选择读取数据或则是自己固定数据总量
def count_total_tokens(
    path,
    dtype=np.int32,
    pad_id=0,
    special_ids=None,
    chunk_size=10_000_000,  # 每次读10M tokens
):
    if special_ids is None:
        special_ids = []

    token_bytes = np.dtype(dtype).itemsize
    file_size = os.path.getsize(path)
    assert file_size % token_bytes == 0, "文件大小与dtype不匹配"

    total_tokens = 0

    mm = np.memmap(path, dtype=dtype, mode="r")
    num_tokens = mm.shape[0]

    for i in range(0, num_tokens, chunk_size):
        chunk = mm[i : i + chunk_size]

        mask = chunk != pad_id
        for sid in special_ids:
            mask &= (chunk != sid)

        total_tokens += np.sum(mask)

    return int(total_tokens)

def get_params(config: dict):
    model = BasicsTransformerLM(**config)
    no_embeddings = model.get_num_params(non_embedding=True)
    return no_embeddings

non_embed = get_params(config)

parser = argparse.ArgumentParser()
parser.add_argument("--tokens", type=float, default=None, help="训练总 token 数，若不传则尝试从 data.bin 统计")
parser.add_argument("--data_path", type=str, default="data.bin")
args = parser.parse_args()

if args.tokens is not None:
    tokens = float(args.tokens)
elif os.path.exists(args.data_path):
    # C=FLOPs=6*N_{non_embed}*D_{token}
    tokens = float(
        count_total_tokens(
            args.data_path,
            dtype=np.int32,
            pad_id=0,
            special_ids=[0, 1, 2, 3, 4],
        )
    )
else:
    # 在缺少 data.bin 时，回退到手动指定的估计值
    tokens = 2e11

# FLOPs = 6 * non_embed * tokens
# 方法A: 使用自己训练出来的参数拟合关系
pred_loss = chinchilla_scaling_law(
    (non_embed, tokens),
    *popt
)

# 方式 B: 直接使用Chinchilla论文中的参数 (如果你数据不够，想看理论值)
# 注意：论文参数是基于MassiveWeb数据集的，可能与你的数据集分布不同，仅供参考，参数: E=1.69, A=406.4, B=410.7, alpha=0.34, beta=0.28
"""pred_loss = chinchilla_scaling_law(
    (non_embed, tokens),
    E=1.69, A=406.4, B=410.7, alpha=0.34, beta=0.28
)"""

print(f"非嵌入参数: {non_embed}")
print(f"训练 tokens: {tokens:.0f}")
print(f"pred_loss: {pred_loss: .6f}")