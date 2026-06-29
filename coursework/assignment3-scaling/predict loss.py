import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import argparse
import numpy as np
from scaling import *
from model import *

parser = argparse.ArgumentParser()
parser.add_argument("--tokens", type=float, default=None, help="训练总 token 数")
parser.add_argument("--data_path", type=str, default="data.bin")
parser.add_argument("--records", type=str, default=None, help="scaling records .npy 文件路径")
args = parser.parse_args()

# 加载 records
if args.records and os.path.exists(args.records):
    records_path = args.records
else:
    # 尝试默认路径
    records_path = "ckpt/scaling_records_70M.npy"

if not os.path.exists(records_path):
    print(f"Records 文件不存在: {records_path}")
    print("用法: python predict_loss.py --records <path> --tokens <N>")
    exit(1)

print(f"加载 records: {records_path}")
data = np.load(records_path, allow_pickle=True)

# 记录中没有 params 字段，使用 FLOPs = 6 * N * D 反推出 N
flops_data = np.array([d["flops"] for d in data])
D_data = np.array([d["tokens"] for d in data])
losses = np.array([d["loss"] for d in data])
N_data = flops_data / (6.0 * D_data)

popt, pcov = fit_chinchilla_scaling(N_data, D_data, losses)
E_fit, A_fit, B_fit, alpha_fit, beta_fit = popt

# 模型配置 (根据最大训练模型)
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

def count_total_tokens(path, dtype=np.int32, pad_id=0, special_ids=None, chunk_size=10_000_000):
    if special_ids is None:
        special_ids = []
    token_bytes = np.dtype(dtype).itemsize
    file_size = os.path.getsize(path)
    assert file_size % token_bytes == 0, "文件大小与dtype不匹配"
    mm = np.memmap(path, dtype=dtype, mode="r")
    num_tokens = mm.shape[0]
    total_tokens = 0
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

if args.tokens is not None:
    tokens = float(args.tokens)
elif os.path.exists(args.data_path):
    tokens = float(count_total_tokens(args.data_path, dtype=np.int32, pad_id=0, special_ids=[0, 1, 2, 3, 4]))
else:
    tokens = 2e11

# FLOPs = 6 * non_embed * tokens
pred_loss = chinchilla_scaling_law(
    (non_embed, tokens),
    *popt
)

print(f"非嵌入参数: {non_embed}")
print(f"训练 tokens: {tokens:.0f}")
print(f"pred_loss: {pred_loss:.6f}")