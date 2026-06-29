import argparse
import math
import numpy as np
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import time
import psutil  # 需要pip install psutil
import torch
from model import *
# 训练前环境初始化（防止OMP冲突）
import os
from transformers import PreTrainedTokenizerFast
from scaling import estimate_flops

# 允许重复的OpenMP runtime（防止libiomp5md.dll冲突）
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# 限制OpenMP线程数，防止多线程冲突
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

# 可选：显示当前线程设置，便于调试
#print(f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}")
#print(f"MKL_NUM_THREADS={os.environ.get('MKL_NUM_THREADS')}")

class CustomAdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0):
        if lr <= 0.0: raise ValueError(f"Invalid learning rate: {lr}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad(): loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            for param in group["params"]:
                if param.grad is None: continue
                grad = param.grad
                state = self.state[param]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(param)
                    state["exp_avg_sq"] = torch.zeros_like(param)
                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                state["step"] += 1
                t = state["step"]
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # Correct bias correction logic
                bias_correction1 = 1 - beta1 ** t
                bias_correction2 = 1 - beta2 ** t

                step_size = lr * (math.sqrt(bias_correction2) / bias_correction1)
                denom = exp_avg_sq.sqrt().add_(eps)

                param.addcdiv_(exp_avg, denom, value=-step_size)
                if weight_decay != 0:
                    param.add_(param, alpha=-lr * weight_decay)
        return loss


def get_lr_cosine_schedule(t, alpha_max, alpha_min, T_w, T_c):
    if t < T_w:
        return (t / T_w) * alpha_max
    elif T_w <= t <= T_c:
        progress = (t - T_w) / (T_c - T_w)
        cosine_out = 0.5 * (1 + math.cos(math.pi * progress))
        return alpha_min + cosine_out * (alpha_max - alpha_min)
    else:
        return alpha_min


def run_gradient_clipping(params, max_norm, eps=1e-6):
    params_with_grad = [p for p in params if p.grad is not None]
    if len(params_with_grad) == 0: return
    total_norm = torch.norm(torch.stack([torch.norm(p.grad.detach(), 2) for p in params_with_grad]), 2)
    clip_coeff = max_norm / (total_norm + eps)
    if clip_coeff < 1.0:
        for p in params_with_grad:
            p.grad.detach().mul_(clip_coeff)


# Part 4: 数据加载
class CausalMemmapDataset(Dataset):
    def __init__(self, data_path, context_length, start_block=0, end_block=None):

        # 确保dtype一致，通常语料索引使用int32足够
        self.data = np.memmap(data_path, mode='r', dtype=np.int32)
        self.context_length = context_length

        total_blocks = (len(self.data) - context_length - 1) // context_length

        if end_block is None:
            end_block = total_blocks

        self.start_block = start_block
        self.end_block = end_block
        self.num_blocks = end_block - start_block

        # 简单的边界检查
        if self.num_blocks <= 0:
            print(f"Warning: Dataset has 0 blocks. (Start: {start_block}, End: {end_block})")

    def __len__(self):
        return max(0, self.num_blocks)

    def __getitem__(self, idx):
        block_idx = self.start_block + idx
        start_idx = block_idx * self.context_length

        # 转换为int64给torch使用
        x = torch.from_numpy(
            self.data[start_idx: start_idx + self.context_length].astype(np.int64)
        )

        y = torch.from_numpy(
            self.data[start_idx + 1: start_idx + self.context_length + 1].astype(np.int64)
        )

        return x, y


def save_ppl_curve(train_ppls, val_ppls, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    # Step-level PPL
    plt.figure()
    plt.plot(train_ppls)
    plt.yscale("log")
    plt.xlabel("Training Step")
    plt.ylabel("Perplexity")
    plt.title("Training Perplexity (per step)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "train_ppl.png"))
    plt.close()

    # Validation PPL
    plt.figure()
    plt.plot(val_ppls)
    plt.yscale("log")
    plt.xlabel("Val Step")
    plt.ylabel("Perplexity")
    plt.title("Val Perplexity (per step)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "val_ppl.png"))
    plt.close()


# Part 5: 训练循环
def save_checkpoint(
    path,
    model,
    optimizer,
    iteration,
    epoch,
    config: dict
):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    ckpt = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iteration": iteration,
        "epoch": epoch,
        "config": config,
    }

    torch.save(ckpt, path)

def get_memory_usage(device):
    """获取当前内存/显存占用情况"""
    if device == "cuda":
        # 获取当前设备已分配的显存(MB)
        mem = torch.cuda.memory_allocated() / 1024 ** 2
        return f"{mem:.2f} MB (GPU)"
    else:
        # 获取当前进程占用的系统内存 (MB)
        process = psutil.Process(os.getpid())
        mem = process.memory_info().rss / 1024 ** 2
        return f"{mem:.2f} MB (CPU)"

def compute_params_from_config(config: dict, non_embedding: bool = True):
    model = BasicsTransformerLM(**config)
    n_params = model.get_num_params(non_embedding=non_embedding)
    total = sum(p.numel() for p in model.parameters())
    embd = total - n_params
    return n_params, embd

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--context_length", type=int, default=128)
    parser.add_argument("--vocab_size", type=int, default=50257)
    parser.add_argument("--d_model", type=int, default=384)
    parser.add_argument("--num_heads", type=int, default=6)
    parser.add_argument("--num_layers", type=int, default=24)
    parser.add_argument("--attn_pdrop", type=float, default=0.1)
    parser.add_argument("--residual_pdrop", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min_lr", type=float, default=3e-5)
    parser.add_argument("--checkpoint_dir", type=str, default="./ckpt")
    parser.add_argument("--data_path", type=str, default="data.bin")

    # === Kaggle/Cloud 增强参数 ===
    parser.add_argument("--data_fraction", type=float, default=1.0,
                        help="使用训练数据的比例 (0.0-1.0)")
    parser.add_argument("--max_train_steps", type=int, default=None,
                        help="最大训练步数，达到后提前停止")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1,
                        help="梯度累积步数，增大有效 batch size 而不增加显存")
    parser.add_argument("--use_amp", action="store_true",
                        help="使用 Automatic Mixed Precision (fp16) 节省显存并加速")
    parser.add_argument("--multi_gpu", action="store_true",
                        help="使用 DataParallel 利用多张 GPU")
    parser.add_argument("--use_compile", action="store_true",
                        help="使用 torch.compile 加速 (需要 PyTorch >= 2.0)")
    parser.add_argument("--val_every", type=int, default=1,
                        help="每隔多少 epoch 做一次验证")
    parser.add_argument("--log_every", type=int, default=50,
                        help="每隔多少 step 打印日志")
    parser.add_argument("--record_every", type=int, default=200,
                        help="每隔多少 step 记录 scaling 数据点")
    parser.add_argument("--dummy_data_blocks", type=int, default=500,
                        help="生成模拟数据时的 block 数量")
    args = parser.parse_args()

    # === GPU 检测 ===
    if torch.cuda.is_available():
        device = "cuda"
        n_gpus = torch.cuda.device_count()
        print(f"检测到 {n_gpus} 张 GPU: {[torch.cuda.get_device_name(i) for i in range(n_gpus)]}")
        for i in range(n_gpus):
            free, total = torch.cuda.mem_get_info(i)
            print(f"  GPU {i}: {free/1024**3:.1f}GB free / {total/1024**3:.1f}GB total")
    else:
        device = "cpu"
        n_gpus = 0
    print(f"Using Device: {device}")
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # 生成模拟数据 (dtype必须为int32以匹配Dataset读取)
    if not os.path.exists(args.data_path):
        print(f"创建模拟数据 {args.data_path}...")
        min_tokens = args.context_length * (args.batch_size + 1) * args.dummy_data_blocks + args.context_length + 2
        dummy_data = np.random.randint(0, args.vocab_size, (min_tokens,), dtype=np.int32)
        dummy_data.tofile(args.data_path)
        print(f"  -> {min_tokens:,} tokens ({os.path.getsize(args.data_path)/1024/1024:.2f} MB)")

    total_ds = CausalMemmapDataset(args.data_path, args.context_length)
    total_blocks = len(total_ds)
    print(f"数据总 blocks: {total_blocks:,} (每 block = {args.context_length} tokens, "
          f"共 ~{total_blocks * args.context_length:,} tokens)")
    split = 0.8
    split_block = int(total_blocks * split)

    # === data_fraction: 只使用部分训练数据 ===
    train_end = split_block
    if args.data_fraction < 1.0:
        train_end = max(1, int(split_block * args.data_fraction))
        print(f"data_fraction={args.data_fraction}: 训练 blocks 从 {split_block:,} 缩减到 {train_end:,}")

    train_ds = CausalMemmapDataset(
        args.data_path,
        args.context_length,
        start_block=0,
        end_block=train_end
    )

    val_ds = CausalMemmapDataset(
        args.data_path,
        args.context_length,
        start_block=split_block,
        end_block=total_blocks
    )

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file="./tokenizer.json"
    )

    vocab_size = tokenizer.vocab_size

    # 确保dataset不为空
    if len(train_ds) == 0:
        raise ValueError("训练数据集为空，增加数据量或减小 context_length。")

    print(f"Train blocks: {len(train_ds):,} | Val blocks: {len(val_ds):,}")
    print(f"Train tokens: ~{len(train_ds) * args.context_length:,}")

    if args.max_train_steps:
        print(f"max_train_steps={args.max_train_steps}: 训练将在达到该步数时提前停止")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False
    )

    # 统计容器
    train_ppls = []
    val_ppls = []

    # Epoch级别的统计
    epoch_avg_tlosses = []
    epoch_avg_tppls = []
    epoch_avg_vlosses = []
    epoch_avg_vppls = []

    # 用于拟合缩放定律
    scaling_records = []

    config = {
        "vocab_size": vocab_size,
        "context_length": args.context_length,
        "d_model": args.d_model,
        "num_layers": args.num_layers,
        "num_heads": args.num_heads,
        "d_ff": args.d_model*4,
        "attn_pdrop": args.attn_pdrop,
        "residual_pdrop": args.residual_pdrop,
    }

    # 初始化模型
    model = BasicsTransformerLM(
        vocab_size=vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_model*4,
        attn_pdrop=args.attn_pdrop,
        residual_pdrop=args.residual_pdrop,
    )

    no_embd, embd = compute_params_from_config(config)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    print(f"非嵌入参数: {no_embd / 1e6:.2f}M | 嵌入参数: {embd / 1e6:.2f}M")

    # === 多 GPU (DataParallel) ===
    if args.multi_gpu and n_gpus >= 2:
        model = nn.DataParallel(model)
        print(f"已启用 DataParallel，使用 {n_gpus} 张 GPU")

    model = model.to(device)

    # === torch.compile (PyTorch >= 2.0) ===
    if args.use_compile and hasattr(torch, 'compile'):
        print("已启用 torch.compile")
        model = torch.compile(model)

    # === AMP 混合精度 ===
    scaler = torch.amp.GradScaler('cuda', enabled=args.use_amp)
    if args.use_amp:
        print("已启用 AMP (fp16) 混合精度训练")

    optimizer = CustomAdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    criterion = nn.CrossEntropyLoss()

    total_steps = len(train_loader) * args.epochs
    if args.max_train_steps and args.max_train_steps < total_steps:
        total_steps = args.max_train_steps
    warmup_steps = int(0.1 * total_steps)
    print(f"预计总步数: {total_steps} (warmup: {warmup_steps} 步)")
    step_t = 0
    step_v = 0

    for epoch in range(1, args.epochs + 1):
        epoch_start_time = time.time()
        model.train()

        current_epoch_losses = []
        print(f"\n--- Epoch {epoch}/{args.epochs} ---")
        print(f"初始内存占用: {get_memory_usage(device)}")
        optimizer.zero_grad()

        for batch_idx, (x, y) in enumerate(train_loader):
            # 检查最大步数限制
            if args.max_train_steps and step_t >= args.max_train_steps:
                print(f"已达到 max_train_steps={args.max_train_steps}，停止训练。")
                break

            x, y = x.to(device), y.to(device)

            # 学习率调度
            lr = get_lr_cosine_schedule(step_t, args.lr, args.min_lr, warmup_steps, total_steps)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr

            # AMP 前向传播
            with torch.amp.autocast('cuda', enabled=args.use_amp):
                logits = model(x)
                loss = criterion(logits.view(-1, vocab_size), y.view(-1))
                loss = loss / args.gradient_accumulation_steps

            scaler.scale(loss).backward()

            # 梯度累积
            if (batch_idx + 1) % args.gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                run_gradient_clipping(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            loss_val = loss.item() * args.gradient_accumulation_steps
            ppl_val = math.exp(loss_val)

            current_epoch_losses.append(loss_val)
            train_ppls.append(ppl_val)
            step_t += 1

            if batch_idx % args.log_every == 0:
                mem_status = get_memory_usage(device)
                print(f"Step {step_t}/{total_steps} | LR: {lr:.6f} | "
                      f"Loss: {loss_val:.4f} | PPL: {ppl_val:.4f} | Mem: {mem_status}")

            # 记录 scaling 数据点
            if step_t % args.record_every == 0:
                tokens_seen = step_t * args.batch_size * args.context_length
                flops = estimate_flops(no_embd, tokens_seen)

                scaling_records.append({
                    "step": step_t,
                    "tokens": tokens_seen,
                    "flops": flops,
                    "loss": loss_val
                })

        # 如果达到最大步数，跳出 epoch 循环
        if args.max_train_steps and step_t >= args.max_train_steps:
            break

        # Epoch结束统计
        epoch_tloss = sum(current_epoch_losses) / len(current_epoch_losses) if current_epoch_losses else 0.0
        epoch_tppl = math.exp(epoch_tloss) if epoch_tloss > 0 else 0.0
        train_duration = time.time() - epoch_start_time

        np.save(
            os.path.join(args.checkpoint_dir, f"scaling_records_{no_embd//1e6:.0f}M.npy"),
            scaling_records
        )

        print(f"[Epoch {epoch} 训练完成] 耗时: {train_duration:.2f}s | "
              f"平均Loss: {epoch_tloss:.4f} | PPL: {epoch_tppl:.2f} | 内存: {get_memory_usage(device)}")

        # 验证
        if epoch % args.val_every == 0:
            val_start_time = time.time()
            model.eval()
            val_losses = []

            with torch.no_grad():
                for batch_idx, (x, y) in enumerate(val_loader):
                    x, y = x.to(device), y.to(device)
                    with torch.amp.autocast('cuda', enabled=args.use_amp):
                        logits = model(x)
                        loss = criterion(logits.view(-1, vocab_size), y.view(-1))
                    val_losses.append(loss.item())
                    step_v += 1
                    val_ppls.append(math.exp(loss.item()))

            epoch_vloss = sum(val_losses) / len(val_losses) if val_losses else 0.0
            epoch_vppl = math.exp(epoch_vloss) if epoch_vloss > 0 else 0.0

            val_duration = time.time() - val_start_time
            print(f"[Epoch {epoch} 验证完成] 耗时: {val_duration:.2f}s | "
                  f"Val Loss: {epoch_vloss:.4f} | Val PPL: {epoch_vppl:.2f}")

        save_ppl_curve(train_ppls, val_ppls, args.checkpoint_dir)

        if epoch % 1 == 0:
            save_checkpoint(
                path=os.path.join(args.checkpoint_dir, f"epoch_{epoch}.pt"),
                model=model.module if args.multi_gpu else model,
                optimizer=optimizer,
                iteration=step_t,
                epoch=epoch,
                config={
                    "vocab_size": vocab_size,
                    "context_length": args.context_length,
                    "num_layers": args.num_layers,
                    "num_heads": args.num_heads,
                    "d_model": args.d_model,
                }
            )

if __name__ == "__main__":
    main()