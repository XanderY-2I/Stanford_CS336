"""
A5 数据准备脚本 - 下载 GSM8K 验证数据和 SFT 训练数据
用法:
  # 只下载 GSM8K (轻量，用于 baseline 评估)
  python prepare_data.py --gsm8k_only

  # 完整下载 (GSM8K + SFT 训练数据)
  python prepare_data.py --all
"""
import os
import sys
import json
import argparse
import random

SEED = 2026
DATA_DIR = "data"
GSM8K_DIR = os.path.join(DATA_DIR, "gsm8k")
SFT_DIR = os.path.join(DATA_DIR, "sft")


def ensure_dirs():
    os.makedirs(GSM8K_DIR, exist_ok=True)
    os.makedirs(SFT_DIR, exist_ok=True)


def download_gsm8k():
    """从 HuggingFace datasets 下载 GSM8K 测试集"""
    output_path = os.path.join(GSM8K_DIR, "test.jsonl")
    if os.path.exists(output_path):
        print(f"GSM8K test.jsonl 已存在: {output_path}")
        return

    print("下载 GSM8K 测试集...")
    try:
        from datasets import load_dataset
        ds = load_dataset("gsm8k", "main", split="test")
        with open(output_path, "w", encoding="utf-8") as f:
            for item in ds:
                f.write(json.dumps({
                    "question": item["question"],
                    "answer": item["answer"]
                }, ensure_ascii=False) + "\n")
        print(f"  -> 已保存 {len(ds)} 条数据到 {output_path}")
    except Exception as e:
        print(f"  [ERROR] 下载失败: {e}")
        print(f"  手动下载: https://huggingface.co/datasets/openai/gsm8k")
        # 创建一个小的 mock 数据集用于测试
        create_mock_gsm8k(output_path)


def create_mock_gsm8k(output_path):
    """创建 mock GSM8K 数据用于测试"""
    print("  创建 mock GSM8K 数据用于测试...")
    mock_data = [
        {"question": "Janet's ducks lay 16 eggs per day. She eats 3 for breakfast. She bakes muffins with 4 eggs. She sells the rest for $2 each. How much does she make daily?",
         "answer": "Janet's ducks lay 16 eggs per day. She eats 3 for breakfast, so she has 16 - 3 = 13 eggs left. She bakes muffins with 4 eggs, so she has 13 - 4 = 9 eggs left. She sells these 9 eggs for $2 each, so 9 * 2 = 18 dollars. #### 18"},
        {"question": "Carlos is planting a lemon tree. It takes 3 years to bear fruit. He buys a 2 year old tree. It costs $50. Each lemon is worth $1. It produces 100 lemons per year. How many years until he breaks even?",
         "answer": "The tree costs $50. It produces 100 lemons per year at $1 each, so $100 per year. It takes 3 years to bear fruit, but he bought a 2 year old tree, so it will bear fruit in 3 - 2 = 1 year. After 1 year, he gets $100, which is more than $50. So he breaks even in 1 + 1 = 2 years from purchase. #### 2"},
        {"question": "What is 2+2?",
         "answer": "2 + 2 = 4. #### 4"},
        {"question": "A train travels 60 miles in 2 hours. What is its speed in miles per hour?",
         "answer": "Speed = distance / time = 60 miles / 2 hours = 30 miles per hour. #### 30"},
        {"question": "If x + 3 = 10, what is x?",
         "answer": "x + 3 = 10, so x = 10 - 3 = 7. #### 7"},
    ]
    with open(output_path, "w", encoding="utf-8") as f:
        for item in mock_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"  -> 已创建 {len(mock_data)} 条 mock 数据到 {output_path}")


def download_sft_data():
    """下载/创建 SFT 训练数据"""
    # 首先尝试从 HuggingFace 下载
    raw_path = os.path.join(SFT_DIR, "sft_gpt-oss-120b.jsonl")
    filtered_path = os.path.join(SFT_DIR, "sft_gpt-oss-120b_filtered.jsonl")

    if os.path.exists(raw_path) and os.path.exists(filtered_path):
        print(f"SFT 数据已存在: {SFT_DIR}/")
        return

    print("尝试下载 SFT 训练数据...")
    try:
        from datasets import load_dataset
        # 尝试从 HuggingFace 加载 MATH 数据集
        ds = load_dataset("hendrycks/competition_math", split="train")
        create_sft_from_math_dataset(ds, raw_path, filtered_path)
        return
    except Exception as e:
        print(f"  HuggingFace 下载失败: {e}")

    # 创建 mock SFT 数据用于测试流程
    print("  创建 mock SFT 数据用于测试...")
    create_mock_sft_data(raw_path, filtered_path)


def create_sft_from_math_dataset(ds, raw_path, filtered_path):
    """从 MATH 数据集创建 SFT 格式数据"""
    random.seed(SEED)
    data = []
    for item in ds:
        data.append({
            "problem": item["problem"],
            "expected_answer": item["solution"],  # MATH 使用 solution 字段
            "level": item["level"],
            "type": item["type"],
        })

    # 保存 raw 版本
    with open(raw_path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"  -> raw: {len(data)} 条 -> {raw_path}")

    # 保存 filtered 版本 (这里简单复制，实际过滤逻辑在 A4 中)
    with open(filtered_path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"  -> filtered: {len(data)} 条 -> {filtered_path}")


def create_mock_sft_data(raw_path, filtered_path):
    """创建 mock SFT 训练数据用于测试"""
    random.seed(SEED)
    mock_problems = [
        {
            "problem": "Solve for x: 2x + 5 = 15",
            "reasoning_trace": "<think>\n2x + 5 = 15\n2x = 10\nx = 5\n</think>\n<answer>\n5\n</answer>",
            "expected_answer": "5",
            "response": "<think>\n2x + 5 = 15\n2x = 10\nx = 5\n</think>\n<answer>\n5\n</answer>",
        },
        {
            "problem": "What is the area of a circle with radius 3?",
            "reasoning_trace": "<think>\nArea = πr² = π × 3² = 9π ≈ 28.27\n</think>\n<answer>\n9π\n</answer>",
            "expected_answer": "9π",
            "response": "<think>\nArea = πr² = π × 3² = 9π ≈ 28.27\n</think>\n<answer>\n9π\n</answer>",
        },
        {
            "problem": "If f(x) = x² + 3x + 2, find f(4)",
            "reasoning_trace": "<think>\nf(4) = 4² + 3(4) + 2 = 16 + 12 + 2 = 30\n</think>\n<answer>\n30\n</answer>",
            "expected_answer": "30",
            "response": "<think>\nf(4) = 4² + 3(4) + 2 = 16 + 12 + 2 = 30\n</think>\n<answer>\n30\n</answer>",
        },
    ] * 40  # 复制 40 份得到 120 条

    # Raw 版本
    with open(raw_path, "w", encoding="utf-8") as f:
        for item in mock_problems[:40]:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"  -> raw mock: {min(40, len(mock_problems))} 条 -> {raw_path}")

    # Filtered 版本
    with open(filtered_path, "w", encoding="utf-8") as f:
        for item in mock_problems[:40]:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"  -> filtered mock: {min(40, len(mock_problems))} 条 -> {filtered_path}")


def main():
    parser = argparse.ArgumentParser(description="A5 数据准备工具")
    parser.add_argument("--gsm8k_only", action="store_true", help="仅下载 GSM8K 验证数据")
    parser.add_argument("--all", action="store_true", help="下载所有数据 (GSM8K + SFT)")
    parser.add_argument("--mock", action="store_true", help="强制使用 mock 数据")
    args = parser.parse_args()

    if not any([args.gsm8k_only, args.all, args.mock]):
        print("用法: python prepare_data.py --gsm8k_only | --all | --mock")
        print("  --gsm8k_only: 仅下载 GSM8K (用于 baseline)")
        print("  --all: 下载所有数据")
        print("  --mock: 创建 mock 数据用于快速测试")
        sys.exit(1)

    ensure_dirs()

    if args.mock:
        print("=== 创建 Mock 数据 ===")
        create_mock_gsm8k(os.path.join(GSM8K_DIR, "test.jsonl"))
        create_mock_sft_data(
            os.path.join(SFT_DIR, "sft_gpt-oss-120b.jsonl"),
            os.path.join(SFT_DIR, "sft_gpt-oss-120b_filtered.jsonl"),
        )
        return

    if args.gsm8k_only or args.all:
        print("=== 下载 GSM8K ===")
        download_gsm8k()

    if args.all:
        print("\n=== 下载 SFT 训练数据 ===")
        download_sft_data()

    print("\n数据准备完成！")


if __name__ == "__main__":
    main()
