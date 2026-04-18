import json
import os
from pathlib import Path


def main() -> None:
    try:
        from lm_eval import evaluator
        from lm_eval.models.huggingface import HFLM
    except ModuleNotFoundError as e:
        print("[ERROR] 缺少 lm-evaluation-harness 依赖。")
        print("请先执行：")
        print("  pip install -e .")
        print("  pip install -e .[math]")
        raise SystemExit(1) from e

    os.environ["HF_ALLOW_CODE_EVAL"] = "1"

    # eval_model_path = "/home/magnus-share/xuhu/model/Qwen2___5-Math-1___5B"
    eval_model_path = "openai-community/gpt2"
    zero_shot_tasks = ["arc_easy", "piqa", "lambada", "triviaqa"]
    few_shot_tasks = ["humaneval", "mbpp", "gsm8k", "minerva_math"]
    all_results = {}

    # 只创建一次模型实例
    lm = HFLM(
        pretrained=eval_model_path,
        tokenizer=eval_model_path,
        batch_size=32,
        device="cpu",
        max_length=1024,
    )

    # 1) Zero-shot evaluation
    print(f"Evaluating zero-shot tasks: {zero_shot_tasks}")
    results_zero = evaluator.simple_evaluate(
        model=lm,
        tasks=zero_shot_tasks,
        num_fewshot=0,
        limit=1,
        batch_size=32,
        gen_kwargs={"max_gen_toks": 512},
        confirm_run_unsafe_code=True,
    )
    all_results.update(results_zero["results"])

    # 2) Few-shot evaluation
    print(f"Evaluating 3-shot tasks: {few_shot_tasks}")
    results_few = evaluator.simple_evaluate(
        model=lm,
        tasks=few_shot_tasks,
        num_fewshot=3,
        limit=1,
        batch_size=32,
        gen_kwargs={"max_gen_toks": 512},
        confirm_run_unsafe_code=True,
    )
    all_results.update(results_few["results"])

    print("Combined results keys:", list(all_results.keys()))
    print("all_results:", all_results)

    out_dir = Path("outputs") / "lm_eval_demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "combined_results.json"
    out_path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved combined results to: {out_path}")


if __name__ == "__main__":
    main()