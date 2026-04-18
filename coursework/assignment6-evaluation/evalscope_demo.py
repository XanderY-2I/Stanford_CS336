from pathlib import Path


def main() -> None:
    try:
        from evalscope import TaskConfig, run_task
        from evalscope.collections import CollectionSchema, DatasetInfo, WeightedSampler
        from evalscope.utils.io_utils import dump_jsonl_data
    except ModuleNotFoundError as e:
        print("[ERROR] 缺少 evalscope 依赖。")
        print("请先执行：")
        print("  pip install evalscope")
        print("  pip install 'evalscope[app]' -U")
        raise SystemExit(1) from e

    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)
    local_dataset_path = data_dir / "index_testset.jsonl"

    # 嵌套结构示例：数学组 + 推理组
    schema = CollectionSchema(
        name="reasoning_index",
        datasets=[
            CollectionSchema(
                name="math",
                weight=0.5,
                datasets=[
                    DatasetInfo(name="gsm8k", weight=0.5, tags=["en"]),
                    DatasetInfo(name="aime25", weight=0.5, tags=["en"]),
                ],
            ),
            CollectionSchema(
                name="logic",
                weight=0.5,
                datasets=[
                    DatasetInfo(name="arc", weight=0.5, tags=["en"]),
                    DatasetInfo(name="ceval", weight=0.5, tags=["zh"], args={"subset_list": ["logic"]}),
                ],
            ),
        ],
    )

    # 打印归一化后的权重分布
    print(schema.flatten())

    sampler = WeightedSampler(schema)
    mixed_data = sampler.sample(count=10)
    dump_jsonl_data(mixed_data, str(local_dataset_path))
    print(f"Saved sampled dataset to: {local_dataset_path}")

    task_cfg = TaskConfig(
        # model='qwen2.5-14b-instruct',
        # api_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
        # api_key=os.getenv('DASHSCOPE_API_KEY'),
        # eval_type='openai_api',
        model="openai-community/gpt2",
        datasets=["data_collection"],
        dataset_args={
            "data_collection": {
                "local_path": str(local_dataset_path),
                "shuffle": True,
            }
        },
        eval_batch_size=5,
        generation_config={"temperature": 0.0},
        use_cache="outputs/20260119_232050",
    )

    run_task(task_cfg=task_cfg)


if __name__ == "__main__":
    main()