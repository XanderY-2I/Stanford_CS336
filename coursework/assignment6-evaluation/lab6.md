# Lab6 实验记录与云端执行清单（Evaluation Frameworks）

## 1. 完成状态

- 已完成 lab6 两个核心文件阅读与核对：README.md、README.ipynb。
- 已完成示例脚本可交付化整理：lm_eval_demo.py、evalscope_demo.py。
- 已完成本地目录与产物检查：data/index_testset.jsonl、outputs/* 存在。
- 当前唯一阻塞项：本地环境尚未安装 lm_eval 与 evalscope 依赖，因此尚未本地端到端实跑。

## 2. 本次代码与文档修改

### 2.1 lm_eval_demo.py 改造

- 增加 main() 入口与脚本 guard，避免 import 时副作用执行。
- 增加依赖缺失提示（ModuleNotFoundError 时提供安装方向）。
- 保留 zero-shot / few-shot 的演示流程。
- 增加结果持久化：输出到 outputs/lm_eval_demo/combined_results.json。

### 2.2 evalscope_demo.py 改造

- 增加 main() 入口与脚本化结构。
- 增加依赖缺失提示，缺少 evalscope 时可快速定位。
- 增加 data/ 自动创建逻辑，避免写入索引文件时报路径错误。
- 保留 schema + weighted sampler + run_task 主要流程。

### 2.3 README.md 修正

- 修正目录名与文件名不一致：assignment6_evaluation -> assignment6-evaluation。
- 修正 demo.ipynb 引用为 README.ipynb。
- 增加运行前快速依赖自检命令。

## 3. 本地验证记录

### 3.1 文件与目录

- data/index_testset.jsonl 已存在。
- outputs 目录下已有历史输出目录。

### 3.2 语法检查

已执行：

```bash
python -m py_compile lm_eval_demo.py evalscope_demo.py
```

结果：通过（无语法错误）。

### 3.3 依赖检查

已执行：

```bash
python - <<'PY'
mods = ['lm_eval', 'evalscope']
for m in mods:
  try:
    __import__(m)
    print(m, 'OK')
  except Exception as e:
    print(m, 'MISSING', type(e).__name__)
PY
```

结果：

- lm_eval -> MISSING
- evalscope -> MISSING

## 4. 云端最短执行路径（建议照跑）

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

# 3) 依赖自检
python - <<'PY'
mods = ['lm_eval', 'evalscope']
for m in mods:
  try:
    __import__(m)
    print(m, 'OK')
  except Exception as e:
    print(m, 'MISSING', type(e).__name__)
PY

# 4) 跑 demo 脚本
mkdir -p logs
python lm_eval_demo.py 2>&1 | tee logs/01_lm_eval_demo.log
python evalscope_demo.py 2>&1 | tee logs/02_evalscope_demo.log
```

可选可视化：

```bash
evalscope app
```

## 5. 交付物清单

建议最终提交时至少包含：

- 实验记录：lab6.md。
- 运行日志：logs/01_lm_eval_demo.log、logs/02_evalscope_demo.log。
- 结果文件：outputs/lm_eval_demo/combined_results.json 及 evalscope 输出目录。
- 可视化截图：evalscope app 页面关键样例截图（如课程要求需要）。

## 6. 风险与注意事项

- 代码/数学任务（例如 humaneval、mbpp）执行时间可能较长，先用小规模冒烟。
- 若使用在线 API 模型，先配置 API Key、Base URL、并检查网络连通性。
- 若出现数据源下载失败，优先检查网络与镜像源设置，再重试。

## 7. 结论

lab6 代码与文档层面已完成；当前只差云端安装依赖并执行脚本产出结果。按本清单执行后，可直接进入报告补图与提交阶段。
