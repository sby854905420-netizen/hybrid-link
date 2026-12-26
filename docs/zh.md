# HybridLink 单卡运行指南

使用 x86-64 Linux 或 WSL2，准备 Python 3、Bash、flock、支持 FTS5 的 SQLite、GCC 和 G++。主方法已在 RTX PRO 6000 Blackwell 96 GB 验证，驱动需要支持 CUDA 13。建议为依赖与模型预留至少 120 GiB 磁盘空间，另计数据和输出。

```bash
git clone https://github.com/sby854905420-netizen/hybrid-link.git
cd hybrid-link
./examples/demo.sh
```

上述命令自动建立五个合成数据库，创建 Python 3.11 的统一环境，安装 237 项锁定依赖并运行 BM25。无需密钥。首次下载完整环境所需时间取决于网络速度。

在当前终端以隐藏输入方式设置 OpenRouter 密钥，再运行主方法。以下命令会产生 API 费用。

```bash
read -rsp 'OpenRouter API key: ' OPENROUTER_API_KEY && echo
export OPENROUTER_API_KEY
./run.sh --dataset BIRD --input-dir run/example --method hybridlink --seed 10619609 --tag demo
unset OPENROUTER_API_KEY
```

主方法在一张卡上顺序完成向量检索、五库重排和模式链接。所有生成对话均通过 OpenRouter，采用 Low 思考和 Qwen4 官方推荐的思考采样参数。结果在 `run/experiments/demo/BIRD/hybridlink/seed_10619609/prediction.json`。相同参数与标签可续跑，更换输入时请换标签。

用 `./run.sh --dataset all --method all --plan` 预览四个数据集的 57 个实验输出路径。正式实验需要自行准备[数据文件](../data/README.md)。仓库包含合成样例生成器，真实数据、模型缓存、原始请求和论文实验存档都不随代码发布。

[方法出处](../baseline/README.md) · [环境和推理配置](deployment.md) · [评测](evaluation.md)

## 当前方法

选库采用列、表、库三路向量检索，前五候选的检索均分与重排概率各占 50%。BM25 只参与选表和选列。使用 V1 提示词，每路取前 9 张表，每表每路取前 30 个普通列。补桥限定在表候选内，剪枝后补键，再移除仍无列的表。请使用新标签运行。下游 [AV-SQL v2](../SQL%20Generation/README.md) 用 `--linking-tag` 读取对应的表列预测，按方言检查函数与候选范围。
