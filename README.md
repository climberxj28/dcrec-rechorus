# DCRec 课程复现

在 ReChorus 2.0 中复现论文 [Debiased Contrastive Learning for Sequential Recommendation](https://arxiv.org/abs/2303.11780)。对照模型为 SASRec 和 GRU4Rec。课程实验计划使用 Amazon Grocery 和 MovieLens 1M。

## 第一遍怎么跑

在项目根目录运行以下命令。服务器已有可用的 PyTorch 和数值计算依赖时，项目环境可以从现有 Python 继承这些包。

```bash
python -m venv --system-site-packages .venv
.venv/bin/python -m pip install --no-deps -r requirements-server.txt
.venv/bin/python -c 'import torch, numpy, pandas, scipy, sklearn, yaml, tqdm; print(torch.__version__, torch.cuda.is_available())'
bash scripts/smoke-sasrec.sh 0
```

最后一行使用 GPU 0 在 Amazon Grocery 上训练一轮并评测。`bash scripts/smoke-sasrec.sh ""` 可强制用 CPU。日志和权重写进各自的 `runs/sasrec-smoke.*` 目录。验证运行用于检查环境，正式实验需确定训练轮次和评测设置。

课程服务器的 Python 为 3.12.2，PyTorch 为 2.4.1+cu121。服务器上的项目环境已准备使用 `/home/zbq/dcrec-rechorus/.venv`。服务器访问 PyPI 超时时，把对应 NumPy wheel 上传后，用 `.venv/bin/python -m pip install --no-index --no-deps /path/to/numpy.whl` 离线安装，命令中的路径替换为完整 wheel 路径。

## 验证 DCRec

```bash
bash scripts/smoke-dcrec.sh 0
```

这条命令在 Amazon Grocery 的完整训练集上训练一轮，随后输出验证集和测试集的 HR@5/10 与 NDCG@5/10。查看对应的 `runs/dcrec-smoke.*/run.log`。在 `src/` 目录也可以从 `python main.py --model_name DCRec --path ../data` 启动正式实验，并传入小组确定的参数。

DCRec 用三种表示打分：Transformer 编码的用户历史，以及最后一件历史物品在转移图、共交互图上的表示。两张图均由训练集构建，验证集和测试集沿用同一份图与 ReChorus 的评测候选。训练使用论文的全物品交叉熵和两项 InfoNCE，其中对比权重由三个从众信号估计。图扰动按作者代码的批处理方式移除该批用户的转移边。权重裁剪到 `[0, 1]`，KL 在归一化权重分布上计算。图运算由 SciPy 和 PyTorch 实现。

## 目录怎么看

| 文件或目录 | 用途 |
|---|---|
| `src/main.py` | 启动入口，把数据读取、模型和训练评测串起来 |
| `src/models/sequential/` | 序列推荐模型，包括 `DCRec.py`、`SASRec.py` 和 `GRU4Rec.py` |
| `src/utils/dcrec_graph.py` | 用训练交互建图、生成批次扰动图和内外邻居均值 |
| `src/helpers/SeqReader.py` | 读取训练、验证和测试数据，构建时序历史 |
| `src/helpers/BaseRunner.py` | 训练、验证、早停和计算 HR、NDCG |
| `data/` | Amazon Grocery 有现成划分。MovieLens 1M 提供了预处理 Notebook，正式实验前需生成数据 |
| `scripts/smoke-sasrec.sh` | SASRec 的单轮环境验证命令 |
| `scripts/smoke-dcrec.sh` | DCRec 的单轮训练和评测命令 |
| `requirements-server.txt` | 服务器项目环境额外固定的依赖 |
| `runs/` | 脚本生成的实验日志和模型权重 |

## 两人怎么接手

- A 维护 DCRec 实现和模型配置，核对正式实验使用的参数。
- B 准备 MovieLens 1M，跑通两个对照模型。联调后，用统一的数据划分和评测口径运行两份数据上的三个模型。

ReChorus 基础版本固定为 [c164ec4](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5)，保留 [上游说明](README.upstream.md) 和 [MIT 许可证](LICENSE)。DCRec 的 [作者实现](https://github.com/HKUDS/DCRec) 可用于核对算法。
