# 结果核对与运行环境

## 读数

从仓库根目录运行 `python3 scripts/course/verify_results.py`。脚本验证 19 个模型的种子范围与缺失值、对照胜场、配对反转数、分叉正负号、P0 节点身份与贪心命中。它不训练、不启动游戏，也不重新估计报告中的置信区间。配对 Bootstrap 与精确 McNemar 的实现见 [tune_report.py](../scripts/course/tune_report.py)。

| 记录 | 对应实验 | 主要入口 |
|---|---|---|
| [ScratchU 配置摘要](../results/course-next/train/ScratchU/config.json) | course-next-20261223 | next_train.py |
| [分叉数据](../results/forks.csv) | course-causal-1224 | cluster_causal.py、branch_replay.py |
| [正式微调](../results/course-formal/paired.json) | course-formal-1224 | formal_fit.py、formal_report.py |
| [完整第四轮](../results/course-r4signed/paired.json) | course-r4signed-1224 | r4_fit.py、r4_report.py、r4_extend.py |
| [P0](../results/course-r4p1/p0/README.md) 与 [P1](course-r4p1-1225.md) | course-r4p1-1225 | p0_diag.py、p1_collect.py、p1_fit.py、p1_queue.py |

脚本位于 scripts/course。Git 保存小型配置、结果、检查点回执和抽取后的 CSV。各 run 的原始记录位于授权集群工作区的 runs 下。frozen.sha256 对应当时的完整部署目录，包含本仓库未分发的文件。历史批次原始回执、模型、观测张量、上游仓库和游戏资产均不随 Git 分发。CSV 足以复算汇报胜场，单靠它无法重新训练模型。

[导出工具](../scripts/course/export_evidence.py) 仅供有历史完整本地镜像的维护者使用。运行 `python3 scripts/course/export_evidence.py 镜像的results目录 新输出目录`，需要 course-next/play、course-formal、course-causal、course-r4signed，包含分组结果、回执、历史基线和分叉原始行。输出到新目录，复核后再替换报告快照。

## 测试和集群

历史 GPU 环境为 Linux、Python 3.11、PyTorch 2.10.0+cu128、NumPy、.NET 9、游戏 v0.115.0 与 SpireNet 提交 192d5c650e8156481db515c67fc5fa182e6c7a13。上游本地补丁保存在 scripts/distill。使用已有环境测试时将 SPIRENET 指向已准备好的上游目录。

```bash
PYTHONPATH="$SPIRENET/py" python3 -m unittest discover -s tests
```

已有授权和 SSH 配置时，在本地被忽略的 .cluster.env 中设置 SPIRE_HOST 与 SPIRE_WORKSPACE。执行 `bash scripts/course/p1_sync.sh` 拉取进度。P1 的集群端已独立调度，不要为查询而重复启动。脚本依赖部署目录、历史 runs、外部模型与宿主，不能在空白克隆里直接启动训练。

P1 结束后先核对 collect/complete.json、各检查点、paired.json 与 extension/decision.json。若有扩展，再核对 extension/paired.json。仅将审计后的终局结果加入汇报。运行中日志与临时状态默认不提交。
