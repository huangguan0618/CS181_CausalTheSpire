# CounterSpire · 学生应该在什么时候模仿教师？

在《杀戮尖塔 2》的 Ironclad A10 环境中，用冻结学生的分叉对局选择蒸馏目标。当前结果显示，Signed 明显改变了训练节点上的决策，尚未在千局评测中超过完整第四轮加权蒸馏。

**准备课程汇报请读 [handoff.md](handoff.md)**。其中包含讲述顺序、模型起点、结果表、局限和待补的 P1 结果。

## 离线核对

在仓库根目录运行以下命令。只需 Python 3.11+ 标准库，不启动游戏或训练。

```bash
python3 scripts/course/verify_results.py
python3 scripts/course/p0_diag_summary.py results/course-r4p1/p0
```

- [逐局胜负](results/games.csv) 按种子对齐。1 为通关，0 为失败，空白表示未评测或已排除。
- [分叉记录](results/forks.csv) 含原动作、干预动作、两个结局及收益符号，不含可重建模型输入的完整观测。
- [实验环境与数据](docs/reproduction.md) 说明如何定位原始记录、运行测试和查询集群。
- [蒸馏实现](counterspire/distill/) 与 [实验脚本](scripts/course/) 分开放置。历史训练和评测需要外部 SpireNet、游戏文件、模型和数据分片。
