# 归档文档（0.1，已过时）

这里的文件保留历史，**不要照着做**：

| 文件 | 为什么归档 |
| --- | --- |
| `technical_documentation_v0.md` | 36KB 的架构/部署/K8s 混合文档，含大量未经验证的性能数字（「检索准确率 85%+」「<50ms」「BLEU-4 0.35-0.45」），且引用已删除的脚本与不存在的 Dockerfile；其中部分指标与旧代码自相矛盾（旧评估对中文恒为 0）。 |
| `quickstart_v0.md` | 指向已删除的 `setup.sh`、`inference/api.py`、`scripts/download_data.py` 等入口。 |

现行文档：

* [README](../README.md) — 安装、快速开始、API、评估
* [architecture.md](../architecture.md) — 设计取舍与模块职责
* [safety.md](../safety.md) — 使用边界、隐私、已知失效模式
* [CHANGELOG.md](../../CHANGELOG.md) — 0.1 → 0.2 的逐条修复记录

如果你需要旧版的部署灵感（Kubernetes、NFS 模型存储），可以从归档文档里取用**结构**，
但其中的版本号、端口、路径与性能结论都需要重新核实。
