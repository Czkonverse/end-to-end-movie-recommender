# 端到端电影推荐系统

基于 [MovieLens](https://grouplens.org/datasets/movielens/) 数据集的端到端推荐系统项目，覆盖数据加载与清洗、数据划分、召回算法、离线评估和实验记录。当前仓库提供项目骨架和基础开发配置，算法与数据流程将在后续迭代中实现。

## 项目结构

| 目录或文件 | 作用 |
|---|---|
| `configs/` | 实验配置及超参数 |
| `data/` | 本地数据存储 |
| `docs/` | 技术设计文档 |
| `notebooks/` | EDA、可视化、探索性实验 |
| `src/recsys/data/` | 数据加载、清洗、划分 |
| `src/recsys/retrieval/` | 召回算法 |
| `src/recsys/evaluation/` | 评估指标与评估流程 |
| `tests/` | 单元测试 |
| `reports/` | 实验报告和图表 |
| `runs/` | 本地实验记录与日志 |
| `README.md` | 项目介绍 |
| `environment.yml` | Conda 环境 |
| `pyproject.toml` | Python 项目及开发工具配置 |
| `.gitignore` | Git 忽略规则 |

空目录通过 `.gitkeep` 保留在 Git 中。`data/` 和 `runs/` 的实际内容由 `.gitignore` 排除，不会被意外提交。

## 快速开始

需要安装 Conda。环境配置使用 `name: movie-recsys`，在项目根目录执行：

```bash
conda env create -f environment.yml
conda activate movie-recsys
pytest
```

环境创建时会以可编辑模式安装本项目及其开发依赖，包括 JupyterLab、pytest 和 Ruff。可选的代码检查命令：

```bash
ruff check .
```

## 数据说明

仓库不包含 MovieLens 原始数据。请将下载的数据放入 `data/`，实验日志和本地运行产物放入 `runs/`；这两个目录中除 `.gitkeep` 外的文件都不会进入 Git。
