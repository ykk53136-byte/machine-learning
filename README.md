# MR-RFS 无监督特征选择实验

本项目实现了基于回归学习及流形结构保持的无监督特征选择算法 MR-RFS，并在 `dataset/` 中的 `.mat` 数据集上运行聚类实验，生成实验结果和 LaTeX 报告。

## 项目结构

```text
.
├── dataset/                 # 本地数据集，包含 fea 和 gnd 字段
├── mrrfs_experiment.py      # MR-RFS 算法与实验入口
├── generate_report.py       # 根据 results.csv 生成报告
├── requirements.txt         # Python 依赖
├── results/                 # 实验输出
└── report/
    └── mrrfs_report.tex     # 论文式实验报告源码
```

## 环境安装

建议使用 Python 3.10。

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

如果 `python` 不在 PATH 中，可使用本机 Python 的完整路径创建虚拟环境。

## 运行实验

```powershell
.venv\Scripts\python.exe mrrfs_experiment.py --features 50 --output-dir results
```

实验会对每个数据集比较三种方法：

- `All`：使用全部特征；
- `Variance`：按方差选择 50 个特征；
- `MRRFS`：使用本文实现的 MR-RFS 选择 50 个特征。

输出文件：

- `results/results.csv`：ACC、NMI、ARI 等实验指标；
- `results/acc_summary.pdf`：ACC 对比图。

## 生成报告

```powershell
.venv\Scripts\python.exe generate_report.py
```

报告文件位于：

- `report/mrrfs_report.tex`
- `report/mrrfs_report.pdf`


## 算法说明

MR-RFS 的优化目标为：

```text
min_W ||XW - F||_F^2 + alpha * Tr(W^T X^T L X W) + beta * ||W||_{2,1}
```

其中：

- `X` 为标准化后的特征矩阵；
- `F` 为由 kNN 图拉普拉斯谱嵌入得到的伪标签；
- `L` 为图拉普拉斯矩阵；
- `||W||_{2,1}` 用于诱导行稀疏，按 `W` 的行范数选择特征。

优化采用迭代重加权策略，并用共轭梯度法求解每轮线性方程。

## 说明

`dataset/`、`.venv/`、`results/` 和生成的 PDF 被 `.gitignore` 忽略，避免提交本地数据、环境和实验产物。需要复现实验时，将数据集放入 `dataset/` 后按上述命令运行即可。

