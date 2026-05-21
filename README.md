# MR-RFS 无监督特征选择

本仓库实现了 **MR-RFS（Manifold-Regularized Regression-based Feature Selection）** 无监督特征选择算法，并基于多个 `.mat` 数据集完成聚类实验与论文式实验报告生成。

算法目标是在没有监督标签参与训练的情况下，从高维数据中选择少量能够保持局部流形结构和潜在聚类结构的代表性特征。

## 项目亮点

- 实现 MR-RFS 无监督特征选择算法；
- 使用 kNN 图和图拉普拉斯谱嵌入生成伪标签；
- 使用 $\ell_{2,1}$ 正则实现特征级稀疏选择；
- 支持 JAFFE、MNIST、TOX_171、Yale、lung 等 `.mat` 数据集；
- 输出 ACC、NMI、ARI 聚类评价指标；
## 目录结构

```text
.
├── dataset/                 # 数据集目录，本地放置 .mat 文件
├── report/
│   └── mrrfs_report.tex     # 论文式实验报告 LaTeX 源码
├── results/                 # 实验输出目录
├── generate_report.py       # 根据实验结果生成报告
├── mrrfs_experiment.py      # MR-RFS 算法与实验主程序
├── requirements.txt         # Python 依赖
├── .gitignore
└── README.md
```

## 环境要求

建议使用 Python 3.10。

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

如果 `python` 未加入 PATH，可将 `python` 替换为本机 Python 解释器的完整路径。

## 数据集格式

将 `.mat` 数据集放入 `dataset/` 目录。每个数据集应包含以下字段：

- `fea`：样本特征矩阵；
- `gnd`：样本真实标签，仅用于最终评价，不参与训练。

示例：

```text
dataset/
├── JAFFE.mat
├── MNIST.mat
├── TOX_171.mat
├── Yale.mat
└── lung.mat
```

## 运行实验

```powershell
.venv\Scripts\python.exe mrrfs_experiment.py --features 50 --output-dir results
```

实验默认比较三种方法：

| 方法 | 说明 |
| --- | --- |
| `All` | 使用全部原始特征 |
| `Variance` | 按方差选择指定数量特征 |
| `MRRFS` | 使用 MR-RFS 进行无监督特征选择 |

输出文件：

```text
results/
├── results.csv        # ACC、NMI、ARI 等实验指标
└── acc_summary.pdf    # ACC 对比图
```

## 生成报告

```powershell
.venv\Scripts\python.exe generate_report.py
```

报告相关文件：

```text
report/
├── mrrfs_report.tex
└── mrrfs_report.pdf
```

其中 `mrrfs_report.tex` 已整理为论文式格式，可直接继续修改排版和文字内容。

## 算法原理

MR-RFS 的优化目标为：

```text
min_W ||XW - F||_F^2 + alpha * Tr(W^T X^T L X W) + beta * ||W||_{2,1}
```

其中：

- `X`：标准化后的特征矩阵；
- `F`：由图拉普拉斯谱嵌入得到的伪标签；
- `L`：kNN 图对应的图拉普拉斯矩阵；
- `W`：回归系数矩阵；
- `||W||_{2,1}`：行稀疏正则项，用于筛选重要特征。

训练完成后，根据 `W` 的行范数对原始特征排序，选择排名靠前的特征。

## 实验指标

聚类完成后使用以下指标评价结果：

- `ACC`：聚类准确率；
- `NMI`：标准化互信息；
- `ARI`：调整兰德指数。

KMeans 聚类重复运行多次，并报告平均结果。

## 注意事项

- `dataset/` 默认不提交到仓库，避免上传本地数据集；
- `.venv/` 和 `results/` 默认不提交；
- 如果需要在仓库中展示实验结果，可手动取消忽略 `results/results.csv` 或将关键结果写入 README；
- 当前环境未检测到 TeX 编译器时，PDF 可由 `generate_report.py` 使用 Python 生成。

## 复现流程

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe mrrfs_experiment.py --features 50 --output-dir results
.venv\Scripts\python.exe generate_report.py
```

