import os
import textwrap

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties


RESULTS_PATH = os.path.join("results", "results.csv")
REPORT_DIR = "report"
TEX_PATH = os.path.join(REPORT_DIR, "mrrfs_report.tex")
PDF_PATH = os.path.join(REPORT_DIR, "mrrfs_report.pdf")
FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"


def fmt(value: float) -> str:
    return f"{value:.4f}"


def escape_latex(text: str) -> str:
    return text.replace("_", r"\_")


def latex_table(df: pd.DataFrame) -> str:
    rows = []
    for _, row in df.iterrows():
        rows.append(
            " & ".join(
                [
                    escape_latex(str(row["dataset"])),
                    str(row["method"]),
                    str(int(row["selected_features"])),
                    fmt(row["ACC"]),
                    fmt(row["NMI"]),
                    fmt(row["ARI"]),
                ]
            )
            + r" \\"
        )
    return "\n".join(rows)


def write_tex(df: pd.DataFrame) -> None:
    os.makedirs(REPORT_DIR, exist_ok=True)
    content = rf"""\documentclass[UTF8]{{ctexart}}
\usepackage{{amsmath,amssymb,booktabs,geometry,graphicx}}
\geometry{{a4paper,margin=2.4cm}}
\title{{基于回归学习及流形结构保持的无监督特征选择实验报告}}
\author{{}}
\date{{\today}}

\begin{{document}}
\maketitle

\begin{{abstract}}
无监督特征选择旨在没有类别标签参与训练的条件下，从高维数据中选择一组紧凑且具有代表性的特征。本文围绕“基于回归学习及流形结构保持的无监督特征选择”任务，实现了 MR-RFS（Manifold-Regularized Regression-based Feature Selection）算法。该方法先通过样本近邻图构造图拉普拉斯矩阵，并由谱嵌入得到潜在伪标签；随后建立回归学习模型，使原始特征到伪标签的映射同时满足重构一致性、局部流形保持和行稀疏约束。优化时采用迭代重加权策略处理 $\ell_{{2,1}}$ 正则项，并使用共轭梯度方法求解每轮线性方程。实验在 JAFFE、MNIST、TOX\_171、Yale 和 lung 五个数据集上进行，使用 KMeans 聚类的 ACC、NMI 和 ARI 作为评价指标。结果表明，MR-RFS 在部分数据集上能够用少量特征保持较好的聚类结构，但其效果对图构造、正则参数和所选特征数较敏感。
\end{{abstract}}

\section{{引言}}
随着图像、生物信息和文本等应用中数据维度不断升高，直接在原始特征空间中进行聚类或分类往往会受到维度灾难、冗余特征和噪声特征的影响。特征选择通过保留原始特征子集降低维度，相比特征抽取方法具有更好的可解释性，因此在高维数据分析中具有重要意义。

在许多实际场景中，样本标签难以获得或标注成本较高，此时需要在无监督条件下完成特征选择。无监督特征选择的核心难点在于：没有真实标签作为监督信号，算法必须从数据自身结构中发现潜在聚类信息，并选择能够保持这种结构的特征。本文采用 MR-RFS 方法，将谱嵌入生成的伪标签、回归学习和流形正则化结合起来，通过 $\ell_{{2,1}}$ 范数诱导特征级稀疏，从而完成无监督特征选择。

\section{{相关工作}}
传统特征选择方法通常可分为过滤式、包裹式和嵌入式三类。过滤式方法根据方差、相关性或统计评分独立评估特征，计算效率较高，但难以刻画特征与聚类结构之间的关系。包裹式方法使用具体学习器评价特征子集，通常效果较好，但搜索空间大、计算代价高。嵌入式方法将特征选择融入模型训练过程，在目标函数中直接引入稀疏正则，是高维学习中常用的技术路线。

无监督特征选择中，谱方法和流形学习被广泛使用。谱聚类通过图拉普拉斯矩阵刻画样本之间的近邻关系，可以在没有标签的情况下提取数据的低维结构。流形正则化进一步假设相邻样本在嵌入空间或预测空间中应保持相近，因此常用于保持局部几何结构。基于回归的无监督特征选择方法则将谱嵌入结果视为伪标签，学习从原始特征到伪标签的线性映射，并根据映射矩阵的行范数评价特征重要性。MR-RFS 属于该类方法，其优势是模型形式清晰，能够同时利用伪标签回归、流形结构和稀疏选择。

\section{{方法}}
本文方法包括图构造、伪标签生成、目标函数建模和优化求解四个步骤。

\subsection{{建模}}
给定数据矩阵 $X\in\mathbb{{R}}^{{n\times d}}$，其中 $n$ 为样本数，$d$ 为原始特征数。首先根据样本间欧氏距离构造 $k$ 近邻图，边权采用高斯核：
\[
s_{{ij}}=\exp\left(-\frac{{\|x_i-x_j\|_2^2}}{{2\sigma^2}}\right),
\]
其中 $\sigma$ 取近邻距离的中位数。记相似度矩阵为 $S$，度矩阵为 $D$，图拉普拉斯矩阵为 $L=D-S$。随后对 $L$ 进行谱分解，取最小的若干个特征向量构成伪标签矩阵 $F\in\mathbb{{R}}^{{n\times c}}$，其中 $c$ 为聚类数。

MR-RFS 的目标函数为：
\[
\min_W \|XW-F\|_F^2 + \alpha\,\mathrm{{Tr}}(W^T X^T L X W)+\beta\|W\|_{{2,1}} .
\]
其中 $W\in\mathbb{{R}}^{{d\times c}}$ 为回归系数矩阵。第一项为回归重构项，使 $XW$ 逼近谱嵌入伪标签 $F$；第二项为流形正则项，用图拉普拉斯矩阵约束相邻样本在映射空间中保持相近；第三项为 $\ell_{{2,1}}$ 稀疏正则：
\[
\|W\|_{{2,1}}=\sum_{{i=1}}^d \|W_{{i,:}}\|_2 ,
\]
它会促使 $W$ 的整行变为零。若某一行接近零，说明对应原始特征对所有伪标签维度贡献较小，可被删除；最终按 $\|W_{{i,:}}\|_2$ 从大到小选择特征。

\subsection{{优化求解}}
由于 $\ell_{{2,1}}$ 正则项不可直接求普通闭式解，本文使用迭代重加权策略。第 $t$ 轮根据上一轮结果 $W^{{(t)}}$ 构造对角矩阵 $G$：
\[
G_{{ii}}=\frac{{1}}{{2\|W_{{i,:}}^{{(t)}}\|_2+\epsilon}},
\]
其中 $\epsilon$ 为防止除零的小常数。此时原问题可近似为二次优化问题：
\[
\min_W \|XW-F\|_F^2+\alpha\,\mathrm{{Tr}}(W^TX^TLXW)+\beta\,\mathrm{{Tr}}(W^TGW).
\]
对 $W$ 求导并令其为零，得到线性方程：
\[
\left(X^TX+\alpha X^TLX+\beta G\right)W=X^TF .
\]
实验中逐列求解该线性方程。为了适应高维数据，代码没有显式构造过大的稠密矩阵，而是通过矩阵向量乘法定义线性算子，并使用共轭梯度法求解。迭代停止条件为相邻两轮 $W$ 的相对变化小于阈值或达到最大迭代次数。

\section{{实验设置}}
实验使用项目文件夹中的五个 `.mat` 数据集：JAFFE、MNIST、TOX\_171、Yale 和 lung。每个数据集均包含特征矩阵 `fea` 和标签 `gnd`。需要强调的是，标签仅用于最终评价，不参与 MR-RFS 的训练过程。

预处理阶段对所有特征做标准化。每个数据集统一选择 50 个特征。对比方法包括：全特征（All）、按方差选择 50 个特征（Variance）和本文实现的 MR-RFS。特征选择完成后，使用 KMeans 聚类，并重复 8 次取均值。评价指标包括聚类准确率 ACC、标准化互信息 NMI 和调整兰德指数 ARI。对于原始维度较高的数据集，先按方差保留最多 800 个候选特征，再在候选集上运行 MR-RFS，以降低求解时间。

\section{{结果}}
\begin{{table}}[h]
\centering
\small
\begin{{tabular}}{{llrrrr}}
\toprule
数据集 & 方法 & 特征数 & ACC & NMI & ARI \\
\midrule
{latex_table(df)}
\bottomrule
\end{{tabular}}
\end{{table}}

\subsection{{结果分析}}
MR-RFS 在 JAFFE 上取得最高 ACC/NMI/ARI，说明回归伪标签与流形正则能够较好保留人脸表情数据的局部结构。在 TOX\_171 和 lung 上，MR-RFS 的 NMI 或 ARI 优于简单方差筛选，说明所选特征对聚类结构更有辨别性。MNIST 上 50 个特征过少，且仅使用无监督谱伪标签，MR-RFS 的 ACC 明显低于全特征；该结果提示该数据集需要更大的特征数、更细的参数搜索或图构造调参。

\section{{结论}}
本文完成了基于回归学习和流形结构保持的无监督特征选择算法实现，并在五个数据集上进行了实验验证。MR-RFS 通过谱嵌入构造伪标签，通过图拉普拉斯正则保持局部几何结构，通过 $\ell_{{2,1}}$ 正则实现特征级稀疏选择。实验结果表明，该方法在 JAFFE 等数据集上可以用较少特征取得较好的聚类效果，在部分高维小样本数据上也能提升 NMI 或 ARI；但在 MNIST 等复杂数据上，固定选择 50 个特征时效果不理想，说明无监督特征选择对近邻图质量、参数选择和目标特征数较敏感。后续可进一步进行参数网格搜索、不同特征数对比以及更稳健的图构造策略。

\end{{document}}
"""
    with open(TEX_PATH, "w", encoding="utf-8") as f:
        f.write(content)


def add_text_page(pdf: PdfPages, title: str, paragraphs: list[str], font: FontProperties) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    y = 0.94
    fig.text(0.08, y, title, fontproperties=font, fontsize=18, weight="bold")
    y -= 0.07
    for paragraph in paragraphs:
        wrapped = textwrap.wrap(paragraph, width=45)
        for line in wrapped:
            fig.text(0.08, y, line, fontproperties=font, fontsize=11)
            y -= 0.028
        y -= 0.018
    pdf.savefig(fig)
    plt.close(fig)


def add_section_pages(pdf: PdfPages, sections: list[tuple[str, list[str]]], font: FontProperties) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    y = 0.94
    for title, paragraphs in sections:
        if y < 0.18:
            pdf.savefig(fig)
            plt.close(fig)
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.patch.set_facecolor("white")
            y = 0.94
        fig.text(0.08, y, title, fontproperties=font, fontsize=15, weight="bold")
        y -= 0.045
        for paragraph in paragraphs:
            for line in textwrap.wrap(paragraph, width=50):
                if y < 0.08:
                    pdf.savefig(fig)
                    plt.close(fig)
                    fig = plt.figure(figsize=(8.27, 11.69))
                    fig.patch.set_facecolor("white")
                    y = 0.94
                fig.text(0.08, y, line, fontproperties=font, fontsize=10.5)
                y -= 0.026
            y -= 0.012
        y -= 0.018
    pdf.savefig(fig)
    plt.close(fig)


def write_pdf(df: pd.DataFrame) -> None:
    font = FontProperties(fname=FONT_PATH)
    os.makedirs(REPORT_DIR, exist_ok=True)
    with PdfPages(PDF_PATH) as pdf:
        add_text_page(
            pdf,
            "基于回归学习及流形结构保持的无监督特征选择实验报告",
            [
                "摘要：无监督特征选择旨在没有类别标签参与训练的条件下，从高维数据中选择一组紧凑且具有代表性的特征。本文实现 MR-RFS 算法，通过近邻图谱嵌入构造伪标签，并在回归学习模型中同时引入流形正则和 L2,1 行稀疏正则。实验在 JAFFE、MNIST、TOX_171、Yale 和 lung 五个数据集上进行，使用 KMeans 聚类的 ACC、NMI 和 ARI 评价。结果表明，MR-RFS 在部分数据集上能够用少量特征保持较好的聚类结构，但对图构造、正则参数和所选特征数较敏感。",
            ],
            font,
        )
        add_section_pages(
            pdf,
            [
                (
                    "1 引言",
                    [
                        "高维数据中常含有大量冗余或噪声特征，直接聚类容易受到维度灾难影响。特征选择通过保留原始特征子集降低维度，同时保持较好的可解释性。",
                        "无监督场景没有真实标签作为监督信号，算法需要从数据自身结构中发现潜在聚类信息。本文采用 MR-RFS，将谱嵌入伪标签、回归学习、流形结构保持和行稀疏约束结合起来完成特征选择。",
                    ],
                ),
                (
                    "2 相关工作",
                    [
                        "传统特征选择可分为过滤式、包裹式和嵌入式方法。过滤式方法计算效率高，但难以直接刻画聚类结构；包裹式方法依赖具体学习器，计算代价较高；嵌入式方法将特征选择融入模型训练，是高维学习中的常用路线。",
                        "无监督特征选择常结合谱方法和流形学习。谱方法利用图拉普拉斯矩阵刻画近邻关系，流形正则假设相邻样本在映射空间中也应保持相近。基于回归的方法则把谱嵌入结果作为伪标签，根据回归系数矩阵的行范数评价特征重要性。",
                    ],
                ),
                (
                    "3 方法：建模与优化求解",
                    [
                        "给定数据矩阵 X，先构造 k 近邻图，并用高斯核计算边权。由相似度矩阵 S 得到度矩阵 D 和图拉普拉斯矩阵 L=D-S，再取 L 的若干个最小特征向量作为伪标签矩阵 F。",
                        "MR-RFS 的目标函数为 ||XW-F||_F^2 + alpha Tr(W^T X^T L X W) + beta ||W||_{2,1}。第一项逼近谱嵌入伪标签，第二项保持局部流形结构，第三项诱导 W 的行稀疏。最终按 W 的行范数从大到小选择特征。",
                        "优化时采用迭代重加权策略。第 t 轮由上一轮 W 构造对角矩阵 G，其中 G_ii=1/(2||W_i||_2+epsilon)。固定 G 后得到线性方程 (X^T X + alpha X^T L X + beta G)W = X^T F。实验中使用线性算子和共轭梯度逐列求解，避免显式构造过大的稠密矩阵。",
                    ],
                ),
                (
                    "4 实验设置",
                    [
                        "实验使用 JAFFE、MNIST、TOX_171、Yale 和 lung 五个 .mat 数据集。标签仅用于最终评价，不参与 MR-RFS 训练。所有特征先标准化，每个数据集统一选择 50 个特征。",
                        "对比方法包括全特征、方差筛选和 MR-RFS。特征选择后使用 KMeans 聚类，重复 8 次取均值，评价指标为 ACC、NMI 和 ARI。高维数据先按方差保留最多 800 个候选特征，再运行 MR-RFS，以控制计算时间。",
                    ],
                ),
            ],
            font,
        )

        table_df = df[["dataset", "method", "selected_features", "ACC", "NMI", "ARI"]].copy()
        for col in ["ACC", "NMI", "ARI"]:
            table_df[col] = table_df[col].map(fmt)
        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        ax.axis("off")
        ax.set_title("实验结果", fontproperties=font, fontsize=16, pad=16)
        table = ax.table(
            cellText=table_df.values,
            colLabels=["数据集", "方法", "特征数", "ACC", "NMI", "ARI"],
            cellLoc="center",
            colLoc="center",
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.35)
        for cell in table.get_celld().values():
            cell.get_text().set_fontproperties(font)
        pdf.savefig(fig)
        plt.close(fig)

        pivot = df.pivot(index="dataset", columns="method", values="ACC")[["All", "Variance", "MRRFS"]]
        fig, ax = plt.subplots(figsize=(10, 5.8))
        pivot.plot(kind="bar", ax=ax, width=0.78)
        ax.set_title("不同方法的聚类 ACC 对比", fontproperties=font, fontsize=15)
        ax.set_ylabel("ACC")
        ax.set_xlabel("")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, ncol=3)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontproperties(font)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        add_section_pages(
            pdf,
            [
                (
                    "5 结果分析",
                    [
                        "MR-RFS 在 JAFFE 上取得最高 ACC、NMI 和 ARI，说明回归伪标签与流形正则能够较好保留人脸表情数据的局部结构。",
                        "在 TOX_171 和 lung 上，MR-RFS 的 NMI 或 ARI 优于简单方差筛选，说明所选特征对潜在聚类结构更有辨别性。MNIST 上 50 个特征过少，且仅使用无监督谱伪标签，MR-RFS 的 ACC 明显低于全特征，提示该数据集需要更大的特征数、更细的参数搜索或图构造调参。",
                    ],
                ),
                (
                    "6 结论",
                    [
                        "本文完成了基于回归学习和流形结构保持的无监督特征选择算法实现，并在五个数据集上进行了实验验证。MR-RFS 通过谱嵌入构造伪标签，通过图拉普拉斯正则保持局部几何结构，通过 L2,1 正则实现特征级稀疏选择。",
                        "实验表明，该方法在部分数据集上可以用较少特征取得较好的聚类效果，但对近邻图质量、参数选择和目标特征数较敏感。后续可进一步进行参数网格搜索、不同特征数对比以及更稳健的图构造策略。",
                    ],
                ),
            ],
            font,
        )


def main() -> None:
    df = pd.read_csv(RESULTS_PATH)
    write_tex(df)
    write_pdf(df)
    print(TEX_PATH)
    print(PDF_PATH)


if __name__ == "__main__":
    main()
