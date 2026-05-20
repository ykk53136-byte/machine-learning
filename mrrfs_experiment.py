import argparse
import os
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csgraph
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, cg, eigsh
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import StandardScaler, normalize


RANDOM_STATE = 42


@dataclass
class Dataset:
    name: str
    x: np.ndarray
    y: np.ndarray


def load_dataset(path: str) -> Dataset:
    data = loadmat(path)
    x = np.asarray(data["fea"], dtype=np.float64)
    y = np.asarray(data["gnd"]).reshape(-1)
    x = StandardScaler().fit_transform(x)
    x = np.nan_to_num(x)
    return Dataset(os.path.splitext(os.path.basename(path))[0], x, y)


def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    true_labels, y_true_idx = np.unique(y_true, return_inverse=True)
    pred_labels, y_pred_idx = np.unique(y_pred, return_inverse=True)
    cost = np.zeros((len(pred_labels), len(true_labels)), dtype=np.int64)
    for pred, true in zip(y_pred_idx, y_true_idx):
        cost[pred, true] += 1
    row_ind, col_ind = linear_sum_assignment(cost.max() - cost)
    return float(cost[row_ind, col_ind].sum() / len(y_true))


def build_graph(x: np.ndarray, k: int):
    n_neighbors = min(k + 1, x.shape[0] - 1)
    graph = kneighbors_graph(x, n_neighbors=n_neighbors, mode="distance", include_self=False)
    sigma = np.median(graph.data) if graph.nnz else 1.0
    sigma = max(float(sigma), 1e-12)
    graph.data = np.exp(-(graph.data ** 2) / (2.0 * sigma ** 2))
    graph = 0.5 * (graph + graph.T)
    return graph


def spectral_embedding(graph, n_components: int) -> tuple[np.ndarray, object]:
    laplacian = csgraph.laplacian(graph, normed=False)
    n = graph.shape[0]
    n_components = min(n_components, n - 1)
    if n <= 800:
        dense_lap = laplacian.toarray()
        vals, vecs = np.linalg.eigh(dense_lap)
        emb = vecs[:, np.argsort(vals)[:n_components]]
    else:
        try:
            vals, vecs = eigsh(laplacian, k=n_components, which="SA", tol=1e-3, maxiter=8000, ncv=min(n - 1, max(2 * n_components + 1, 30)))
            emb = vecs[:, np.argsort(vals)]
        except ArpackNoConvergence as exc:
            if exc.eigenvectors is None or exc.eigenvectors.shape[1] < n_components:
                dense_lap = laplacian.toarray()
                vals, vecs = np.linalg.eigh(dense_lap)
                emb = vecs[:, np.argsort(vals)[:n_components]]
            else:
                emb = exc.eigenvectors[:, :n_components]
    return normalize(emb), laplacian


def mrrfs_select(
    x: np.ndarray,
    n_clusters: int,
    n_features: int,
    alpha: float = 0.1,
    beta: float = 1.0,
    k: int = 5,
    max_iter: int = 12,
    tol: float = 1e-4,
    max_candidates: int = 800,
) -> np.ndarray:
    n_original_features = x.shape[1]
    if n_original_features > max_candidates:
        candidates = variance_select(x, max_candidates)
        x_work = x[:, candidates]
    else:
        candidates = np.arange(n_original_features)
        x_work = x

    graph = build_graph(x, k)
    f, laplacian = spectral_embedding(graph, n_clusters)
    n_samples, n_total_features = x_work.shape
    n_features = min(n_features, n_total_features)

    row_weights = np.ones(n_total_features)
    w = np.zeros((n_total_features, n_clusters))
    xtf = x_work.T @ f

    def solve_for_w(weights: np.ndarray) -> np.ndarray:
        weights = np.maximum(weights, 1e-8)

        def matvec(v):
            xv = x_work @ v
            mxv = xv + alpha * (laplacian @ xv)
            return x_work.T @ mxv + beta * weights * v

        operator = LinearOperator((n_total_features, n_total_features), matvec=matvec, dtype=np.float64)
        cols = []
        for j in range(n_clusters):
            sol, info = cg(operator, xtf[:, j], rtol=1e-4, atol=1e-6, maxiter=400)
            if info != 0:
                sol = np.linalg.lstsq(
                    x_work.T @ x_work + beta * np.diag(weights) + 1e-6 * np.eye(n_total_features),
                    xtf[:, j],
                    rcond=None,
                )[0]
            cols.append(sol)
        return np.column_stack(cols)

    for _ in range(max_iter):
        old_w = w.copy()
        w = solve_for_w(row_weights)
        norms = np.linalg.norm(w, axis=1)
        row_weights = 0.5 / np.maximum(norms, 1e-8)
        denom = max(np.linalg.norm(old_w), 1e-8)
        if np.linalg.norm(w - old_w) / denom < tol:
            break

    scores = np.linalg.norm(w, axis=1)
    return candidates[np.argsort(scores)[::-1][:n_features]]


def variance_select(x: np.ndarray, n_features: int) -> np.ndarray:
    return np.argsort(np.var(x, axis=0))[::-1][:n_features]


def evaluate_features(x: np.ndarray, y: np.ndarray, indices: np.ndarray, repeats: int = 8) -> dict:
    x_sel = x[:, indices]
    n_clusters = len(np.unique(y))
    metrics = []
    for seed in range(repeats):
        labels = KMeans(n_clusters=n_clusters, n_init=10, random_state=RANDOM_STATE + seed).fit_predict(x_sel)
        metrics.append(
            (
                clustering_accuracy(y, labels),
                normalized_mutual_info_score(y, labels),
                adjusted_rand_score(y, labels),
            )
        )
    arr = np.asarray(metrics)
    return {
        "ACC": arr[:, 0].mean(),
        "ACC_std": arr[:, 0].std(),
        "NMI": arr[:, 1].mean(),
        "NMI_std": arr[:, 1].std(),
        "ARI": arr[:, 2].mean(),
        "ARI_std": arr[:, 2].std(),
    }


def run_experiment(dataset_dir: str, output_dir: str, n_features: int) -> pd.DataFrame:
    os.makedirs(output_dir, exist_ok=True)
    rows = []
    for filename in sorted(os.listdir(dataset_dir)):
        if not filename.lower().endswith(".mat"):
            continue
        ds = load_dataset(os.path.join(dataset_dir, filename))
        n_clusters = len(np.unique(ds.y))
        methods = {
            "All": np.arange(ds.x.shape[1]),
            "Variance": variance_select(ds.x, n_features),
            "MRRFS": mrrfs_select(ds.x, n_clusters=n_clusters, n_features=n_features),
        }
        for method, indices in methods.items():
            result = evaluate_features(ds.x, ds.y, indices)
            rows.append(
                {
                    "dataset": ds.name,
                    "samples": ds.x.shape[0],
                    "original_features": ds.x.shape[1],
                    "classes": n_clusters,
                    "method": method,
                    "selected_features": len(indices),
                    **result,
                }
            )
            print(f"{ds.name:8s} {method:8s} ACC={result['ACC']:.4f} NMI={result['NMI']:.4f} ARI={result['ARI']:.4f}", flush=True)

    df = pd.DataFrame(rows)
    csv_path = os.path.join(output_dir, "results.csv")
    df.to_csv(csv_path, index=False)
    plot_results(df, os.path.join(output_dir, "acc_summary.pdf"))
    return df


def plot_results(df: pd.DataFrame, path: str) -> None:
    pivot = df.pivot(index="dataset", columns="method", values="ACC")
    methods = ["All", "Variance", "MRRFS"]
    pivot = pivot[methods]
    ax = pivot.plot(kind="bar", figsize=(8.5, 4.5), width=0.78)
    ax.set_ylabel("Clustering ACC")
    ax.set_ylim(0, min(1.0, max(0.1, pivot.max().max() + 0.08)))
    ax.set_xlabel("")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=3)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="dataset")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--features", type=int, default=50)
    args = parser.parse_args()
    run_experiment(args.dataset_dir, args.output_dir, args.features)


if __name__ == "__main__":
    main()
