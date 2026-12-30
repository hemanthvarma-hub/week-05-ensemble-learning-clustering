"""
Week 05 Practical Assignment: Ensemble Learning and Clustering
Run: python main.py
Outputs are saved under outputs/ and reports/.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris, make_blobs
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, silhouette_score
)

SEED = 42
OUT = "outputs"
REP = "reports"
os.makedirs(OUT, exist_ok=True)
os.makedirs(REP, exist_ok=True)

def save_plot(filename):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, filename), dpi=160, bbox_inches="tight")
    plt.close()

def clustering_visits_spending():
    # 30 reproducible synthetic customer observations: visits and spending.
    X, _ = make_blobs(
        n_samples=30, centers=3, n_features=2,
        cluster_std=0.75, random_state=SEED,
        center_box=(1, 10)
    )
    X[:, 0] = np.clip(X[:, 0] * 1.8 + 5, 1, None)  # visits-like scale
    X[:, 1] = np.clip(X[:, 1] * 120 + 500, 1, None)  # spending-like scale
    df = pd.DataFrame(X, columns=["visits", "spending"])
    df.to_csv(os.path.join(OUT, "visits_spending_30_points.csv"), index=False)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df)
    km = KMeans(n_clusters=3, random_state=SEED, n_init=10)
    km_labels = km.fit_predict(X_scaled)
    db = DBSCAN(eps=0.55, min_samples=3)
    db_labels = db.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=SEED)
    pca_xy = pca.fit_transform(X_scaled)

    fig, ax = plt.subplots(figsize=(7, 5))
    scatter = ax.scatter(pca_xy[:, 0], pca_xy[:, 1], c=km_labels, cmap="viridis", s=65)
    ax.set_title("K-means clusters shown in PCA coordinates")
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    fig.colorbar(scatter, ax=ax, label="K-means cluster")
    save_plot("01_kmeans_pca.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    scatter = ax.scatter(pca_xy[:, 0], pca_xy[:, 1], c=db_labels, cmap="tab10", s=65)
    ax.set_title("DBSCAN clusters/noise shown in PCA coordinates")
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    fig.colorbar(scatter, ax=ax, label="DBSCAN label (-1 = noise)")
    save_plot("02_dbscan_pca.png")

    rows = []
    for name, labels in [("K-means", km_labels), ("DBSCAN", db_labels)]:
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = int(np.sum(labels == -1))
        sil = None
        non_noise = labels != -1
        if n_clusters >= 2 and np.sum(non_noise) > n_clusters:
            try:
                sil = float(silhouette_score(X_scaled[non_noise], labels[non_noise]))
            except ValueError:
                pass
        rows.append({
            "method": name, "clusters_found": n_clusters,
            "noise_points": n_noise, "silhouette_score": sil
        })
    pd.DataFrame(rows).to_csv(os.path.join(REP, "clustering_report.csv"), index=False)

    with open(os.path.join(REP, "clustering_observations.txt"), "w", encoding="utf-8") as f:
        f.write("CLUSTERING OBSERVATIONS\n")
        f.write("=======================\n")
        f.write(f"K-means used k=3 and assigned all {len(df)} observations to a cluster.\\n")
        f.write(f"DBSCAN used eps=0.55 and min_samples=3; it identified {int(np.sum(db_labels == -1))} noise point(s).\\n")
        f.write("PCA coordinates provide a two-dimensional representation for plotting.\\n")
        f.write("Cluster IDs are arbitrary labels; swapping IDs does not change group membership.\\n")
        f.write("The dataset is synthetic and does not represent real customers.\\n")

def iris_ensemble_comparison():
    iris = load_iris()
    X, y = iris.data, iris.target
    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=SEED, max_depth=4),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "AdaBoost": AdaBoostClassifier(n_estimators=80, random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=SEED)
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {"accuracy": "accuracy", "precision_macro": "precision_macro",
               "recall_macro": "recall_macro", "f1_macro": "f1_macro"}
    result_rows = []
    for name, model in models.items():
        scores = cross_validate(model, X, y, cv=cv, scoring=scoring)
        result_rows.append({
            "model": name,
            "accuracy_mean": scores["test_accuracy"].mean(),
            "precision_macro_mean": scores["test_precision_macro"].mean(),
            "recall_macro_mean": scores["test_recall_macro"].mean(),
            "f1_macro_mean": scores["test_f1_macro"].mean()
        })
    results = pd.DataFrame(result_rows)
    results.to_csv(os.path.join(REP, "classification_metrics.csv"), index=False)

    ax = results.set_index("model")["accuracy_mean"].plot(kind="bar", figsize=(8, 5), ylim=(0, 1))
    ax.set_title("Iris: 5-fold cross-validation accuracy")
    ax.set_ylabel("Mean accuracy")
    ax.set_xlabel("Model")
    plt.xticks(rotation=20, ha="right")
    save_plot("03_iris_model_accuracy.png")

    # Fit the best mean-accuracy model on all Iris data for a readable training-set report.
    best_name = results.sort_values("accuracy_mean", ascending=False).iloc[0]["model"]
    best_model = models[best_name]
    best_model.fit(X, y)
    pred = best_model.predict(X)
    with open(os.path.join(REP, "iris_best_model_training_report.txt"), "w", encoding="utf-8") as f:
        f.write(f"Best mean CV accuracy model: {best_name}\\n")
        f.write("Note: the following classification report is on the full training dataset,\\n")
        f.write("so use the cross-validation metrics in classification_metrics.csv for model comparison.\\n\\n")
        f.write(classification_report(y, pred, target_names=iris.target_names))

def shopping_clustering():
    # Separate two-feature shopping example: annual income and spending score.
    rng = np.random.default_rng(SEED)
    centers = np.array([[25, 25], [50, 75], [80, 30]])
    labels_true = rng.integers(0, 3, size=60)
    shopping = centers[labels_true] + rng.normal(0, 7, size=(60, 2))
    shop_df = pd.DataFrame(shopping, columns=["annual_income_index", "spending_score"])
    shop_df.to_csv(os.path.join(OUT, "shopping_two_feature_dataset.csv"), index=False)

    Xs = StandardScaler().fit_transform(shop_df)
    methods = {
        "K-means": KMeans(n_clusters=3, random_state=SEED, n_init=10).fit_predict(Xs),
        "Hierarchical": AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(Xs),
        "DBSCAN": DBSCAN(eps=0.45, min_samples=4).fit_predict(Xs)
    }
    pca_xy = PCA(n_components=2, random_state=SEED).fit_transform(Xs)
    for i, (name, labs) in enumerate(methods.items(), start=4):
        fig, ax = plt.subplots(figsize=(7, 5))
        sc = ax.scatter(pca_xy[:, 0], pca_xy[:, 1], c=labs, cmap="tab10", s=55)
        ax.set_title(f"Shopping groups: {name} (PCA view)")
        ax.set_xlabel("Principal Component 1")
        ax.set_ylabel("Principal Component 2")
        fig.colorbar(sc, ax=ax, label="Cluster label (-1 = noise)")
        save_plot(f"{i:02d}_{name.lower()}_shopping_pca.png")

    rows = []
    for name, labs in methods.items():
        k = len(set(labs)) - (1 if -1 in labs else 0)
        noise = int(np.sum(labs == -1))
        score = None
        mask = labs != -1
        if k >= 2 and mask.sum() > k:
            try:
                score = float(silhouette_score(Xs[mask], labs[mask]))
            except ValueError:
                pass
        rows.append({"method": name, "clusters_found": k, "noise_points": noise,
                     "silhouette_score": score})
    pd.DataFrame(rows).to_csv(os.path.join(REP, "shopping_clustering_comparison.csv"), index=False)

def main():
    clustering_visits_spending()
    iris_ensemble_comparison()
    shopping_clustering()
    print("Week 05 practical completed. Check outputs/ and reports/.")

if __name__ == "__main__":
    main()
