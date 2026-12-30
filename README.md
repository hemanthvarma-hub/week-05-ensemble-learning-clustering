# Week 05 Practical Assignment — Ensemble Learning and Clustering

## Project contents
- `main.py` — complete reproducible implementation.
- `outputs/` — generated datasets and plots after running the code.
- `reports/classification_metrics.csv` — Decision Tree, Random Forest, AdaBoost and Gradient Boosting comparison using 5-fold stratified cross-validation on Iris.
- `reports/clustering_report.csv` — K-means and DBSCAN comparison on 30 synthetic visits/spending points.
- `reports/shopping_clustering_comparison.csv` — K-means, hierarchical clustering and DBSCAN comparison on a separate two-feature shopping dataset.
- `reports/clustering_observations.txt` — brief clustering observations.
- `walkthrough_reproduction/` — location reserved for the exact Sheet 3 walkthrough reproduction.

## Requirements
Python 3.9 or later is recommended.

Install dependencies:
```bash
pip install -r requirements.txt
```

## Run
From this folder:
```bash
python main.py
```

The script uses `random_state=42` (and a NumPy generator seed of 42) so the synthetic examples and model comparisons are reproducible.

## Data provenance
The 30-point visits/spending dataset and the separate shopping dataset are synthetic examples generated in the code with `make_blobs` and NumPy. The classification experiment uses the built-in Iris dataset from scikit-learn. No real customer data is used.

## Key observations
1. K-means requires the number of clusters (`k`) in advance and assigns every point to a cluster.
2. DBSCAN groups dense neighborhoods using `eps` and `min_samples`; it can mark isolated points as noise (`-1`).
3. Cluster numbers are arbitrary identifiers. A permutation of cluster IDs does not change the underlying grouping.
4. PCA transforms centered/scaled features into orthogonal principal-component directions for a lower-dimensional representation.
5. Bagging-based Random Forest combines trees trained on bootstrap samples and random feature candidates. Boosting methods build learners sequentially.

## Reports and interpretation
- Use `classification_metrics.csv` for the model comparison. These are mean 5-fold cross-validation metrics.
- The text file `iris_best_model_training_report.txt` is a descriptive report from fitting the selected model on all Iris observations; it is not a held-out test result.
- Silhouette scores are included only where the calculation is valid. A blank score means it could not be calculated for that label configuration.

## Sheet 3 walkthrough requirement
The visible assignment instructions say to reproduce the Sheet 3 walkthrough with its supplied inputs. Those exact inputs/code were not included in the screenshots available for this project. Place the supplied Sheet 3 code/data in `walkthrough_reproduction/` and reproduce it there without changing its inputs. Do not claim that this part is complete until the actual Sheet 3 material has been added and run.

## Suggested GitHub structure
Keep this folder as `week-05/` in your repository. Commit the source, README, reports and generated plots.
