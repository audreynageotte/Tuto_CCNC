# Hands-on: GNNs for Root Cause Analysis (CausalRCA / DAG-GNN)

This hands-on notebook accompanies the **IEEE CCNC** tutorial section on **Graph Neural Networks (GNNs) for Root Cause Analysis (RCA)**. It adapts the **CausalRCA** methodology (inspired by [AXinx/CausalRCA_code](https://github.com/AXinx/CausalRCA_code) and DAG-GNN) on the **SOFI** dataset, with guided intermediate inspection steps.

## What the Notebook Covers

* **Dataset Exploration (`SOFI_CoreSwitch-I.csv`)**
  * Counts normal vs. faulty timestamps and contiguous fault episodes
  * Inspects KPI value ranges (`min`, `max`, `mean`, `std`, missing/non-numeric entries) to motivate normalization
  * Drops metadata/label columns (`timestamp`, `range`, `class`) and exports `SOFI_CoreSwitch-I_processed.csv`
* **Initial Graph Structure via Pearson Correlation**
  * Converts non-numeric entries (such as `'NE'`) to numeric values and removes zero-variance columns
  * Compares the dense Pearson correlation matrix against a sparsified adjacency matrix (`|r| >= threshold`, zero diagonal) and visualizes both heatmaps
* **Node Features & Learned Latent Representations**
  * Normalizes KPI time series (Z-score) and formats input node features `X_data` with shape `(N, D, 1)`
  * Uses the sparsified Pearson matrix as initial adjacency (`adj_init`) for the causal GNN / DAG-GNN encoder-decoder
  * Inspects learned node latent features (`Z`) before and after training, including per-node shifts and a heatmap across latent dimensions
* **DAG Optimization & Root Cause Ranking**
  * Optimizes structural parameters under an acyclicity penalty $h(A) = \operatorname{tr}(\exp(A \circ A)) - D \to 0$ using an augmented Lagrangian scheme
  * Thresholds the learned directed graph, saves `sofi_causalrca_graph.png`, computes **PageRank** on $|A^T|$ to rank root-cause KPIs, and exports `causalrca_sofi_results.json`

## Expected Inputs & Generated Outputs

* **Expected input:** `SOFI_CoreSwitch-I.csv` (*Symptom-Fault relationship for IP-Network*, Vargas-Arcila et al., *Computer Networks*, 2022). Update `TUTORIAL_DIR` in Step 2 to match your local path.
* **Generated files:**
  * `SOFI_CoreSwitch-I_processed.csv`
  * `sofi_causalrca_graph.png`
  * `causalrca_sofi_results.json`

## Environment & Usage

1. Open the notebook in VS Code or Jupyter and select a **Python 3.12** kernel with `numpy`, `pandas`, `scipy`, `networkx`, `matplotlib`, `seaborn`, and `torch` installed (e.g., via `%pip install seaborn` in a cell if needed, followed by a kernel restart).
2. Run the cells sequentially from top to bottom. Complete the blank cells.
3. For live interactive runs during the tutorial, keep `K_MAX_ITER` and `EPOCHS_PER_STEP` moderate so training completes quickly on CPU, then increase them for fuller convergence experiments.
