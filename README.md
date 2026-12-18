# Are You Still Banking With Us?

The Bank Product Recommendation System uses monthly Santander snapshots to help an analyst decide which customers to review for inactivity risk, what products to suggest, and how customer segments differ. The February 2016 website brings these outputs together in one customer profile.

| Demo module | Selected model | Output from the February 2016 snapshot |
| --- | --- | --- |
| Inactivity risk | LightGBM | Risk of becoming inactive by May 2016 for customers active in February |
| Product recommendation | R4, a blend of per-product LightGBM and NN Addition `(256,128)` | Up to seven eligible products ranked for March 2016 |
| Customer segmentation | C0 MiniBatch K-means with `behavior` weights and three clusters | Cluster assignment, profiles from the fit snapshot, and observed transitions |

[Final report](docs/report.pdf) · [Presentation slides](docs/slides.pptx) · [Mac demo walkthrough](docs/demo_mac.md)

## Run the demo on a Mac

Use the exported February serving bundle at `data/SantanderProductRecommendation/demo/2016-02/`. Copy it from the training server or build it using the [February runner](#build-the-february-serving-bundle). The bundle contains five Parquet tables and a `manifest.json` with model versions, target months, and row counts. FastAPI and DuckDB serve the data locally on CPU. The frontend uses React and TanStack Start.

Run these commands in separate terminals from the repository root. Use Python 3.13, Node.js, and Bun.

**Terminal 1 — API**

```bash
RUNTIME=data/SantanderProductRecommendation/demo/.mac-runtime
python3.13 -m venv "$RUNTIME/api-venv"
"$RUNTIME/api-venv/bin/python" -m pip install -r requirements-demo.txt
DEMO_BUNDLE_DIR=data/SantanderProductRecommendation/demo/2016-02 \
  "$RUNTIME/api-venv/bin/python" -m uvicorn src.demo.api:app \
  --host 127.0.0.1 --port 8000
```

**Terminal 2 — website**

```bash
cd src/ui
bun install --frozen-lockfile
NITRO_PRESET=node-server VITE_DEMO_API_URL=http://127.0.0.1:8000/api/v1 bun run build
NITRO_HOST=127.0.0.1 NITRO_PORT=5173 node .output/server/index.mjs
```

Open the [website](http://127.0.0.1:5173) or [Swagger API](http://127.0.0.1:8000/docs). Once the build is available, restart the web process with the final command in Terminal 2. The Mac walkthrough includes commands for stopping the background services used on the demo machine. [Mac demo walkthrough](docs/demo_mac.md)

1. In **Customer list**, set **Activity** to **Active**, enable **Priority only**, and open a customer profile. The priority flag selects the highest-risk 10% of the scored active cohort before any filters.
2. Open **View segment** to inspect cluster sizes, feature summaries, and observed cluster transitions. Customers without an inactivity score can still have recommendations and a cluster assignment.
3. To restrict the list, import a CSV with a `customer_id` header and choose **Use matching IDs**. Select rows and use **Export selected** to download the summary, recommendations, or both as a ZIP. **Export filtered** uses the full filtered set across pages.
4. Open **Model results** to see the serving model versions and the separate recommendation benchmark.

The exported bundle covers **920,904 customers** and **6,446,328 customer-product recommendations**. The February R4 run selected **epoch 9** and LightGBM weight **0.2**, reaching a pooled validation **MAP@7 of 0.026819**. The website workflow was verified on the Santander bundle, including profile lookup, segment navigation, CSV import, and ZIP export.

## Data and modeling pipeline

The labeled Kaggle file, `train_ver2.csv`, contains **13,647,309 customer-month snapshots** for **956,645 customers** across **17 months**, from January 2015 to May 2016. Each snapshot contains customer attributes, an activity flag, and 24 binary product-ownership indicators. [Kaggle dataset](https://www.kaggle.com/competitions/santander-product-recommendation/data) · [Data dictionary](docs/data_dictionary.md) · [EDA report](docs/santander_eda_report.md)

```mermaid
flowchart LR
    Raw["Santander CSV"] --> Clean["Clean monthly snapshots"]
    Clean --> History["Calendar-aligned history through month t"]
    Clean --> Labels["Observed t+1 and t+3 labels"]
    History --> Fit["Fit and select models on chronological splits"]
    Labels --> Fit
    Fit --> Risk["LightGBM inactivity risk"]
    Fit --> Rank["R4 product ranking"]
    Fit --> Segment["C0 behavior segmentation"]
    Risk --> Bundle["February Parquet bundle + manifest"]
    Rank --> Bundle
    Segment --> Bundle
    Bundle --> API["FastAPI + DuckDB"]
    API --> Web["TanStack Start website"]
```

Modeling tables retain `customer_id`, `as_of_month`, and `target_month`. Features include calendar lags, observed product additions and removals, ownership streaks, time since acquisition, and missing-lag indicators. Neural recommendation extends the lookback to six months. Imputation, categorical encoding, and scaling are fitted on training data.

For inactivity, the positive label is an observed change from active at `t` to inactive at `t+3`. For recommendation, an addition is an observed `0 → 1` ownership change at `t+1`. Only products with known non-ownership at `t` are eligible. Future records with missing outcomes are masked. The website joins the three outputs on customer ID and as-of month, while future labels stay in the offline evaluation data.

### Evaluation windows

The table lists input months. The outcome month follows the task horizon.

| Protocol | Train or fit input | Validation input | Test or scoring input | Outcome |
| --- | --- | --- | --- | --- |
| Inactivity benchmark | Jul–Aug 2015 | Nov 2015 | Feb 2016 | May 2016 |
| Recommendation benchmark | Jan–Dec 2015 | Jan–Mar 2016 | Apr 2016 | May 2016 |
| February R4 demo | Jan–Oct 2015 | Nov–Dec 2015 | Feb 2016 | Mar 2016 |
| Segmentation | Oct 2015 | Nov–Dec 2015 | Feb 2016 | Cluster quality on the snapshot |

The February R4 runner selects its checkpoint and blend using labels known through January 2016. The April recommendation benchmark selected epoch 6 and LightGBM weight 0.1 for R4. Both runs select the neural checkpoint and LightGBM weight by pooled validation MAP@7. [Recommendation windows](configs/recommendation_nn.yaml) · [RTX benchmark configuration](configs/recommendation_benchmark_rtx4000.yaml)

## Results

### Inactivity benchmark

| Model | Average precision ↑ | Recall at top 10% ↑ | Brier score ↓ |
| --- | ---: | ---: | ---: |
| Logistic regression | 0.09015 | 42.16% | 0.02724 |
| LightGBM | **0.13556** | **42.78%** | **0.02636** |

The test contains 388,860 customers with observed labels, including 11,165 who became inactive. At the same budget of 38,886 reviews, LightGBM captures 4,776 positives and logistic regression captures 4,707. The website calculates priority from the full scored active cohort.

### Recommendation benchmark for April → May 2016

| Model | Test MAP@7 ↑ | Test Recall@3 ↑ |
| --- | ---: | ---: |
| Popularity | 0.019116 | 77.00% |
| Per-product LightGBM | 0.026212 | 90.89% |
| NN Addition `(256,128)` | 0.026477 | 91.00% |
| R4 | **0.026590** | 91.90% |
| LightGBM + NN Presence `(512,512)` | 0.026497 | **92.40%** |

MAP@7 averages over customers with known states for all 24 products at both endpoints. Customers who added no products contribute zero to MAP@7. Recall@3 is measured among complete cases with at least one addition. R4 was selected for its validation MAP@7. In the feature ablation, using only current-month fields in its neural branch reduced test MAP@7 by 0.000838.

### Segmentation and graph results

C0 `behavior` reached a February silhouette of **0.1738** and a validation cross-seed adjusted Rand index of **0.9687**. C1, which clusters autoencoder embeddings, achieved the highest February silhouette in the common feature space (**0.3175**) and lower cross-seed agreement (**0.4325**).

The cluster-assisted ranking experiments use C0 `initial` for J0–J1 and C4 memberships for J2–J3. Both graph variants selected zero smoothing. Compared with R4, adding cluster rates changed test MAP@7 by less than 0.000025 and reduced Recall@3. The website uses the R4 ranking and displays C0 `behavior` as a separate output. [Full benchmark and ablation tables](docs/report.pdf)

## Reproduce the experiments

Run from the repository root in a Python environment with the training dependencies. Use a CUDA-enabled PyTorch build for the GPU stages. Keep the same shell variables across the commands and use a fresh run directory for newly generated artifacts.

```bash
python -m pip install -r requirements-next.txt
export PYTHON_BIN="$(command -v python)"
DATA_DIR="$PWD/data/SantanderProductRecommendation"
export DATASET_DIR="$DATA_DIR/runs/reproduction-01"
```

Place `train_ver2.csv` in `$DATA_DIR/raw/`. The [dataset EDA notebook](src/eda/santander_product_eda.ipynb) and [inactivity EDA notebook](src/eda/santander_churn_eda.ipynb) can be run separately. Update their `DATA_FILE` to include `raw/` when using this layout.

### 1. Prepare snapshots and fit CPU baselines

```bash
"$PYTHON_BIN" -m src.pre_processing.preprocess \
  --input "$DATA_DIR/raw/train_ver2.csv" --output-dir "$DATASET_DIR/preprocessed"

"$PYTHON_BIN" -m src.feature_engineering.build_training \
  --input-dir "$DATASET_DIR/preprocessed" --output-dir "$DATASET_DIR/training"

"$PYTHON_BIN" -m src.baselines.run \
  --preprocessed-dir "$DATASET_DIR/preprocessed" \
  --training-dir "$DATASET_DIR/training" \
  --output-dir "$DATASET_DIR/baselines/module"
```

LightGBM product training uses disk-backed feature matrices. Set `--scratch-dir` to a volume with enough space if needed. When using a separate GPU host, copy the run's `preprocessed/`, `training/`, and `baselines/module/` directories there before the next steps.

### 2. Run the recommendation benchmark

```bash
bash scripts/run_recommendation_benchmark.sh --device cuda \
  --preprocessed-dir "$DATASET_DIR/preprocessed" \
  --training-dir "$DATASET_DIR/training" \
  --baseline-dir "$DATASET_DIR/baselines/module" \
  --output-dir "$DATASET_DIR/experiments/recommendation/module-benchmark"
```

The runner trains Presence and Addition with both hidden-width configurations, reuses the archived baseline rankings, and saves `benchmark_comparison.csv`, per-model `best.pt` checkpoints, and the validation-selected blend weights. Append `--resume` to resume an interrupted run with the same settings.

### 3. Run segmentation and ablations

```bash
"$PYTHON_BIN" -m src.segmentation.kmeans train \
  --training-dir "$DATASET_DIR/training" --weight-scheme initial \
  --output-dir "$DATASET_DIR/experiments/segmentation/initial"

"$PYTHON_BIN" -m src.segmentation.kmeans evaluate \
  --artifact "$DATASET_DIR/experiments/segmentation/initial/kmeans.joblib" \
  --history-dir "$DATASET_DIR/training/history" --month 2016-02 \
  --output "$DATASET_DIR/experiments/segmentation/initial/test_metrics.csv"

bash scripts/run_table5_ablations.sh all
MODEL_DEVICE=cuda bash scripts/run_graph_roadmap.sh all
```

The ablation runner fits the equal and behavior C0 variants and tests neural input groups with R4. The graph runner fits the masked autoencoder (C1), fixed-edge graph encoder (C3), and graph attention model (C4), then tests centroid-affinity smoothing (C2) and cluster-rate variants (J0–J3). Use `segmentation` or `features` with the ablation script, and `segmentation` or `ranking` with the graph script, to run one stage. [Segmentation configuration](configs/segmentation_graph.yaml) · [Graph configuration](configs/segmentation_extended.yaml)

### Build the February serving bundle

```bash
"$PYTHON_BIN" -m pip install -r requirements-demo.txt
MODEL_DEVICE=cuda bash scripts/run_demo_feb.sh all
```

The runner reuses the February inactivity scores from `baselines/module/` and C0 `behavior` assignments. It fits the February R4 branches, scores the February snapshot, and writes the rankings to `experiments/recommendation/demo-feb/rankings/`. Use `train` to run R4 alone, or `bundle` to package existing rankings. Use an empty new output path for `DEMO_BUNDLE_DIR` when rebuilding an existing bundle. If a checkout contains only the tracked `.gitkeep` directories, use fresh paths for `DEMO_RUN_DIR` and `DEMO_BUNDLE_DIR` when running on the default dataset layout.

Copy the resulting `$DATASET_DIR/demo/2016-02/` to the demo Mac, or start the API with `DEMO_BUNDLE_DIR` set to the exported bundle's path. The bundle contains `customers.parquet`, `recommendations.parquet`, `history.parquet`, `cluster_profiles.parquet`, `cluster_transitions.parquet`, and `manifest.json`.

## Repository map

| Path | Purpose |
| --- | --- |
| `src/eda/`, `src/pre_processing/`, `src/feature_engineering/` | EDA notebooks, cleaning, labels, and monthly history |
| `src/baselines/`, `src/recommendation/`, `src/segmentation/` | Training, point-in-time evaluation, and ablations |
| `src/demo/`, `src/ui/` | February runner, bundle builder, read-only API, and website |
| `configs/`, `scripts/`, `tests/` | Experiment settings, command wrappers, and automated checks |
| `docs/` | Final report, slides, data notes, and demo walkthrough |

Datasets, model weights, and generated Parquet files stay local under `data/`. Git tracks the directory placeholders and documentation.

## Checks

The Python suite uses small synthetic fixtures for chronological joins, masks, metrics, API responses, and CSV import/export. The UI suite covers routing and frontend utilities.

```bash
python -m pip install -r requirements-next.txt -r requirements-demo.txt httpx
python -m unittest discover -s tests
(cd src/ui && bun install --frozen-lockfile && bun run test)
```
