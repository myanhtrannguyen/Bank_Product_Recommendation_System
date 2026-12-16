# Bank Product Recommendation System

**Will They Stay, and What Comes Next?**

This project uses monthly Santander customer snapshots to estimate the risk of becoming inactive, rank products a customer could add, and explore customer segments. All three tasks use data available at the forecast month. Evaluation follows calendar time and uses the same customer cohort for models compared on a given task.

| Task | Population and outcome | Implemented models |
| --- | --- | --- |
| Inactivity risk | Customers active in month `t`. The target is inactivity in month `t+3`. | Logistic Regression and binary LightGBM |
| Product recommendation | Products with observed non-ownership in month `t`. An addition is an observed `0 → 1` change in month `t+1`. | Popularity, per-product LightGBM, NN Presence, NN Addition, and GBM–NN score blending |
| Customer segmentation | Customers with a snapshot at the fit month, including active and inactive customers. | MiniBatchKMeans, a fixed centroid-affinity graph, and observed cluster transitions |

## Pipeline

```mermaid
flowchart TD
    Raw["Labeled Santander CSV"] --> EDA["EDA notebooks and data audits"]
    Raw --> Prep["Clean customer-month snapshots"]
    Prep --> Labels["Calendar-aligned t+1 and t+3 labels"]
    Prep --> History["As-of customer history"]
    Labels --> Training["Time-split training partitions"]
    History --> Training
    Training --> Churn["Churn baselines and calibration"]
    Training --> Rec["Popularity and per-product LightGBM"]
    Prep --> NNData["Extended history and masked NN targets"]
    NNData --> NN["NN Presence and NN Addition"]
    Rec --> GBM["Full GBM product scores"]
    GBM --> Blend["Validation-selected GBM and NN ensemble"]
    NN --> Blend
    History --> Seg["MiniBatchKMeans on the fit snapshot"]
    Seg --> Graph["Cluster profiles, fixed affinity, and observed transitions"]
```

Clean snapshots use the customer ID and calendar month as their key. Modeling tables use `customer_id`, `as_of_month`, and `target_month` for alignment. Feature lists are stored separately in the fitted preprocessing artifacts. Imputation, category encoding, and any scaling parameters are fit on the applicable training rows.

A missing future record or an unknown future status leaves the corresponding outcome unlabeled. Recommendation uses separate masks for eligible products and observed labels. Products with a known current status of `0` can be recommended. The NN branch retains both the next-month ownership target and the masked next-month addition target.

## Repository layout

```text
.
├── configs/
│   ├── recommendation_nn.yaml
│   └── segmentation_graph.yaml
├── docs/
│   ├── data_dictionary.md
│   ├── santander_eda_report.md
│   └── plan_nn_ensemble_graph_clustering.md
├── src/
│   ├── eda/                   Dataset and inactivity exploration
│   ├── pre_processing/        Cleaning, label construction, and preprocessing
│   ├── feature_engineering/   As-of history and supervised partitions
│   ├── baselines/             Churn and recommendation models and metrics
│   ├── recommendation/        Extended history, neural ranking, and blending
│   └── segmentation/         K-means, cluster profiles, and fixed graph
├── tests/                     Synthetic checks for masks, metrics, and alignment
├── requirement.txt            Dependencies for preprocessing and baselines
└── requirements-next.txt      Additional dependencies for NN and segmentation
```

See the [data dictionary](docs/data_dictionary.md), [EDA report](docs/santander_eda_report.md), and [experiment plan](docs/plan_nn_ensemble_graph_clustering.md).

## Dataset and evaluation windows

The labeled file contains 13,647,309 monthly snapshots for 956,645 customers across 17 months, from January 2015 through May 2016. Each snapshot includes customer fields and 24 binary product indicators. [EDA report](docs/santander_eda_report.md)

The table uses **input months**. A label becomes available in the corresponding input month plus the task horizon.

| Protocol | Train | Validation | Test input | Test outcome |
| --- | --- | --- | --- | --- |
| Churn | Jul–Aug 2015 | Nov 2015 | Feb 2016 | May 2016 |
| Recommendation benchmark | Jan–Dec 2015 | Jan–Mar 2016 | Apr 2016 | May 2016 |
| Recommendation in the February baseline run | Jan–Dec 2015 | Jan 2016 | Feb 2016 | Mar 2016 |
| Recommendation NN demo | Jan–Oct 2015 | Nov–Dec 2015 | Feb 2016 | Mar 2016 |
| Segmentation | Oct 2015 | Nov–Dec 2015 | Feb 2016 | Snapshot-based evaluation |

The February baseline run selects its recommendation configuration using labels known by February 2016. The NN demo uses an earlier recommendation train and validation schedule. Ensemble inputs must share the same split and product order. The ensemble example below uses the benchmark protocol.

## Setup

Run the commands from the repository root in the same shell. Use a clean Python environment. Python 3.12 is the suggested starting point.

```bash
conda create -n santander python=3.12 pip
conda activate santander
python -m pip install -r requirement.txt
```

For neural recommendation, segmentation, and the synthetic tests, install the extended dependencies.

```bash
python -m pip install -r requirements-next.txt
```

Installation help for the native LightGBM library is available in the [LightGBM installation guide](https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html).

Download and extract the labeled `train_ver2.csv` and place it at `data/SantanderProductRecommendation/raw/train_ver2.csv`. The Git ignore rules keep datasets and generated artifacts local while allowing `.gitkeep` files. [Kaggle dataset](https://www.kaggle.com/competitions/santander-product-recommendation/data)

Choose a fresh run directory. The builders publish to new output paths, so this layout also works when scaffold directories already contain `.gitkeep` files.

```bash
DATA=data/SantanderProductRecommendation
CSV="$DATA/raw/train_ver2.csv"
RUN="$DATA/runs/benchmark-01"
PREP="$RUN/preprocessed"
TRAIN="$RUN/training"
BASE="$RUN/baselines"
REC="$RUN/recommendation"
SEG="$RUN/segmentation"
```

## Run the project

### 1. Explore and preprocess the labeled data

Open the [product EDA notebook](src/eda/santander_product_eda.ipynb) and [three-month churn EDA notebook](src/eda/santander_churn_eda.ipynb) in Jupyter or your IDE. For the layout above, update `DATA_FILE` in each notebook’s first cell to include `raw/`. The notebooks resolve the path relative to the project directory.

Then build the clean snapshots, label tables, and train-only preprocessing artifacts.

```bash
python -m src.pre_processing.preprocess \
  --input "$CSV" \
  --output-dir "$PREP"
```

### 2. Build monthly history and supervised tables

```bash
python -m src.feature_engineering.build_training \
  --input-dir "$PREP" \
  --output-dir "$TRAIN"
```

This stage writes historical features and separate `train/`, `valid/`, and `test/` Parquet partitions for churn and recommendation. History uses exact calendar lags, observed additions and removals, ownership streaks, and recency since the last observed addition. The NN preparation step extends this history to a six-month lag and change window. If an earlier date is unobserved, its lag stays missing until the model preprocessor handles it.

The `pipeline_2016_02/manifest.json` under `$TRAIN` records the frozen February scoring protocol and where to find the later outcomes for retrospective evaluation.

### 3. Train and evaluate baselines

```bash
python -m src.baselines.run \
  --preprocessed-dir "$PREP" \
  --training-dir "$TRAIN" \
  --output-dir "$BASE"
```

For a smaller first run, add `--models popularity` and choose a separate output directory. The full recommendation run uses disk-backed matrices. Use `--scratch-dir` to point them to a location with sufficient free space.

To run the February protocol with the same preprocessed data and training partitions, use a separate output directory.

```bash
python -m src.baselines.run \
  --preprocessed-dir "$PREP" \
  --training-dir "$TRAIN" \
  --mode pipeline-feb \
  --output-dir "$RUN/baselines-pipeline-feb"
```

### 4. Train NN Presence and NN Addition

Install `requirements-next.txt` before this section. Presence learns next-month ownership wherever the future status is known. Addition learns on products that the customer is known to lack at the input month and that have an observed next-month status. The two models share a feature schema and a candidate policy.

```bash
python -m src.recommendation.prepare \
  --run benchmark \
  --preprocessed-dir "$PREP" \
  --output-dir "$REC/prepared"

for TARGET in presence addition; do
  python -m src.recommendation.train_nn train \
    --prepared "$REC/prepared" \
    --target "$TARGET" \
    --output-dir "$REC/$TARGET"

  for SPLIT in valid test; do
    python -m src.recommendation.train_nn predict \
      --prepared "$REC/prepared" \
      --run-dir "$REC/$TARGET" \
      --split "$SPLIT" \
      --output-dir "$REC/$TARGET-$SPLIT"
  done

  python -m src.recommendation.train_nn evaluate \
    --prepared "$REC/prepared" \
    --predictions "$REC/$TARGET-test" \
    --split test \
    --output-dir "$REC/$TARGET-test-metrics"
done
```

Use `--batch-size` to adjust memory use during training and `--resume` with the original training arguments to continue from a checkpoint. To prepare the February NN demo, use `--run demo-feb` and a distinct prepared output directory. Both schedules are in the [NN configuration](configs/recommendation_nn.yaml).

### 5. Blend GBM and NN scores

This step uses the completed benchmark LightGBM artifacts from step 3 and NN predictions from step 4. This example blends GBM with Presence. Set `TARGET=addition` to use the Addition scores with separate blend outputs.

```bash
TARGET=presence

for SPLIT in valid test; do
  python -m src.recommendation.export_gbm \
    --prepared "$REC/prepared" \
    --training-dir "$TRAIN" \
    --baseline-dir "$BASE" \
    --split "$SPLIT" \
    --output-dir "$REC/gbm-$SPLIT"
done

python -m src.recommendation.ensemble fit \
  --prepared "$REC/prepared" \
  --gbm "$REC/gbm-valid" \
  --nn "$REC/$TARGET-valid" \
  --output-dir "$REC/blend-$TARGET"

python -m src.recommendation.ensemble predict \
  --prepared "$REC/prepared" \
  --gbm "$REC/gbm-test" \
  --nn "$REC/$TARGET-test" \
  --blend "$REC/blend-$TARGET/blend.json" \
  --split test \
  --output-dir "$REC/blend-$TARGET-test"

python -m src.recommendation.train_nn evaluate \
  --prepared "$REC/prepared" \
  --predictions "$REC/blend-$TARGET-test" \
  --split test \
  --output-dir "$REC/blend-$TARGET-test-metrics"
```

The blend selects a single weight on validation MAP@7 and freezes it for test. Score artifacts record the customer and product keys, model version, and candidate mask. Rankings return up to seven eligible products per customer.

#### Run the complete recommendation benchmark on CUDA

Copy the clean monthly snapshots and preprocessing manifest, the training history, and the completed `module` baseline directory to the server. A CUDA-enabled PyTorch build must support the server GPU. For an RTX PRO 4000 Blackwell server, use a PyTorch wheel built with CUDA 12.8 or newer and a compatible driver. [PyTorch Blackwell support](https://pytorch.org/blog/pytorch-2.7/)

```bash
bash scripts/run_recommendation_benchmark.sh \
  --preprocessed-dir "$PREP" \
  --training-dir "$TRAIN" \
  --baseline-dir "$BASE" \
  --output-dir "$RUN/module-gpu-benchmark"
```

The runner reuses the saved Popularity and GBM rankings and fits both Presence and Addition for the 512×512 and 256×128 MLPs. It checks customer keys, raw ownership, candidate masks, and cohort counts against the saved module baseline. Every NN saves its highest pooled validation MAP@7 checkpoint to `nn/<experiment>/best.pt`. Validation selects the blend weights before the April 2016 input and May 2016 outcome are evaluated.

See [the RTX 4000 benchmark configuration](configs/recommendation_benchmark_rtx4000.yaml) for batch sizes, architectures, and the early-stopping patience. CUDA training uses BF16 when supported and FP16 otherwise. Ranking inference uses FP32. Use `--resume` with the same run directory and configuration to continue an interrupted run.

The main comparison is `benchmark_comparison.csv`. The `validation/` and `test/` folders contain detailed metrics, with the frozen blend weights in `validation/selection.json`. The runner records any differences between rankings replayed from GBM weights on the server and the archived rankings used as the reference.

### 6. Fit customer segments and generate the fixed graph

This stage uses the monthly history from step 2 and can run independently of baseline or NN training.

```bash
python -m src.segmentation.kmeans train \
  --training-dir "$TRAIN" \
  --output-dir "$SEG"

python -m src.segmentation.kmeans evaluate \
  --artifact "$SEG/kmeans.joblib" \
  --history-dir "$TRAIN/history" \
  --month 2016-02 \
  --output "$SEG/test_metrics.csv"
```

MiniBatchKMeans fits on October 2015. November and December inform configuration selection. The frozen model assigns clusters to later snapshots. The fixed graph represents similarity between cluster centroids. The directed transition table counts the same customers across consecutive months. [Segmentation configuration](configs/segmentation_graph.yaml)

### 7. Train deep segmentation and benchmark cluster-assisted ranking

The runner uses the standard dataset paths and the saved CUDA module benchmark. Set `PYTHON_BIN` to the interpreter in the server environment when needed.

```bash
bash scripts/run_graph_roadmap.sh
```

Use `segmentation` to fit C1, C3, and C4 in isolation, or `ranking` to evaluate C2 and J0–J3 from saved artifacts. The ranking stage reuses the C0 model or fits it if its artifact is missing. The runner also accepts the `TRAINING_DIR`, `PREPROCESSED_DIR`, `BASELINE_DIR`, `BENCHMARK_DIR`, `PREPARED_DIR`, `C0_DIR`, `DEEP_SEGMENTATION_DIR`, and `CLUSTER_RANKING_DIR` environment variables for existing runs with custom paths.

C1 fits a masked autoencoder and applies MiniBatchKMeans in the latent space. C3 and C4 use the same representative nodes, kNN graph, and clustering objective within each seed. C3 uses fixed edge weights. C4 learns graph attention with the initial edge weights as a prior. Each family selects a configuration by validation silhouette in the shared unweighted feature space. Completed seed trials are reused when restarting the same run. The configuration and training settings are in [segmentation_extended.yaml](configs/segmentation_extended.yaml).

The ranking stage holds the selected R4 model and its blend weight fixed. It estimates cluster acquisition rates on October–December 2015 inputs with outcomes known by the first recommendation validation month. The rate denominator is known, eligible customer-product pairs. C0 uses hard assignments and C4 uses soft memberships. The rates enter the final blend after fitting the ranker, so the experiment uses no cluster-rate features in ranker training. Validation MAP@7 selects the shrinkage, smoothing, and blend settings, including the option to retain R4. The selected settings are evaluated on the April–May 2016 window.

- `experiments/segmentation/deep/` contains the C1, C3, and C4 artifacts, validation metrics by seed, seed agreement, and `segmentation_comparison.csv`.
- `experiments/recommendation/cluster-assisted/` contains train pair counts, rate estimates, the validation grid, and `cluster_assisted_comparison.csv`. The `graph_effect_at_fixed_weights.csv` report compares each selected graph blend with its unsmoothed counterpart at the same shrinkage and blend weight.

## February 2016 website demo

The website uses the February 2016 snapshot. The LightGBM inactivity model scores active customers for May 2016. R4 recommends up to seven eligible products for March 2016. C0 uses the frozen MiniBatch K-means `behavior` configuration. The priority flag selects the top 10% of the full scored cohort before any website filters.

### Train R4 and build the serving package

Keep the existing `preprocessed/` and `training/` directories on the server. Copy the archived inactivity files under `baselines/module/` and the C0 files under `experiments/segmentation/behavior/` to the corresponding paths on the server. The runner checks for the required files before starting a full run.

```bash
PYTHON_BIN="$HOME/.venvs/santander-gpu/bin/python"
"$PYTHON_BIN" -m pip install -r requirements-demo.txt
PYTHON_BIN="$PYTHON_BIN" MODEL_DEVICE=cuda bash scripts/run_demo_feb.sh all
```

R4 fits the product LightGBM models on CPU and the Addition `(256,128)` network on CUDA. Both use January–October 2015 as input training months and November–December 2015 as input validation months. The NN keeps the checkpoint with the highest pooled validation MAP@7 and stops after three epochs without improvement. R4 selects the LightGBM weight `alpha` on the same validation months. February scoring uses only the February inputs and their history. The NN preparation for this runner stops reading outcome snapshots in January 2016.

Use `bash scripts/run_demo_feb.sh train` for recommendation training only, or `bash scripts/run_demo_feb.sh bundle` if the February rankings already exist. Pass the same `PYTHON_BIN` when using the server environment. A repeated `train` reuses completed stages and resumes the NN checkpoint. Use `SCRATCH_DIR` for temporary LightGBM matrices if the training disk needs more space. Set `DATASET_DIR`, `BASELINE_DIR`, or `C0_DIR` when artifacts are stored elsewhere. To rebuild a published serving package, set `DEMO_BUNDLE_DIR` to a new directory.

If the archived inactivity or segmentation outputs are unavailable, recreate only the missing artifact in a fresh directory. These commands use the default dataset paths.

```bash
DATA=data/SantanderProductRecommendation
export BASELINE_DIR="$DATA/baselines/demo-churn"
"$PYTHON_BIN" -m src.baselines.run --models lightgbm_churn --output-dir "$BASELINE_DIR"

export C0_DIR="$DATA/experiments/segmentation/demo-behavior"
"$PYTHON_BIN" -m src.segmentation.kmeans train --weight-scheme behavior --output-dir "$C0_DIR"
```

Training writes `experiments/recommendation/demo-feb/rankings/` under the dataset directory, along with checkpoints and validation metrics. The serving package at `data/SantanderProductRecommendation/demo/2016-02/` contains:

| File | Contents |
| --- | --- |
| `customers.parquet` | February summary with age and tenure, activity, risk and priority, and cluster assignment |
| `recommendations.parquet` | Up to seven ranked products for each customer, with target month and score |
| `history.parquet` | Observed customer months from September 2015 through February 2016 |
| `cluster_profiles.parquet` | Feature summaries from the C0 fit snapshot |
| `cluster_transitions.parquet` | Observed consecutive-month transitions through February 2016 |
| `manifest.json` | Snapshot, target months, model versions, selected NN epoch and R4 blend weight |

Join customer tables on `customer_id` and `as_of_month`. For customers outside the active cohort, the risk fields are null. The package contains serving fields only. Future outcomes stay in the offline evaluation artifacts.

### Run the API and connect the UI

The API host needs the serving package and `requirements-demo.txt`. The model weights, CUDA environment and raw Santander CSV stay on the training host.

```bash
python -m pip install -r requirements-demo.txt
DEMO_BUNDLE_DIR=data/SantanderProductRecommendation/demo/2016-02 \
  python -m uvicorn src.demo.api:app --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs). The UI can call the following endpoints under `/api/v1`.

| Action | Endpoint | Inputs and output |
| --- | --- | --- |
| Read demo metadata | `GET /manifest` | Versions, target months and package row counts |
| Browse or filter | `GET /customers` | `search` by ID prefix, `activity`, `priority`, `cluster_id`, `sort`, `page`, `page_size` |
| Filter an imported list | `POST /customers/query` | Same filters plus `customer_ids` in the JSON body |
| Open a customer profile | `GET /customers/{customer_id}` | Customer summary, ranked recommendations and observed history |
| Explore segments | `GET /segments`, `GET /segments/{cluster_id}` | February counts, fit profile and observed transitions |
| Preview an imported CSV | `GET /import/template`, `POST /import/preview` | Send a multipart field `file` with a UTF-8 CSV and `customer_id` header. Returns matched IDs, unknown IDs, duplicates and invalid lines |
| Export | `POST /export` | JSON with `scope` set to `selection` or `filtered`; `kind` can be `customers`, `recommendations`, or `both` for a ZIP |

The connected Lovable UI lives in `src/ui`. From another terminal at the repository root, install its locked dependencies with Bun and start Vite.

```bash
cd src/ui
bun install --frozen-lockfile
VITE_DEMO_API_URL=http://127.0.0.1:8000/api/v1 bun run dev --port 5173
```

Open [the customer list](http://localhost:5173). Filter the list or upload a CSV, select **Use matching IDs**, open a customer, then follow **View segment** to see the fit profile and transitions. To download both tables, return to the customer list, tick individual rows, and choose **Export selected**. **Export filtered** uses the full filtered list across pages. Set `DEMO_CORS_ORIGINS` to a comma-separated list of allowed UI origins when serving the UI from another origin. The defaults allow the local Vite origins on port 5173.

## Reports and checks

| Stage | Main output |
| --- | --- |
| Preprocessing | `$PREP/clean/`, `$PREP/targets/`, and `$PREP/reports/` with row reconciliation and label audits |
| Feature engineering | `$TRAIN/history/`, task partitions, fitted preprocessing artifacts, and `training_partitions.csv` |
| Baselines | `$BASE/scores/`, `$BASE/reports/metrics_overall.csv`, monthly metrics, calibration plots, and product recall |
| Neural and ensemble recommendation | Checkpoints, product order, score and ranking Parquet files, and validation or test metric CSVs under `$REC/` |
| Segmentation | `$SEG/fit_profiles.csv`, `validation_metrics.csv`, `seed_stability.csv`, `fixed_graph.json`, `fixed_graph.png`, and `observed_cluster_transitions.csv` |

- **Churn** reports Average Precision, Recall@Top-10%, and Brier score. The top-10% budget is applied separately to each input month on customers with observed labels.
- **Recommendation** reports MAP@7 on customers with complete ownership statuses for all 24 products at both endpoints. Customers with zero additions contribute zero to MAP@7. Recall@3 is measured among customers with at least one addition.
- **Segmentation** reports silhouette, Davies–Bouldin, and agreement across seeds using adjusted Rand index. The fixed graph and monthly transitions have separate meanings and artifacts.

Run the synthetic checks after installing the extended dependencies.

```bash
python -m unittest discover -s tests
```

The [experiment plan](docs/plan_nn_ensemble_graph_clustering.md) describes the graph experiments and the proposed integrated decision layer.
