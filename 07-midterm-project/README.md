# Red Wine Quality Prediction Service for ML Zoomcamp 2026 Midterm Project


A containerized machine learning microservice built with **Scikit-Learn**, **FastAPI**, and **Docker** to predict whether a red wine sample is of **high sensory quality (`quality >= 7`)** based on its physicochemical properties.

---

## 1. Problem Statement
Sensory evaluation of wine quality by human experts is costly, time-consuming, and subject to variability. The objective of this project is to automate quality screening by predicting whether a red wine batch achieves a **premium sensory score (`quality >= 7` on a 0–10 scale)** using objective physicochemical laboratory measurements.

Because premium wines represent a minority of production (~13.5%), the original ordinal rating is reframed as an **imbalanced binary classification task** optimized for **Precision-Recall AUC (PR-AUC)** so quality-control teams can reliably identify top-tier batches without excessive false positives.

---

## 2. Dataset Description
* **Source:** [Red Wine Quality Dataset (Cortez et al., 2009)](https://kaggle.com) via UCI Machine Learning Repository / Kaggle (`winequality-red.csv`).
* **Raw Size:** 1,599 rows and 12 columns (11 continuous physicochemical features + 1 sensory target).
* **Cleaned Size:** 1,359 unique rows after deduplication.
* **Target Variable:** `quality` (binarized into `1` if `quality >= 7`, else `0`).

### Input Features

| Feature | Unit / Scale | Description |
| :--- | :--- | :--- |
| `fixed acidity` | $\text{g(tartaric acid)/dm}^3$ | Non-volatile acids that do not evaporate readily |
| `volatile acidity` | $\text{g(acetic acid)/dm}^3$ | High levels lead to an unpleasant vinegar taste |
| `citric acid` | $\text{g/dm}^3$ | Adds freshness and flavor to wines |
| `residual sugar` | $\text{g/dm}^3$ | Remaining sugar after fermentation stops |
| `chlorides` | $\text{g(sodium chloride)/dm}^3$ | Amount of salt in the wine |
| `free sulfur dioxide` | $\text{mg/dm}^3$ | Prevents microbial growth and oxidation |
| `total sulfur dioxide` | $\text{mg/dm}^3$ | Amount of free and bound forms of $\text{SO}_2$ |
| `density` | $\text{g/cm}^3$ | Close to water depending on alcohol and sugar percent |
| `pH` | 0–14 scale | Describes how acidic or basic a wine is |
| `sulphates` | $\text{g(potassium sulphate)/dm}^3$ | Wine additive contributing to $\text{SO}_2$ levels |
| `alcohol` | % by volume | Percent alcohol content of the wine |

---

## 3. Exploratory Data Analysis (EDA) Summary
* **Missing Values:** `0` missing values across all columns. Median imputation (`feature_defaults.json`) is still persisted for production inference resilience against incomplete API payloads.
* **Duplicate Records:** Identified **240 exact duplicate rows** (15.0% of raw data). These were removed prior to splitting to prevent data leakage between train/validation/test sets and avoid sample weighting bias.
* **Domain & Sanity Checks:** Validated physical constraints (`free SO2 <= total SO2`, non-negative concentrations, `pH` within 0–14, valid alcohol percentages). No physically impossible records were found. Although the theoretical quality scale spans `0–10`, observed ratings in the dataset fall strictly between **`3` and `8`**.
* **Target Binarization & Class Imbalance:** Converting the target to binary (`quality >= 7` vs. `quality < 7`) yields **~13.5% positive samples** (`1`) and **~86.5% negative samples** (`0`), confirming the need for stratified splitting and **Average Precision (PR-AUC)** as the primary evaluation metric.
* **Key Correlations:** `alcohol` shows the strongest positive correlation with quality, whereas `volatile acidity` exhibits a strong negative correlation.

---

## 4. Modeling Approach & Metrics

### Validation Strategy (Leakage-Free)
1. **Stratified 80 / 10 / 10 Split:**
   * **10% Held-Out Test Set:** Strictly isolated for final out-of-sample evaluation.
   * **90% Development Set (80% Train + 10% Validation):** Used for hyperparameter search via **9-Fold Stratified Cross-Validation** (each fold mirrors the 80/10 train-validation ratio) plus explicit 10% validation checks.
2. **Preprocessing Pipelines:** Feature scaling (`StandardScaler`) was encapsulated inside `scikit-learn` Pipelines (`make_pipeline`) to ensure zero data leakage across folds.
3. **Hyperparameter Tuning:** `RandomizedSearchCV` optimizing **`average_precision` (PR-AUC)**.

### Model Comparison Leaderboard (Out-of-Sample 10% Test Set)

| Rank | Model | Val PR-AUC (10%) | CV PR-AUC (90%) | Test PR-AUC (10%) | Test ROC-AUC | Test F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | **Tuned HistGradientBoosting (Winner)** | 0.4701 | 0.5552 | **0.5214** | 0.8460 | 0.4286 |
| 2 | Tuned Logistic Regression | 0.5043 | 0.5383 | 0.5087 | 0.8531 | 0.5357 |
| 3 | Baseline Logistic Regression (Default) | 0.5048 | 0.5330 | 0.5046 | 0.8512 | 0.2963 |
| 4 | Tuned Random Forest | 0.4860 | 0.5835 | 0.4590 | 0.8592 | 0.3077 |

**Selected Production Model:** `HistGradientBoostingClassifier(learning_rate=0.05, max_iter=150, max_leaf_nodes=15, min_samples_leaf=20, class_weight='balanced', random_state=42)`.

### Feature Importance Analysis (Permutation Importance)
To understand which physicochemical properties drive the winning **HistGradientBoosting** model, permutation importance was computed on the held-out test set measuring the mean drop in **PR-AUC** (`average_precision`) across 15 repeats:

| Rank | Feature | Mean PR-AUC Drop | Std Dev | Enological Interpretation |
| :---: | :--- | :---: | :---: | :--- |
| **1** | **`alcohol`** | **0.2173** | 0.0662 | Strongest positive driver of perceived wine body and quality |
| **2** | **`sulphates`** | **0.1256** | 0.0592 | Key antimicrobial/antioxidant additive linked to higher scores |
| **3** | **`citric acid`** | **0.0722** | 0.0146 | Contributes freshness and flavor balance |
| **4** | **`volatile acidity`** | **0.0502** | 0.0490 | High acetic acid levels strongly penalize sensory quality |
| **5** | `density` | 0.0459 | 0.0370 | Reflects the balance between alcohol and residual sugar |
| **6** | `residual sugar` | 0.0404 | 0.0187 | Secondary contributor to mouthfeel and sweetness balance |
| **7** | `total sulfur dioxide` | 0.0371 | 0.0500 | Overall preservation level |
| **8** | `pH` | 0.0232 | 0.0284 | Minor standalone impact once specific acids are accounted for |
| **9** | `fixed acidity` | 0.0166 | 0.0337 | Low incremental predictive power |
| 10 | `free sulfur dioxide` | -0.0075 | 0.0193 | Negligible/noisy impact (within 1 std dev of zero) |
| 11 | `chlorides` | -0.0338 | 0.0387 | Noisy contribution on the small test split; candidate for pruning |

**Key Takeaway:** Model predictions rely primarily on **`alcohol`**, **`sulphates`**, **`citric acid`**, and **`volatile acidity`**, aligning closely with domain knowledge and EDA correlations.

---

## 5. System Architecture (`Data -> Model -> API`)

```mermaid
flowchart LR
    subgraph Data["1. Data & Preparation"]
        A[("winequality-red.csv<br/>(1,599 rows)")] --> B["Deduplication & Sanity Checks<br/>(1,359 unique rows)"]
        B --> C["Target Binarization<br/>quality >= 7 -> 1 (13.5%)"]
    end

    subgraph Training["2. Training & Serialization (train.py)"]
        C --> D["Stratified Split (80/10/10)<br/>+ 9-Fold CV (PR-AUC)"]
        D --> E["HistGradientBoosting<br/>(Tuned Winner)"]
        E --> F[("Artifacts<br/>pipeline.bin<br/>feature_defaults.json")]
    end

    subgraph Serving["3. Inference Microservice (Docker)"]
        F --> G["predict.py<br/>Median Imputation + Inference"]
        G --> H["serve.py<br/>FastAPI + Uvicorn (:9696)"]
        I(["Client Request<br/>POST /predict"]) <-->|JSON| H
    end
```

---

## 6. Project Structure
```text
├── notebook.ipynb           # Full EDA, domain validation, CV tuning, and model selection
├── train.py                 # Trains the winning pipeline and exports artifacts + SHA-256 metadata
├── predict.py               # Loads model artifacts, handles missing values, defines FastAPI routes
├── serve.py                 # Entrypoint that starts the Uvicorn web server
├── requirements.txt         # Pinned production dependencies (Docker / API serving)
├── requirements-dev.txt     # Full dependencies to re-run notebook.ipynb and train.py
├── Dockerfile               # Container definition for the inference service
├── .dockerignore            # Excludes local caches and notebooks from the image
└── README.md                # Project documentation
```

---

## 7. How to Run Locally & via Docker

### Option A: Run Locally
1. **Install dependencies (for notebook, training, and local API):**
   ```bash
   pip install -r requirements-dev.txt
   ```
2. **Train the model and generate artifacts** (`pipeline.bin`, `feature_defaults.json`, `model_metadata.json`):
   ```bash
   python train.py --data winequality-red.csv
   ```
   *(Note: Pre-trained artifacts are already committed in the repository, so you can skip step 2 and run the API directly).*
3. **Start the local web service** (listens on `http://localhost:9696`):
   ```bash
   python serve.py
   ```
   Interactive API documentation (Swagger UI) is available at `http://localhost:9696/docs`.


### Option B: Run via Docker
1. **Ensure model artifacts exist** (run `python train.py` first if `pipeline.bin` has not been generated yet).
2. **Build the Docker image:**
   ```bash
   docker build -t wine-quality-service:latest .
   ```
3. **Run the container:**
   ```bash
   docker run -d --name wine-api -p 9696:9696 wine-quality-service:latest
   ```

---

## 8. API Usage Examples

### Health Check (`GET /health`)
Verifies service status and returns SHA-256 checksums of the active model and feature defaults for reproducibility:
```bash
curl -X GET "http://localhost:9696/health"
```

### Predict Wine Quality (`POST /predict`)
Accepts feature names either with spaces (matching the original dataset) or underscores (e.g., `"fixed acidity"` or `"fixed_acidity"`). Any omitted or `null` feature automatically falls back to its training-set median.

```bash
curl -X POST "http://localhost:9696/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "fixed acidity": 7.9,
    "volatile acidity": 0.35,
    "citric acid": 0.46,
    "residual sugar": 3.6,
    "chlorides": 0.078,
    "free sulfur dioxide": 15.0,
    "total sulfur dioxide": 37.0,
    "density": 0.9973,
    "pH": 3.35,
    "sulphates": 0.86,
    "alcohol": 12.8
  }'
```

**Sample Response:**
```json
{
  "high_quality_probability": 0.784123,
  "high_quality": true
}
```

---

## 9. Known Limitations & Next Steps
* **Small Dataset Size & Regional Scope:** The dataset contains 1,359 unique red wine samples exclusively from the Portuguese *Vinho Verde* region. Generalization to other grape varieties, climates, or white wines is not guaranteed without retraining.
* **Binary Framing vs. Ordinal Granularity:** Binarizing `quality >= 7` optimizes detection of premium wines under class imbalance, but does not distinguish between mediocre (`3–4`) and average (`5–6`) batches.
* **Default Decision Threshold (`0.5`):** Because `class_weight='balanced'` shifts predicted probabilities, tuning the classification threshold on the validation set to maximize business-specific F1 or Precision/Recall targets would further improve operational decisions.
* **Next Steps:**
