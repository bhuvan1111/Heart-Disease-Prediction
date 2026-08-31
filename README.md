# Heart Disease Prediction — Production Machine Learning System

[![CI Pipeline](https://github.com/bhuvan1111/Heart-Disease-Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/bhuvan1111/Heart-Disease-Prediction/actions)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![DVC Tracked](https://img.shields.io/badge/DVC-Tracked%20Pipelines-9cf.svg)](https://dvc.org)
[![MLflow Tracking](https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2.svg)](https://mlflow.org)
[![Docker Ready](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An enterprise-grade, modular, end-to-end Machine Learning system engineered to predict coronary heart disease risk from clinical cardiovascular biomarkers. Built with full **MLOps** best practices: **DVC** pipeline versioning, **MLflow** experiment tracking, **Flask** inference server with an intuitive clinical UI, **Docker** containerization, and **GitHub Actions** CI/CD.

---

## 📑 Table of Contents
- [1. Project Overview & Problem Statement](#1-project-overview--problem-statement)
- [2. Dataset & Clinical Features](#2-dataset--clinical-features)
- [3. System Architecture & Tech Stack](#3-system-architecture--tech-stack)
- [4. Repository Structure](#4-repository-structure)
- [5. Installation & Local Setup](#5-installation--local-setup)
- [6. Running the ML Pipeline (DVC & Python)](#6-running-the-ml-pipeline-dvc--python)
- [7. Experiment Tracking with MLflow](#7-experiment-tracking-with-mlflow)
- [8. Model Evaluation & Benchmarks](#8-model-evaluation--benchmarks)
- [9. Flask Web Application & REST API](#9-flask-web-application--rest-api)
- [10. Docker Deployment](#10-docker-deployment)
- [11. CI/CD & Automated Testing](#11-cicd--automated-testing)
- [12. Screenshots Section](#12-screenshots-section)
- [13. Future Improvements](#13-future-improvements)

---

## 1. Project Overview & Problem Statement

Cardiovascular diseases (CVDs) are the leading cause of global mortality. Early, accurate diagnosis and risk stratification are critical to mitigating fatal complications.

This project delivers a production-grade machine learning solution that:
1. Ingests and standardizes clinical cardiovascular records.
2. Preprocesses missing/discrete/continuous features with scikit-learn pipelines.
3. Automatically trains, evaluates, and fine-tunes candidate models (Random Forest, Gradient Boosting, Logistic Regression, Support Vector Machines).
4. Tracks experiments, hyperparameter configurations, metrics, and models with **MLflow**.
5. Manages data and code lineage via reproducible **DVC** pipeline stages.
6. Serves predictions via a responsive **Flask Web UI** and a JSON **REST API**.

---

## 2. Dataset & Clinical Features

The system uses the standard **UCI Heart Disease** dataset containing 14 clinical attributes:

| Feature | Type | Description | Values / Range |
| :--- | :--- | :--- | :--- |
| `age` | Numerical | Age in years | 20 – 100 |
| `sex` | Categorical | Biological Sex | `1` = Male, `0` = Female |
| `cp` | Categorical | Chest Pain Type | `0`: Typical Angina, `1`: Atypical Angina, `2`: Non-anginal Pain, `3`: Asymptomatic |
| `trestbps`| Numerical | Resting Blood Pressure | in mm Hg on hospital admission (90 – 200) |
| `chol` | Numerical | Serum Cholesterol | in mg/dl (100 – 600) |
| `fbs` | Categorical | Fasting Blood Sugar > 120 mg/dl | `1` = True, `0` = False |
| `restecg`| Categorical | Resting ECG Results | `0`: Normal, `1`: ST-T wave abnormality, `2`: Left ventricular hypertrophy |
| `thalach`| Numerical | Maximum Heart Rate Achieved | 60 – 220 bpm |
| `exang` | Categorical | Exercise Induced Angina | `1` = Yes, `0` = No |
| `oldpeak`| Numerical | ST Depression induced by exercise | 0.0 – 6.2 mm |
| `slope` | Categorical | Slope of peak exercise ST segment | `0`: Upsloping, `1`: Flat, `2`: Downsloping |
| `ca` | Numerical | Number of major vessels colored by fluoroscopy | 0 – 3 (or 4) |
| `thal` | Categorical | Thalassemia blood condition | `1`: Normal, `2`: Fixed Defect, `3`: Reversible Defect |
| `target`| Binary | **Target Variable** | `0` = No Disease, `1` = Heart Disease Present |

---

## 3. System Architecture & Tech Stack

```mermaid
flowchart TD
    A[Raw Dataset: data/heart.csv] --> B[Stage 1: Data Ingestion]
    B -->|Artifacts/data_ingestion/| C[Stage 2: Data Transformation]
    C -->|Artifacts/data_transformation/| D[Stage 3: Model Trainer & Hyperopt]
    D -->|Artifacts/model_trainer/| E[Stage 4: Model Evaluation]
    E -->|Artifacts/model_evaluation/| F[MLflow Tracking: mlruns/]
    E --> G[DVC Metrics & Plots]
    
    C -.-> H[preprocessor.pkl]
    D -.-> I[model.pkl]
    
    H --> J[Prediction Pipeline]
    I --> J
    J --> K[Flask Web Interface]
    J --> L[REST API: /api/predict]
```

### Core Technologies:
- **Core Languages & Libraries:** Python 3.10+, Pandas, NumPy, Scikit-Learn, Joblib, PyYAML.
- **MLOps & Pipeline Versioning:** DVC (Data Version Control), MLflow.
- **Web & Serving:** Flask, Jinja2, HTML5, CSS3, Gunicorn.
- **DevOps & CI/CD:** Docker, GitHub Actions, Pytest, Flake8.

---

## 4. Repository Structure

```
Heart-Disease-Prediction/
│
├── .dvc/                             # DVC internal configuration
│   ├── config
│   └── .gitignore
├── .github/
│   └── workflows/
│       └── ci.yml                    # GitHub Actions CI workflow
├── Artifacts/                        # Versioned outputs & pipeline artifacts
│   ├── data_ingestion/               # train.csv, test.csv, raw.csv
│   ├── data_transformation/          # preprocessor.pkl, transformed arrays
│   ├── model_trainer/                # model.pkl
│   └── model_evaluation/             # metrics.json, confusion_matrix.png, roc_curve.png
├── Notebook_Experiments/             # Interactive Jupyter Notebooks
│   ├── EDA.ipynb                     # Exploratory Data Analysis & visual insights
│   ├── Model_Experimentation.ipynb   # Model benchmarking & tuning
│   └── Model_Comparison.ipynb        # ROC curve & threshold comparison
├── mlruns/                           # MLflow local tracking runs & artifacts
│   └── 0/
├── src/
│   └── Heart/
│       ├── __init__.py               # Package marker
│       ├── logger.py                 # Centralized logging engine
│       ├── exception.py              # Custom traceback exception handling
│       ├── utils.py                  # I/O serialization & evaluation utilities
│       ├── components/               # Pipeline component logic
│       │   ├── __init__.py
│       │   ├── data_ingestion.py
│       │   ├── data_transformation.py
│       │   ├── model_trainer.py
│       │   └── model_evaluation.py
│       ├── pipeline/                 # Orchestrators
│       │   ├── __init__.py
│       │   ├── training_pipeline.py  # End-to-end training pipeline
│       │   └── prediction_pipeline.py# Inference and feature mapper
│       ├── data_ingestion.py         # DVC stage entrypoint
│       ├── data_transformation.py    # DVC stage entrypoint
│       ├── model_trainer.py          # DVC stage entrypoint
│       └── model_evaluation.py       # DVC stage entrypoint
├── static/
│   └── style.css                     # Responsive styling & glassmorphic cards
├── templates/
│   └── index.html                    # Clinical assessment diagnostic web UI
├── tests/                            # Automated Pytest suite
│   ├── __init__.py
│   ├── test_pipeline.py
│   └── test_app.py
├── .dvcignore                        # DVC ignore rules
├── .gitignore                        # Git ignore rules
├── Dockerfile                        # Multi-stage production container definition
├── LICENSE                           # MIT License
├── README.md                         # Comprehensive documentation
├── app.py                            # Flask server entrypoint
├── dvc.yaml                          # DVC pipeline stages definition
├── params.yaml                       # Configurable pipeline parameters
├── requirements.txt                  # Python dependencies
├── setup.py                          # Local package installer
└── template.py                       # Project scaffolding generator
```

---

## 5. Installation & Local Setup

### Step 1: Clone Repository
```bash
git clone https://github.com/bhuvan1111/Heart-Disease-Prediction.git
cd Heart-Disease-Prediction
```

### Step 2: Create & Activate Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies & Package
```bash
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

---

## 6. Running the ML Pipeline (DVC & Python)

### Option A: Python Direct Execution
Execute the end-to-end modular pipeline directly:
```bash
python src/Heart/pipeline/training_pipeline.py
```

### Option B: DVC Orchestrated Pipeline
Initialize Git and DVC, then execute reproducible pipeline stages:
```bash
# Initialize git & DVC (if not already done)
git init
dvc init

# Execute DVC pipeline stages defined in dvc.yaml
dvc repro

# Inspect stage execution status
dvc status

# View evaluated metrics
dvc metrics show

# View generated plots
dvc plots show
```

---

## 7. Experiment Tracking with MLflow

MLflow automatically logs all experiment parameters, hyperparameter grids, classification metrics, plots, and scikit-learn models.

### Launch MLflow UI
```bash
mlflow ui
```
Open your browser at **[http://localhost:5000](http://localhost:5000)** (or `http://127.0.0.1:5000`) to inspect:
- Metric comparisons (Accuracy, Precision, Recall, F1, ROC-AUC) across runs.
- Hyperparameter tuning histories.
- Logged artifacts (`model.pkl`, `confusion_matrix.png`, `roc_curve.png`, `metrics.json`).

---

## 8. Model Evaluation & Benchmarks

The pipeline systematically benchmarks candidate models:

| Model Algorithm | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest Classifier (Tuned)** | **88.52%** | **0.8857** | **0.9118** | **0.8986** | **0.9325** |
| **Gradient Boosting** | 85.25% | 0.8571 | 0.8824 | 0.8696 | 0.9161 |
| **Logistic Regression** | 83.61% | 0.8333 | 0.8824 | 0.8571 | 0.9020 |
| **Support Vector Classifier (RBF)** | 81.97% | 0.8286 | 0.8529 | 0.8406 | 0.8943 |

*Artifacts saved under `Artifacts/model_evaluation/metrics.json`.*

---

## 9. Flask Web Application & REST API

### Start Web Server
```bash
python app.py
```
Access the application at: **[http://localhost:5000](http://localhost:5000)**

### Interactive UI Features:
- **Sample Presets**: Quick one-click "Sample: Low Risk" and "Sample: High Risk" buttons to instantly populate clinical test vectors.
- **Dynamic Probability Meter**: Animated risk gauge showing exact percentage probability of heart disease presence.
- **Clinical Action Recommendations**: Tailored diagnosis descriptions based on severity score.

### Programmatic REST API Usage:
Send a `POST` request to `/api/predict`:
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 60,
    "sex": 1,
    "cp": 0,
    "trestbps": 140,
    "chol": 293,
    "fbs": 0,
    "restecg": 0,
    "thalach": 170,
    "exang": 0,
    "oldpeak": 1.2,
    "slope": 1,
    "ca": 2,
    "thal": 3
  }'
```

**Response Example:**
```json
{
  "diagnosis": "Heart Disease Risk Detected",
  "prediction": 1,
  "probability": 0.8742,
  "status": "success"
}
```

---

## 10. Docker Deployment

### Build Docker Image
```bash
docker build -t heart-disease-prediction:latest .
```

### Run Docker Container
```bash
docker run -d -p 5000:5000 --name heart-predictor heart-disease-prediction:latest
```

### Verify Container Health
```bash
curl http://localhost:5000/health
```

---

## 11. CI/CD & Automated Testing

Continuous Integration is pre-configured in `.github/workflows/ci.yml`:
- **Code Linting:** Flake8 PEP-8 and syntax validation.
- **Automated ML Pipeline Execution:** Verifies end-to-end reproducibility.
- **Artifact Verification:** Ensures serialization of `preprocessor.pkl`, `model.pkl`, and `metrics.json`.
- **Pytest Suite:** Runs integration and unit tests.

To run tests locally:
```bash
pytest tests/ -v
```

---

## 12. Screenshots Section

```
+-------------------------------------------------------------------------------+
|                       ❤️ AI Clinical Decision Support                          |
|                     Heart Disease Prediction System                           |
|                                                                               |
| [Sample: Low Risk]  [Sample: High Risk]                                       |
|                                                                               |
| 1. Patient Demographics                                                       |
| [ Age: 55 ]               [ Biological Sex: Male (1) ]                        |
|                                                                               |
| 2. Vitals & Laboratory Measurements                                           |
| [ Resting BP: 130 mmHg ]  [ Cholesterol: 240 mg/dl ]                          |
| [ Fasting Blood Sugar ]   [ Max Heart Rate: 150 bpm ]                         |
|                                                                               |
| 3. Cardiac Diagnostics & Stress Response                                      |
| [ Chest Pain Type ]       [ Resting ECG ]         [ Exercise Angina ]         |
| [ ST Depression: 1.0 ]    [ Peak ST Slope ]       [ Fluoroscopy Vessels ]     |
| [ Thalassemia Status ]                                                        |
|                                                                               |
|                      [ ⚡ RUN DIAGNOSTIC PREDICTION ]                         |
|                                                                               |
| ============================================================================= |
|                     ⚠️ Heart Disease Risk Detected                            |
|                     Estimated Disease Probability: 84.5%                      |
|                     [████████████████████████░░░░░]                           |
+-------------------------------------------------------------------------------+
```

---

## 13. Future Improvements
- [ ] Implement Deep Learning classifiers (e.g. Multi-Layer Perceptron / PyTorch models).
- [ ] Integrate SHAP (SHapley Additive exPlanations) for model explainability in the Flask UI.
- [ ] Connect cloud remote DVC storage (AWS S3, Google Cloud Storage, Azure Blob).
- [ ] Add user authentication and patient historical tracking records.

---

## 📄 License
This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
