
# Banking Transaction Fraud Detection

## 1. Problem Description

Financial institutions process millions of transactions every day.
Identifying fraudulent transactions accurately is essential to
reducing financial losses and protecting customers.

This project develops an end-to-end machine learning system that
assigns fraud risk scores to transactions and flags suspicious
transactions for further investigation.

This is a highly imbalanced binary classification problem:

- 0: Legitimate transaction
- 1: Fraudulent transaction

## 2. Dataset

Dataset: PaySim Synthetic Financial Dataset

Source:
https://www.kaggle.com/datasets/ealaxi/paysim1

- Total transactions: 6,362,620
- Legitimate transactions: 6,354,407
- Fraudulent transactions: 8,213
- Fraud rate: 0.1291%
- Original features: 11

The dataset contains synthetic mobile money transactions.

### Download instructions

1. Download the dataset from the Kaggle link above.
2. Extract the downloaded ZIP file.
3. Rename the CSV file to paysim.csv.
4. Place it inside the data/ directory.

The raw dataset is not committed due to its large size.

## 3. Exploratory Data Analysis

The exploratory analysis is available in notebook.ipynb.

The analysis covers:

- Missing values and duplicate records
- Numerical feature distributions
- Target class imbalance
- Transaction type distribution
- Fraud rates by transaction type
- Transaction amount distribution
- Fraud patterns over time
- Correlation analysis
- Feature importance analysis

No missing values or duplicate rows were identified.

## 4. Feature Engineering

The selected model features are:

| Feature | Description |
|---|---|
| type | Transaction category |
| log_amount | Log-transformed transaction amount |
| hour_sin | Cyclical time encoding |
| hour_cos | Cyclical time encoding |

Balance attributes and existing fraud indicators were excluded
to reduce the risk of data leakage.

One-hot encoding and StandardScaler are implemented using a
Scikit-learn preprocessing pipeline.

## 5. Dataset Splitting

Chronological splitting was used to simulate prediction on
future financial transactions.

| Dataset | Transactions |
|---|---:|
| Training | 3,820,599 |
| Validation | 1,293,285 |
| Testing | 1,248,736 |

Random undersampling was applied only to the training dataset,
retaining 200,000 legitimate and 3,193 fraudulent transactions.

Class weighting was also applied.

## 6. Model Training and Hyperparameter Tuning

Three machine learning algorithms were trained and evaluated:

- Logistic Regression
- Random Forest
- XGBoost

A dummy classifier was used as a reference baseline.

Average Precision (AP) was selected as the primary model
selection metric due to the severe class imbalance.

Fifteen hyperparameter combinations were evaluated.

| Model | Baseline AP | Tuned AP |
|---|---:|---:|
| Logistic Regression | 0.025713 | 0.025744 |
| Random Forest | 0.178146 | 0.210624 |
| XGBoost | 0.246873 | 0.285207 |

XGBoost was selected as the final model.

Selected hyperparameters are stored in model_config.json.

## 7. Threshold Optimisation

The decision threshold was optimised using the maximum F1
score on validation data.

Final threshold: 0.9870356917381287

The same threshold was applied to the test dataset.

## 8. Final Test Results

| Metric | Result |
|---|---:|
| Accuracy | 99.71% |
| Precision | 65.84% |
| Recall | 30.42% |
| F1 Score | 0.4162 |
| ROC AUC | 0.9515 |
| Average Precision | 0.3719 |

Confusion matrix:

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 1,243,815 | 671 |
| Actual Fraud | 2,957 | 1,293 |

## 9. Technologies

- Python 3.14
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- Joblib
- FastAPI and Uvicorn
- Pytest and HTTPX
- uv
- Docker
- Google Cloud Run

## 10. Environment Setup

Install uv if it is not available.

Clone this repository and navigate to the project directory.

Install dependencies:

```bash
uv sync --locked
```

Activate the virtual environment:

```bash
source .venv/bin/activate
```

## 11. Run the Notebook

```bash
uv run jupyter notebook
```

Open notebook.ipynb and execute the cells in order.

Ensure the dataset has been downloaded first.

## 12. Train the Model

```bash
uv run python train.py
```

The training script reproduces feature engineering,
chronological splitting, model training, threshold selection
and final test evaluation.

The trained model is saved to:

models/fraud_detection_retrained.joblib

## 13. Run the Prediction API

```bash
uv run uvicorn predict:app --host 127.0.0.1 --port 9696
```

Swagger documentation:

http://localhost:9696/docs

Health check:

```bash
curl http://localhost:9696/health
```

Example prediction:

```bash
curl -X POST "http://localhost:9696/predict" \
-H "Content-Type: application/json" \
-d '{"step":400,"type":"TRANSFER","amount":1000000}'
```

Observed response:

```json
{
  "fraud_score": 0.6499803066253662,
  "threshold": 0.9870356917381287,
  "flagged_for_review": false
}
```

## 14. Automated Testing

```bash
uv run python -m pytest tests/ -v
```

Test results: 8 passed.

Test coverage includes:

- API health check
- Prediction regression testing
- Golden dataset validation
- Model configuration and threshold validation
- Negative transaction amounts
- Invalid transaction types
- Invalid simulation time
- Missing mandatory fields

## 15. Docker Deployment

Ensure the trained model artifact exists before building.

Build the Docker image:

```bash
docker build -t banking-fraud-detection:1.0 .
```

Run the container:

```bash
docker run --rm -p 9696:9696 banking-fraud-detection:1.0
```

Test the prediction endpoint using the example in Section 13.

## 16. Google Cloud Run Deployment

The application is deployed to Google Cloud Run.

Service URL:

REPLACE_WITH_YOUR_CLOUD_RUN_URL

Deployment command:

```bash
gcloud run deploy banking-fraud-detection \
  --source . \
  --region europe-west2 \
  --allow-unauthenticated \
  --port 9696 \
  --memory 1Gi \
  --cpu 1 \
  --min-instances 0 \
  --max-instances 1
```

Prediction consistency has been verified across:

| Environment | Fraud score |
|---|---:|
| Local FastAPI | 0.6499803066253662 |
| Docker | 0.6499803066253662 |
| Google Cloud Run | 0.6499803066253662 |

## 17. Limitations and Future Improvements

- PaySim is a synthetic dataset.
- The model misses a significant proportion of fraud cases.
- The weighted model scores are not calibrated probabilities.
- Initial exploratory analysis used full-dataset summaries.
- Production deployment would require business-cost-based
  threshold optimisation, monitoring and additional validation.

Potential future improvements include MLflow experiment
tracking, drift monitoring, probability calibration and CI/CD.

## 18. Author

Yash Batra

ML Zoomcamp 2026 - Capstone Project 1
