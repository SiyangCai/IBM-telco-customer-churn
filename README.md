# IBM Telco Customer Churn Prediction

## Objective

This project predicts customer churn for a telecom company using the IBM Telco Customer Churn dataset. The goal is to identify customers at high risk of leaving and understand the factors most associated with churn.

The project covers data cleaning, exploratory analysis, preprocessing, model comparison, threshold tuning, model interpretation, and model persistence.


## Dataset

The dataset contains customer demographics, account information, subscribed services, billing details, and churn labels for 7,043 telecom customers.

The target variable is `Churn Value`, where:

- `0` = customer did not churn
- `1` = customer churned

The raw dataset is stored locally in `data/raw/`, but is excluded from Git tracking.

## Methodology

The workflow included:

- Data loading and inspection
- Leakage prevention and feature selection
- Preprocessing with numeric imputation, scaling, categorical imputation, and one-hot encoding
- Baseline model comparison
- Cross-validation
- Threshold tuning using cross-validated training probabilities
- Feature engineering experiment
- Hyperparameter tuning for XGBoost
- Final model evaluation
- Model saving and inference testing

### Baseline Logistic Regression Results

The baseline logistic regression model achieved stable cross-validation performance, with ROC-AUC around 0.86 and F1 around 0.62. The holdout test results were similar to the cross-validation averages, suggesting the model is reasonably stable.

However, recall was approximately 0.58, meaning the model missed around 42% of actual churners. Since churn prediction often prioritizes identifying at-risk customers, improvements should focus on increasing recall while monitoring precision.

Using cross-validated probabilities on the training set, the best F1 threshold was approximately 0.35. Applying this threshold to the untouched test set improved recall from approximately 0.57 to 0.72 and improved F1 from approximately 0.61 to 0.63, while precision decreased from approximately 0.65 to 0.56.

### Random Forest Baseline

A Random Forest classifier was evaluated as a nonlinear alternative to logistic regression. In cross-validation, it achieved higher recall than logistic regression but lower precision and ROC-AUC, suggesting it was more aggressive in identifying churners but less effective at ranking churn risk overall.

After threshold tuning, the Random Forest model achieved recall of approximately 0.73, F1 of approximately 0.63, and ROC-AUC of approximately 0.84 on the test set. Although it caught slightly more churners than logistic regression, it also produced more false positives and had weaker overall ranking performance. Therefore, it was not selected as the preferred model at this stage.

### XGBoost Baseline

The XGBoost model achieved the strongest test performance so far after threshold tuning. At a threshold of 0.35, it reached recall of approximately 0.73, F1 of approximately 0.64, and ROC-AUC of approximately 0.86. Compared with logistic regression and Random Forest, XGBoost provided the best balance between identifying churners and controlling false positives.

### Feature Engineering Results

Several business-inspired features were added, including tenure groups, average charge per tenure month, number of add-on services, fiber optic indicator, month-to-month contract indicator, and automatic payment indicator.

After re-evaluating Logistic Regression and XGBoost, the engineered features did not improve final test performance. The original XGBoost baseline with threshold tuning remained the strongest model. This suggests that the original features already captured most of the useful signal, and the added engineered features were largely redundant.

### XGBoost Hyperparameter Tuning

RandomizedSearchCV and a focused GridSearchCV were used to tune XGBoost. Both searches selected a similar shallow-tree configuration with 500 estimators, learning rate 0.03, max depth 2, subsample 0.9, and colsample_bytree 0.8.

The tuned models performed similarly to the baseline XGBoost model. The RandomizedSearchCV model produced the best F1 score on the test set, while the baseline XGBoost model had a slightly higher ROC-AUC. Because the project objective emphasizes balancing churn detection with false positives, the tuned XGBoost model was selected as the final model.

### Feature Importance

The final XGBoost model identified contract type, internet service features, support/security services, payment method, dependents, and tenure as the most important predictors of churn.

The strongest feature was month-to-month contract, which aligns with business intuition because customers without long-term contracts can leave more easily. Lack of online security and tech support were also highly important, suggesting that customers with fewer support-oriented services may be less engaged or more likely to leave. Fiber optic service and electronic check payment were also important churn indicators.

Feature importance indicates which variables were influential in the model, but it does not by itself show whether a feature increases or decreases churn probability. Directional interpretation should be supported with churn-rate analysis or SHAP values.

## Results
## Model Results

The final model selected was a tuned XGBoost classifier with a decision threshold of `0.35`. The threshold was selected using cross-validated training probabilities to improve churn recall while maintaining a reasonable balance with precision.

### Final Test Performance

| Model | Threshold | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.35 | 0.562 | 0.717 | 0.630 | 0.849 |
| Random Forest | 0.45 | 0.548 | 0.727 | 0.625 | 0.838 |
| XGBoost Baseline | 0.35 | 0.568 | 0.727 | 0.638 | 0.856 |
| Tuned XGBoost | 0.35 | 0.573 | 0.725 | 0.640 | 0.854 |

The tuned XGBoost model was selected because it achieved the highest F1 score while maintaining strong recall. The baseline XGBoost model had a slightly higher ROC-AUC, so the final choice reflects the project objective of balancing churn detection with false positives.

### Final Confusion Matrix

For the tuned XGBoost model at threshold `0.35`:

| | Predicted No Churn | Predicted Churn |
|---|---:|---:|
| Actual No Churn | 833 | 202 |
| Actual Churn | 103 | 271 |

The model identified 271 churned customers in the test set and missed 103 churned customers.

## Key Churn Drivers

The final XGBoost model identified contract type, online security, internet service, tech support, payment method, dependents, and tenure as important churn predictors.

Feature importance was supported with churn-rate analysis for the strongest categorical drivers.

### Contract Type

Customers on month-to-month contracts had a churn rate of approximately 42.7%, compared with 11.3% for one-year contracts and 2.8% for two-year contracts. This supports the model's strong reliance on contract type as a churn predictor.

### Online Security

Customers without online security had a churn rate of approximately 41.8%, compared with 14.6% for customers with online security. This suggests that customers without additional security services may be less engaged or more likely to leave.

### Internet Service

Customers with fiber optic internet had a churn rate of approximately 41.9%, compared with 19.0% for DSL customers and 7.4% for customers with no internet service. This indicates that fiber optic customers represent a higher-risk segment in this dataset.

### Tech Support

Customers without tech support had a churn rate of approximately 41.6%, compared with 15.2% for customers with tech support. This aligns with the model's high importance for tech support-related features.

### Payment Method

Customers using electronic check had the highest churn rate at approximately 45.3%, compared with 19.1% for mailed check, 16.7% for automatic bank transfer, and 15.2% for automatic credit card.

### Dependents

Customers without dependents had a churn rate of approximately 32.6%, compared with 6.5% for customers with dependents.


## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the dataset at:

```text
data/raw/Telco_customer_churn.xlsx
```

Train and save the final model:

```bash
python src/train.py
```

Run a sample prediction:

```bash
python src/predict.py
```

## Deployment

The final XGBoost model was trained and deployed using AWS SageMaker.

### SageMaker Training

The processed training data was uploaded to S3:

```text
s3://<your-s3-bucket>/data/telco_customer_churn.csv
```

A SageMaker training job was launched using the local helper script:

```bash
python scripts/run_sagemaker_training.py
```

The completed training job saved the model artifact to S3:

```text
s3://<your-s3-bucket>/models/<your-s3-model>/output/model.tar.gz
```

### SageMaker Endpoint

The trained model artifact was deployed as a SageMaker endpoint:

```bash
python scripts/deploy_sagemaker_endpoint.py
```

A test prediction was sent to the endpoint using:

```bash
python scripts/test_sagemaker_endpoint.py
```

Example endpoint response:

```json
[
  {
    "churn_probability": 0.7819045782089233,
    "churn_prediction": 1
  }
]
```

The endpoint was deleted after testing to avoid ongoing compute charges:

```bash
python scripts/delete_sagemaker_endpoint.py --endpoint-name ibm-telco-churn-endpoint
```