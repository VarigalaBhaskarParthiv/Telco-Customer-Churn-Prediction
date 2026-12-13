# Telco Customer Churn Prediction

## 1. Project Overview

Customer churn is one of the major challenges faced by telecommunications companies. Losing existing customers can affect revenue and long-term business growth.

This project uses Machine Learning to predict whether a telecom customer is likely to leave the company.

The primary business objective is to identify customers at risk of churning so that the company can take proactive retention measures.

## 2. Problem Statement

Build a binary classification model that predicts customer churn.

- **0:** Customer stays.
- **1:** Customer churns.

Additionally, implement a Top-K customer selection strategy to prioritize customers when the company has a limited retention budget.

## 3. Dataset

Dataset: IBM Telco Customer Churn
Source: Kaggle – Telco Customer Churn
- Total records: 7,043
- Original columns: 33
- Target variable: Churn Value
  - 0 – Customer stayed
  - 1 – Customer churned

**How to Get the Dataset**

1. Visit the Kaggle dataset link above.
2. Download the dataset.
3. Place the CSV file inside the datasets/ folder.
4. Refer to datasets/README.md for more information.

The dataset itself is not included in this repository.

## 4. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Google Colab

## 5. Project Workflow

1. Data loading and understanding
2. Data cleaning and preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature selection
5. Encoding categorical variables using OneHotEncoder
6. Scaling numerical features using StandardScaler
7. Train-test splitting
8. Model training
9. Hyperparameter tuning using GridSearchCV
10. Model evaluation
11. Threshold experimentation
12. Top-K customer selection
13. Model comparison
14. Saving the final ML pipeline

## 6. Machine Learning Algorithms

The following algorithms were explored:

- Logistic Regression
- Balanced Logistic Regression
- Random Forest Classifier

Random Forest hyperparameters were tuned using GridSearchCV with 5-fold cross-validation.

The selected Random Forest configuration was:

- Number of estimators: 100
- Maximum depth: 10
- Minimum samples split: 10
- Class weight: balanced

## 7. Model Selection

Balanced Logistic Regression and Tuned Random Forest were compared using the same validation dataset.

Both models achieved comparable performance.

Balanced Logistic Regression was selected provisionally because it identified slightly more churners under the Top-300 selection strategy and is easier to interpret.

## 8. Final Model

**Selected model:** Balanced Logistic Regression

The complete preprocessing and classification pipeline was saved using Joblib.

The pipeline includes:
- OneHotEncoder
- StandardScaler
- Logistic Regression with balanced class weights

## 9. Model Evaluation

The final model was evaluated on the test dataset using a Top-300 selection strategy.

### Confusion Matrix

| | Predicted No Churn | Predicted Churn |
|---|---:|---:|
| Actual No Churn | 934 | 101 |
| Actual Churn | 175 | 199 |

### Evaluation Metrics

| Metric | Score |
|---|---:|
| Accuracy | 80.41% |
| Precision | 66.33% |
| Recall | 53.21% |
| F1 Score | 59.05% |

## 10. Top-300 Customer Selection

In a real business scenario, a company may have a limited budget for customer retention campaigns.

Instead of contacting every customer predicted to churn, this project ranks customers by their predicted churn probabilities and selects the 300 customers with the highest scores.

Test set results:

- Customers selected: 300
- Actual churners identified: 199
- Top-300 Precision: 66.33%
- Top-300 Recall: 53.21%

This strategy helps prioritize retention efforts within a fixed budget.

## 11. Project Structure

```text
Telco-Customer-Churn-Prediction/
│
├── notebooks/
│   └── Telco_Churn_Analysis.ipynb
│
├── datasets/
│   └── README.md
│
├── saved model/
│   └── telco_churn_model.pkl
│
├── README.md
└── requirements.txt
```

## 12. How to Run the Project

1. Clone this repository.
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

3. Download the dataset and place it inside the `datasets` folder.
4. Open the Jupyter notebook using Google Colab or Jupyter Notebook.
5. Execute the notebook cells.

## 13. Model Usage

The saved pipeline can be loaded using Joblib:

```python
import joblib

model = joblib.load("saved model/telco_churn_model.pkl")

probabilities = model.predict_proba(new_customer_data)[:, 1]
```

To select the 300 customers with the highest churn probabilities, rank the probabilities and select the corresponding customer records.

Note: The saved pipeline handles preprocessing and probability prediction. Top-K selection is a separate business decision applied to the predicted probabilities.

## 14. Limitations

- Model performance depends on the quality and representativeness of the dataset.
- The Top-300 strategy assumes a fixed retention budget of 300 customers.
- The test dataset was used during earlier experimentation, so the reported final metrics should be treated as exploratory rather than an unbiased estimate of generalization performance.

## 15. Future Improvements

- Experiment with boosting algorithms such as XGBoost and AdaBoost.
- Perform more extensive feature engineering.
- Evaluate models using an untouched holdout dataset.
- Develop a simple web application for customer churn prediction.
- Explore business cost-based threshold optimization.

---

**Author:** Bhaskar

**Project:** Machine Learning - Customer Churn Prediction
