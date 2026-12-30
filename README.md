# Heart Stroke Prediction Using Machine Learning

---

## Overview

**Heart Stroke Prediction** is a Machine Learning research project designed to explore how patient health indicators and demographic information can be used to estimate the likelihood of stroke.

The project focuses on analyzing healthcare data, identifying relevant risk patterns, preprocessing patient information, and developing predictive classification models.

By applying supervised Machine Learning algorithms, this project explores how data-driven methods can support healthcare research and risk assessment.

### Project Objectives

- Analyze patient health and demographic information.
- Identify patterns associated with stroke outcomes.
- Perform exploratory data analysis (EDA).
- Handle missing values and imbalanced datasets.
- Engineer and select relevant features.
- Train and compare Machine Learning classifiers.
- Evaluate model performance using appropriate classification metrics.
- Explore a reusable prediction pipeline.

> **Medical disclaimer:** This is an educational and research project, not a clinically validated medical diagnostic tool. Its predictions must not be used to diagnose stroke, determine individual medical risk, or replace professional medical evaluation.

---

# 1. Dataset Architecture

## Dataset Overview

A commonly used dataset for this project type is the Healthcare Dataset for Stroke Prediction, which contains patient demographic and health-related attributes.

Possible dataset source:

[Healthcare Dataset Stroke Data — Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)

### Dataset Features

| Feature | Description | Type |
|---|---|---|
| id | Unique patient identifier | Integer |
| gender | Patient gender category | Categorical |
| age | Patient age | Numerical |
| hypertension | Hypertension indicator | Binary |
| heart_disease | Heart disease indicator | Binary |
| ever_married | Marriage status | Categorical |
| work_type | Employment category | Categorical |
| Residence_type | Urban or rural residence | Categorical |
| avg_glucose_level | Average glucose level | Numerical |
| bmi | Body mass index | Numerical |
| smoking_status | Smoking category | Categorical |
| stroke | Target outcome | Binary |

The target variable is `stroke`, where the dataset commonly represents:

- `0`: No recorded stroke.
- `1`: Recorded stroke.

The dataset's labels and collection process should be reviewed before interpreting any result.

## Dataset Loading

```python
import pandas as pd

df = pd.read_csv("healthcare-dataset-stroke-data.csv")

print("Dataset Shape:", df.shape)
print(df.head())
print(df.info())
print(df.describe())
```

---

# 2. System Architecture

The proposed system follows a modular Machine Learning pipeline.

```mermaid
flowchart TD
    A["Healthcare Dataset"] --> B["Data Ingestion"]
    B --> C["Data Validation"]
    C --> D["Exploratory Data Analysis"]

    D --> E["Data Preprocessing"]
    E --> F["Missing Value Handling"]
    F --> G["Feature Engineering"]

    G --> H["Feature Encoding"]
    H --> I["Train / Validation / Test Split"]

    I --> J["Model Training"]
    J --> K["Model Optimization"]

    K --> L["Model Evaluation"]
    L --> M["Selected Model"]

    M --> N["Prediction Pipeline"]
    N --> O["Risk Probability Output"]
    O --> P["Monitoring and Model Improvement"]
```

### Architecture Layers

| Layer | Responsibility |
|---|---|
| Data Layer | Load and store healthcare records |
| Validation Layer | Check data types, missing values, and consistency |
| Preprocessing Layer | Clean, encode, and transform features |
| Feature Engineering Layer | Prepare model-ready patient attributes |
| ML Layer | Train classification algorithms |
| Evaluation Layer | Measure predictive performance |
| Prediction Layer | Generate model outputs |
| Monitoring Layer | Track model performance and data changes |

---

# 3. Exploratory Data Analysis (EDA)

EDA helps understand the dataset before building a predictive model.

### Key Analysis Areas

- Stroke and non-stroke class distribution.
- Patient age distribution.
- Gender distribution.
- Hypertension and heart disease patterns.
- Average glucose level distribution.
- BMI distribution.
- Smoking status.
- Work type and residence type.
- Correlation between numerical variables.

## Stroke Class Distribution

```python
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="stroke"
)

plt.title("Stroke Outcome Distribution")
plt.xlabel("Stroke")
plt.ylabel("Number of Patients")

plt.show()
```

## Age Distribution

```python
plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="age",
    hue="stroke",
    kde=True,
    multiple="stack"
)

plt.title("Age Distribution by Stroke Outcome")
plt.xlabel("Age")

plt.show()
```

## Correlation Analysis

```python
numeric_df = df.select_dtypes(
    include=["number"]
)

plt.figure(figsize=(10, 7))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Matrix")
plt.show()
```

---

# 4. Data Preprocessing

Healthcare datasets may contain missing values, categorical variables, outliers, and imbalanced target classes.

A reliable preprocessing strategy is essential.

## Missing Value Analysis

```python
missing_values = df.isnull().sum()

missing_percentage = (
    missing_values / len(df)
) * 100

missing_report = pd.DataFrame({
    "Missing Values": missing_values,
    "Missing Percentage": missing_percentage
})

print(missing_report)
```

## Handling Missing Values

BMI is a numerical feature and can be imputed using the median.

```python
df["bmi"] = df["bmi"].fillna(
    df["bmi"].median()
)
```

For production-quality modeling, fit imputers using training data only to prevent data leakage.

## Removing Unnecessary Features

The patient identifier generally does not provide useful predictive information.

```python
df = df.drop(
    columns=["id"],
    errors="ignore"
)
```

## Categorical Feature Encoding

Categorical data must be transformed into numerical representations before being passed to most Machine Learning models.

A preprocessing pipeline using One-Hot Encoding is recommended.

---

# 5. Feature Engineering

Feature engineering helps transform raw patient information into a representation suitable for Machine Learning.

Potential feature groups:

| Feature Group | Examples |
|---|---|
| Demographic | Age, gender, residence type |
| Medical History | Hypertension, heart disease |
| Lifestyle | Smoking status, work type |
| Clinical Measurements | BMI, glucose level |

Example:

```python
df["age_group"] = pd.cut(
    df["age"],
    bins=[0, 18, 35, 50, 65, 100],
    labels=[
        "Child",
        "Young Adult",
        "Adult",
        "Middle Aged",
        "Senior"
    ]
)

print(df[["age", "age_group"]].head())
```

These age groups are illustrative engineering features, not validated medical risk categories.

---

# 6. Machine Learning Model Development

This is a supervised binary classification problem.

The model estimates:

\[
P(\text{stroke}=1 \mid X)
\]

Where \(X\) represents the patient features.

### Algorithms to Explore

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. K-Nearest Neighbors
5. Support Vector Machine
6. Gradient Boosting
7. XGBoost
8. LightGBM

These algorithms provide different approaches to modeling relationships between patient features and the target outcome.

## Train-Test Split

```python
from sklearn.model_selection import train_test_split

X = df.drop(columns=["stroke"])
y = df["stroke"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training Samples:", X_train.shape)
print("Testing Samples:", X_test.shape)
```

## Preprocessing Pipeline

Use a `ColumnTransformer` to apply different transformations to numerical and categorical columns.

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

numeric_features = [
    "age",
    "avg_glucose_level",
    "bmi"
]

categorical_features = [
    "gender",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status"
]

binary_features = [
    "hypertension",
    "heart_disease"
]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features),
    ("binary", "passthrough", binary_features)
])
```

This example assumes the listed columns exist in the selected dataset.

---

# 7. Model Training

## Logistic Regression

Logistic Regression provides a useful baseline for binary classification.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

logistic_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

logistic_model.fit(X_train, y_train)

predictions = logistic_model.predict(X_test)
probabilities = logistic_model.predict_proba(X_test)[:, 1]
```

## Random Forest

Random Forest combines predictions from multiple decision trees.

```python
from sklearn.ensemble import RandomForestClassifier

random_forest_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    ))
])

random_forest_model.fit(X_train, y_train)

rf_predictions = random_forest_model.predict(X_test)
rf_probabilities = random_forest_model.predict_proba(X_test)[:, 1]
```

## Gradient Boosting

```python
from sklearn.ensemble import GradientBoostingClassifier

gradient_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    ))
])

gradient_model.fit(X_train, y_train)

gb_predictions = gradient_model.predict(X_test)
```

---

# 8. Handling Class Imbalance

Stroke prediction datasets often contain significantly fewer positive stroke records than negative records.

This creates a class imbalance problem.

A model can achieve high accuracy by predicting the majority class while failing to identify positive cases.

### Potential Strategies

- Class weighting.
- Random oversampling.
- Random undersampling.
- SMOTE.
- Threshold optimization.
- Stratified cross-validation.

## SMOTE Example

```python
from imblearn.over_sampling import SMOTE
from sklearn.pipeline import Pipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier

smote_model = ImbPipeline([
    ("preprocessor", preprocessor),
    ("smote", SMOTE(random_state=42)),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ))
])

smote_model.fit(X_train, y_train)

smote_predictions = smote_model.predict(X_test)
```

SMOTE must be applied only to training folds. The validation and test datasets must retain their original class distributions.

For this mixed dataset, categorical-aware resampling such as SMOTENC may also be worth investigating.

---

# 9. Model Evaluation

In healthcare-related classification, accuracy alone is insufficient.

The evaluation should examine how well the model identifies positive cases and how often it produces false alarms.

### Important Metrics

| Metric | Purpose |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Proportion of positive predictions that are correct |
| Recall / Sensitivity | Proportion of actual positive cases detected |
| Specificity | Proportion of actual negative cases correctly identified |
| F1-Score | Balance between precision and recall |
| ROC-AUC | Ranking performance across thresholds |
| PR-AUC | Precision-recall performance, especially useful for imbalance |
| Confusion Matrix | Distribution of classification outcomes |

## Evaluation Code

```python
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    print("Accuracy:", accuracy_score(y_test, predictions))

    print(
        "Precision:",
        precision_score(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print(
        "Recall:",
        recall_score(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print(
        "F1 Score:",
        f1_score(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print(
        "ROC-AUC:",
        roc_auc_score(y_test, probabilities)
    )

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    return predictions, probabilities
```

## Confusion Matrix

```python
import matplotlib.pyplot as plt
import seaborn as sns

predictions, probabilities = evaluate_model(
    logistic_model,
    X_test,
    y_test
)

cm = confusion_matrix(
    y_test,
    predictions
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Stroke Prediction Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()
```

---

# 10. Model Comparison Architecture

A structured model comparison makes it easier to understand which approach performs best under the same evaluation conditions.

```mermaid
flowchart TD
    A["Processed Training Data"] --> B["Logistic Regression"]
    A --> C["Random Forest"]
    A --> D["Decision Tree"]
    A --> E["Gradient Boosting"]

    B --> F["Evaluation"]
    C --> F
    D --> F
    E --> F

    F --> G["Precision / Recall / F1"]
    F --> H["ROC-AUC / PR-AUC"]
    F --> I["Confusion Matrix"]

    G --> J["Model Comparison"]
    H --> J
    I --> J

    J --> K["Model Selection"]
```

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | To evaluate | To evaluate | To evaluate | To evaluate | To evaluate |
| Decision Tree | To evaluate | To evaluate | To evaluate | To evaluate | To evaluate |
| Random Forest | To evaluate | To evaluate | To evaluate | To evaluate | To evaluate |
| Gradient Boosting | To evaluate | To evaluate | To evaluate | To evaluate | To evaluate |

*No performance results are claimed here. Populate this table after running the models on a held-out test set.*

---

# 11. Prediction Pipeline

Once a model has been trained and evaluated, it can be used to generate predictions for new records.

```python
def predict_stroke_risk(model, patient_data):
    probability = model.predict_proba(
        patient_data
    )[:, 1]

    return {
        "predicted_probability": probability,
        "model_output": model.predict(patient_data)
    }
```

Example input:

```python
new_patient = pd.DataFrame([{
    "gender": "Male",
    "age": 67,
    "hypertension": 1,
    "heart_disease": 1,
    "ever_married": "Yes",
    "work_type": "Private",
    "Residence_type": "Urban",
    "avg_glucose_level": 210.5,
    "bmi": 29.0,
    "smoking_status": "formerly smoked"
}])

result = predict_stroke_risk(
    logistic_model,
    new_patient
)

print(result)
```

The returned probability is a model estimate, not a medically validated individual risk score.

---

# 12. Optional Deployment Architecture

The trained model could be exposed through a REST API using FastAPI.

```mermaid
flowchart TD
    A["User Interface"] --> B["FastAPI Backend"]
    B --> C["Input Validation"]
    C --> D["Preprocessing Pipeline"]
    D --> E["Trained ML Model"]
    E --> F["Prediction Probability"]
    F --> G["API Response"]

    H["Monitoring and Logs"] --> B
    H --> E
```

## Example FastAPI Endpoint

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd

app = FastAPI(
    title="Heart Stroke Prediction API",
    description="Research-only ML prediction service"
)

class PatientInput(BaseModel):
    gender: str
    age: float = Field(ge=0, le=120)
    hypertension: int = Field(ge=0, le=1)
    heart_disease: int = Field(ge=0, le=1)
    ever_married: str
    work_type: str
    Residence_type: str
    avg_glucose_level: float = Field(gt=0)
    bmi: float = Field(gt=0)
    smoking_status: str

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(patient: PatientInput):
    try:
        patient_df = pd.DataFrame([
            patient.model_dump()
        ])

        probability = model.predict_proba(
            patient_df
        )[0][1]

        return {
            "prediction_probability": float(probability),
            "notice": (
                "Research output only. "
                "Not a medical diagnosis."
            )
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Prediction could not be generated"
        ) from error
```

The variable `model` must be loaded from a validated, trained preprocessing-and-model pipeline before starting the API. Production deployment also requires security controls, monitoring, and input validation.

---

# 13. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Imbalanced Learning | Imbalanced-learn |
| Algorithms | Logistic Regression, Random Forest, SVM, Gradient Boosting |
| Feature Engineering | One-Hot Encoding, StandardScaler |
| Model Evaluation | Precision, Recall, F1, ROC-AUC, PR-AUC |
| API Development | FastAPI |
| Development Environment | Jupyter Notebook |

---

# 14. Installation and Setup

## Prerequisites

- Python 3.9+
- pip
- Git
- Jupyter Notebook

## Clone Repository

```bash
git clone https://github.com/Hazrat-Ali9/Heart-Stroke-Prediction.git

cd Heart-Stroke-Prediction
```

## Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn
pip install scikit-learn imbalanced-learn
pip install fastapi uvicorn jupyter
```

## Dataset Setup

Download the dataset from:

https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset

Place the CSV file in the project directory:

```text
Heart-Stroke-Prediction/
│
├── data/
│   └── healthcare-dataset-stroke-data.csv
│
├── notebooks/
│   └── Heart_Stroke_Prediction.ipynb
│
├── src/
├── README.md
└── requirements.txt
```

## Run Jupyter Notebook

```bash
jupyter notebook
```

---

# 15. Recommended Repository Architecture

For a scalable and maintainable implementation, the project can evolve into the following structure:

```text
Heart-Stroke-Prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   └── 03_model_training.ipynb
│
├── src/
│   ├── data/
│   │   └── load_data.py
│   │
│   ├── preprocessing/
│   │   └── preprocess.py
│   │
│   ├── features/
│   │   └── feature_engineering.py
│   │
│   ├── models/
│   │   ├── train.py
│   │   └── predict.py
│   │
│   ├── evaluation/
│   │   └── evaluate.py
│   │
│   └── api/
│       └── main.py
│
├── tests/
│   ├── test_preprocessing.py
│   └── test_prediction.py
│
├── models/
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

# 16. Responsible AI and Limitations

Machine Learning predictions in healthcare require careful interpretation.

Important limitations include:

1. **Dataset Bias:** The dataset may not represent every population or healthcare environment.
2. **Class Imbalance:** A model may perform poorly on the minority stroke class despite high accuracy.
3. **Correlation vs. Causation:** Feature associations do not prove medical causality.
4. **Model Calibration:** Predicted probabilities may not reflect actual event probabilities.
5. **External Validation:** A model must be tested on independent and representative datasets.
6. **Clinical Oversight:** Medical decisions require qualified healthcare professionals.
7. **Privacy:** Patient information must be handled with appropriate data protection measures.

This repository is intended for educational experimentation and research, not clinical use.

---

# 17. Future Improvements

- [ ] Complete exploratory data analysis.
- [ ] Build reusable preprocessing pipelines.
- [ ] Compare multiple classification algorithms.
- [ ] Apply class imbalance handling.
- [ ] Perform stratified cross-validation.
- [ ] Optimize classification thresholds.
- [ ] Evaluate probability calibration.
- [ ] Add feature importance and explainability.
- [ ] Introduce SHAP-based model interpretation.
- [ ] Build a FastAPI prediction service.
- [ ] Add a responsive web interface.
- [ ] Implement automated testing.
- [ ] Add Docker support.
- [ ] Develop a CI/CD workflow.
- [ ] Document responsible AI and validation requirements.

---

# 18. References

1. [Healthcare Dataset Stroke Data — Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset)
2. [Scikit-learn Documentation](https://scikit-learn.org/stable/)
3. [Pandas Documentation](https://pandas.pydata.org/docs/)
4. [NumPy Documentation](https://numpy.org/doc/)
5. [Imbalanced-learn Documentation](https://imbalanced-learn.org/stable/)
6. [FastAPI Documentation](https://fastapi.tiangolo.com/)

---

# Author

**Hazrat Ali**

Software Engineer | Full-Stack Developer | AI/ML Researcher

Interested in Machine Learning, Artificial Intelligence, Data Science, and building practical software solutions.

### Connect With Me

- **GitHub:** [@Hazrat-Ali9](https://github.com/Hazrat-Ali9)
- **Portfolio:** [hazratali.dev](https://hazratali.dev/)
- **LinkedIn:** [Hazrat Ali](https://www.linkedin.com/in/hazratali9/)
- **Kaggle:** [hazratali9](https://www.kaggle.com/hazratali9)
- **LeetCode:** [Hazrat-Ali9](https://leetcode.com/u/Hazrat-Ali9/)

---

## Support the Project

If you find this project useful for learning Machine Learning and healthcare analytics, consider giving the repository a ⭐.
