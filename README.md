# Customer Churn Prediction Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Frontend](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Algorithm](https://img.shields.io/badge/Model-Random%20Forest-228B22)
![Dataset](https://img.shields.io/badge/Dataset-Telco%20Customer%20Churn-4479A1)
![License](https://img.shields.io/badge/License-MIT-10B981)

## Overview

Customer Churn Prediction is a machine learning project developed to estimate whether a telecom customer is likely to discontinue their subscription.

The project uses the Telco Customer Churn dataset and applies machine learning techniques to identify customer churn patterns. A Random Forest Classifier is used as the selected prediction model.

A Streamlit application provides an interactive interface where users can enter customer information and receive a churn prediction.

## Project Objectives

- Analyse customer information and identify churn patterns.
- Perform data preprocessing and feature encoding.
- Handle class imbalance using SMOTE.
- Train and compare multiple machine learning algorithms.
- Evaluate model performance using classification metrics.
- Build an interactive Streamlit application for customer churn prediction.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualisation |
| Seaborn | Exploratory data analysis |
| Scikit-learn | Machine learning and evaluation |
| Imbalanced-learn | SMOTE class balancing |
| XGBoost | Model comparison |
| Streamlit | Interactive frontend |
| Jupyter Notebook | Model development and experimentation |

## Machine Learning Workflow

1. Load and explore the Telco Customer Churn dataset.
2. Remove unnecessary customer identifiers.
3. Convert `TotalCharges` into a numerical feature.
4. Encode categorical variables using Label Encoding.
5. Separate independent variables and the target variable.
6. Split the dataset into training and testing sets.
7. Apply SMOTE to balance the training data.
8. Train and compare Decision Tree, Random Forest and XGBoost classifiers.
9. Evaluate the models using classification metrics.
10. Use Random Forest for customer churn prediction.

## Selected Model

**Random Forest Classifier**

The original notebook reported the following test accuracy:

**77.86%**

The classification report for the selected model showed:

| Class | F1-score |
|---|---:|
| No Churn | 0.85 |
| Churn | 0.58 |

These are results reported by the original notebook, not a guarantee of performance on every retrained model.

## Streamlit Application

The application includes:

- Customer information input form.
- Tenure and billing information.
- Customer relationship details.
- Contract and internet service selection.
- Payment method selection.
- Churn prediction result.
- Churn and retention probability display.
- Customer risk category.
- Basic retention suggestions.
- Model training option using the dataset CSV.

**Prediction modes:**

- **Live Model:** Uses the trained Random Forest model and saved preprocessing encoders.
- **Preview Mode:** Uses a simple rule-based heuristic when trained model files are unavailable. Preview estimates are not machine learning predictions.

Some customer features are assigned fixed default values in the current interface rather than being independently configurable. Refer to `app.py` for the exact input assumptions.

## Project Structure

```text
Customer-Churn-Prediction/
│
├── app.py
├── Customer_Churn_Prediction_using_ML.ipynb
├── requirements.txt
├── requirements-notebook.txt
├── README.md
├── LICENSE
├── .gitignore
│
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── SECURITY.md
├── CHANGELOG.md
│
├── .github/
│   ├── ISSUE_TEMPLATE/
│   ├── workflows/
│   └── PULL_REQUEST_TEMPLATE.md
│
└── assets/
    └── screenshots/
```

Generated model files and the dataset are not included in the repository by default.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ravishcodes/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

Open the local Streamlit URL displayed in your terminal.

## Dataset and Model Setup

The application requires the Telco Customer Churn CSV dataset:

`WA_Fn-UseC_-Telco-Customer-Churn.csv`

If the trained model files are unavailable:

1. Run the Streamlit application.
2. Open the model training section.
3. Upload the dataset CSV.
4. Click **Train & Save Model**.
5. The application generates:

```text
customer_churn_model.pkl
encoders.pkl
```

These files are generated locally and are excluded from Git.

## Running the Jupyter Notebook

To install the additional notebook dependencies:

```bash
pip install -r requirements-notebook.txt
```

Launch Jupyter:

```bash
jupyter notebook
```

Open `Customer_Churn_Prediction_using_ML.ipynb` to explore the original analysis, preprocessing, model training and evaluation.



## Limitations

- Some customer attributes are currently assigned fixed values by the frontend.
- Preview Mode uses a heuristic rather than a trained machine learning model.
- Model predictions depend on the quality and distribution of the training dataset.
- The reported notebook accuracy may differ after retraining or changes in the environment.
- The project is intended for academic and educational use.

## Future Improvements

- Allow users to enter all customer features.
- Add additional model evaluation visualisations.
- Improve feature engineering and hyperparameter tuning.
- Add model explainability using feature importance or SHAP.
- Deploy the Streamlit application online.

## Author

**Ravish Aggarwal**

B.Tech CSE (AI/ML)  
Bennett University

GitHub: [@ravishcodes](https://github.com/ravishcodes)

LinkedIn: [Ravish Aggarwal](https://www.linkedin.com/in/ravish-aggarwal/)

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.
