# House Prices: Advanced Regression Techniques 

## Project Overview
This project is part of the famous Kaggle competition: **[House Prices - Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)**. The goal is to predict the final price of residential homes in Ames, Iowa, using an extensive set of explanatory variables (79 features) detailing nearly every aspect of the homes. 

This repository contains my end-to-end machine learning pipeline, focusing on exploratory data analysis (EDA), robust handling of categorical features, and training advanced Gradient Boosting tree models (XGBoost and CatBoost).

## Dataset
*   **train.csv**: The training set (1460 rows, 81 columns) used to train the model. Includes the target variable `SalePrice`.
*   **test.csv**: The test set (1459 rows, 80 columns) used for out-of-sample predictions to submit to Kaggle.
*   **data_description.txt**: An intricate text file outlining the meaning and categories of all 79 feature columns.

## Tech Stack
*   **Python:** Main programming language.
*   **Pandas & NumPy:** For data manipulation, numerical calculations, and feature preprocessing.
*   **Matplotlib & Seaborn:** For data visualization.
*   **Scikit-Learn:** For data splitting (`train_test_split`) and model evaluation (`mean_squared_error`).
*   **XGBoost & CatBoost:** State-of-the-art gradient boosting frameworks used for regression.

## Project Pipeline

### 1. Exploratory Data Analysis (EDA)
*   Visualized the target variable (`SalePrice`) distribution using a density plot.
*   Generated histograms across all numerical features to spot skewness and scale differences.
*   Constructed a **Correlation Matrix** to identify variables that highly dictating the variance in house prices. Applied a custom Pandas style function to categorize relationships visually into 'Strong', 'Medium', and 'Weak' correlations.

### 2. Data Preprocessing
*   **Categorical Conversion:** Since XGBoost relies on `enable_categorical=True` and CatBoost inherently maps text columns, we explicitly cast all string (`object`) variables as PyData `category` dtypes.
*   **Missing Values:** Adapted a missing value injection strategy for non-numeric columns (`fillna('Missing')`) so that models like CatBoost can safely utilize sparse features.
*   **Irrelevant Features:** Dropped arbitrary indentifiers like `Id` to avoid confusing the models.

### 3. Model Training & Evaluation
*   **Data Splitting:** Extracted a 30% unseen testing/validation split (`random_state=42`).
*   **XGBoost Regressor:**
    *   Set to 1000 estimators at a learning rate of 0.05 and max depth of 5.
    *   Achieved an initial validation RMSE hovering around **~$24,500**.
    *   Extracted the **Top 15 Most Important Features driving SalePrice** using XGBoost's built-in Gain plot.
*   **CatBoost Regressor:** 
    *   Explored CatBoost using 500 iterations at a learning rate of 0.05.
    *   Leveraged CatBoost's `cat_features` parameter to natively handle the high cardinality of real-estate features in categorical formats without relying on heavy One-Hot-Encoding.

### 4. Kaggle Submission
*   Transformed the `test.csv` data using strict category enforcement to prevent index mismatch issues against the training environment.
*   Generated `submission_xgboost.csv` output matching Kaggle's submission guidelines.

## How to Run
1. Make sure you have python dependencies installed: `pip install pandas numpy matplotlib seaborn scikit-learn xgboost catboost`
2. Open `House_prices2.ipynb` in Jupyter Notebook or VS Code.
3. Run the cells consecutively to perform the data preprocessing, model training, and generate the final Kaggle submission!
