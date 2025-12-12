# Kaggle House Price Prediction – Cognetix

This repository contains a full end‑to‑end solution for the Kaggle House Prices: Advanced Regression Techniques problem, including data cleaning, feature engineering, model training and evaluation in a single Jupyter notebook.

## Project Overview

- Dataset: Kaggle “House Prices: Advanced Regression Techniques” (train and test CSV files with 81 features).  
- Goal: Predict the sale price of residential homes using structured housing features.  
- Techniques: Missing‑value imputation, feature selection, one‑hot encoding, scaling and regularization, and gradient boosting.

The main notebook is:  
- `Kaggle-HousePricePred-Cognetix-1.ipynb`

## Data and Preprocessing

- Loaded `train.csv` and `test.csv` into Pandas DataFrames.  
- Dropped high‑missingness or low‑information columns (e.g. `Alley`, `PoolQC`, `Fence`, `MiscFeature`, and some ID‑like columns).  
- Filled numerical missing values with mean and categorical missing values with mode for both train and test. [file:21]  
- Concatenated train and test into a single `finalhouse` DataFrame to apply consistent preprocessing and one‑hot encoding, then split back to train (`houseTrain`) and test (`houseTest`). [file:21]  
- Performed one‑hot encoding on key categorical features (zoning, street, lot shape, neighborhood, basement and garage categories, etc.), then removed duplicate columns. [file:21]

## Modeling

- Target variable: `SalePrice`.  
- Features: All engineered numeric and one‑hot‑encoded columns after preprocessing. [file:21]  
- Split:
  - `X_train`: all features in `houseTrain` except `SalePrice`  
  - `y_train`: `houseTrain['SalePrice']`  
  - `houseTest`: all test features without `SalePrice` [file:21]

Models explored:

- **Ridge Regression**
  - Used `StandardScaler` to scale features.  
  - Performed grid search over `alpha` values (e.g. 0.1, 1.0, 10.0, 50.0, 100.0) with 5‑fold cross‑validation and negative RMSE as the scoring metric. [file:21]

- **XGBoost Regressor**
  - Applied randomized search over hyperparameters such as `learning_rate`, `max_depth`, `n_estimators`, `subsample`, `colsample_bytree`, `reg_alpha`, and `reg_lambda`.  
  - Used `RandomizedSearchCV` with 5‑fold cross‑validation and negative RMSE scoring to find the best model. [file:21]

## Evaluation

- Computed cross‑validated RMSE and R² on the training data for the best XGBoost model using out‑of‑fold predictions (`cross_val_predict`).  
- Achieved approximately:
  - CV RMSE: around 29,000 (house prices are in dollars)  
  - CV R²: around 0.86, indicating that the model explains a large proportion of the variance in `SalePrice`. [file:21]

The notebook also includes regression plots of key numeric features versus `SalePrice` to visualize relationships and check model assumptions. [file:21]

## How to Run

1. Clone the repository:
