# Advanced Car Insurance Cost Predictor

**Author:** Laura Okeke | **Grade:** 10th Grade
## Project Overview & Business Problem
Car insurance providers rely on accurate risk profiling to price policies fairly, pricing too high loses customers, while pricing too low leads to major claim losses.

The objective of this project is to build an end-to-end machine learning pipeline in Python that predicts an individual's annual car insurance cost based on demographic, behavioral, and vehicle risk factors (such as age, smoking status, driving history, annual mileage, and vehicle type).

## Key Findings & Customizations
While developing this predictor, I adapted an AI-generated template that was originally built for **health and life insurance** to focus strictly on auto insurance risk modeling:

* **Domain Refactoring & Feature Removal:** Because the original starter model was designed for health insurance, I removed health-specific metrics like BMI, medical history, and life expectancy, retained `smoker` status as a general lifestyle risk proxy, introduced auto-specific features (`annual_mileage`, `past_accidents`, `vehicle_type`, and a young-driver age risk curve) so the model strictly evaluated factors relevant to car coverage.

* **Data Troubleshooting & Synthetic Dataset Creation:** When attempting to load the Kaggle auto insurance input (`starter-car-insurance-claim-data`), the attached directory only contained notebook output files (`.html`, `.json`, and `.png`) rather than a raw `.csv` spreadsheet. To resolve this and keep the project clean, I removed the unusable Kaggle input along with the default file-lookup starter code, and replaced it with a custom 1,000-row synthetic auto insurance dataset generated in Python (`pandas`/`numpy`) modeled on realistic driver and vehicle attributes.

* **Smart Feature Engineering:** Created two custom features - `is_young_driver`  (under age 25) and `mileage_accident_interaction` - and ran a Welch's T-Test ($p = 2.82 \times 10^{-4}$) confirming statistically significant cost differences between smoker and non-smoker groups.

* **Behavioral Risk Discovery:** Feature importance analysis from the Random Forest model showed that my engineered `mileage_accident_interaction` feature was the #1 split driver (acting as a strong combined proxy for accident history and mileage), followed by `age` at #2 and `past_accidents` at #3.

* **Model Troubleshooting & Configuration:** After encountering import issues with an external model package, I built and compared two `scikit-learn` pipelines: a **Ridge Regularized Regression** model (`alpha=1.0`) and a **Random Forest Regressor** (`n_estimators=100`, `max_depth=10`). Ridge Regression achieved an **$R^2$ score of 0.96**, and the lowest error (**MAE: $97.24**, **RMSE: $128.58**) compared to Random Forest (**$R^2$: 0.94**, **MAE: $113.39**, **RMSE: $148.60**).

## Dataset
* **Original Target Input:** `starter-car-insurance-claim-data` on [Kaggle](https://kaggle.com) - contained rendered notebook files without an accessible `.csv` data table, so it was removed from the notebook environment.

* **Final Dataset Used:** A 1,000-row synthetic auto insurance dataset generated in Python (`age`, `gender`, `annual_mileage`, `past_accidents`, `smoker`, `vehicle_type`, and `charges`) with zero missing values.

## Methodology 
1. **Data Generation & Cleaning:** Removed the broken input reference, generated the synthetic auto dataset using `numpy` and `pandas`, and verified zero missing values across all columns.

2. **Exploratory Data Analysis (EDA):** Plotted cost distributions and age-vs-charge scatter stratifications, and validated risk-group difference using Welch's T-Test.

3. **Feature Engineering & Model Training:** Engineered `is_young_driver` and `mileage_accident_interaction`, scaled numeric features, one-hot encoded categorical variables, and trained Ridge Regression and Random Forest models on an 80/20 train/test split.

4. **Evaluation & Interpretability:** Compared models using $R^2$, MAE, and RMSE, and plotted the top 10 feature drivers.

## Files in This Repository
* `Car-Insurance-Cost-Predictor.ipynb`: Complete Kaggle Jupyter Notebook containing data generation, preprocessing, visualizations, and model training code.

* `README.md`: Project documentation and methodology overview.

## Acknowledgments & Tools
* **Environment:** Built and executed in a Kaggle Jupyter Notebook using Python (`pandas`, `numpy`, `scipy`, `scikit-learn`, `seaborn`, `matplotlib`).

* **Development Note:** AI assistance was used to generate the initial health-insurance template, the synthetic auto insurance dataset (after removing the unusable Kaggle input), and model implementation workarounds after package import errors. **Because I am a 10th-grade student still learning Python and machine learning, I also used AI to walk me through the code while I adapted the project focus to car insurance, ran the notebook in Kaggle, and reviewed the results.**



