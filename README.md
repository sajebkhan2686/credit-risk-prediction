# Credit Risk Prediction

Predicting loan default on the [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) dataset (307,511 applications, 8% default rate).

I built features from the application data and from previous loan payments, compared Logistic Regression with LightGBM, and used SHAP to explain the predictions. There is also a small Streamlit app to score a new applicant.

## Results (test set, 61,503 applicants)

| Model | AUC | Gini | KS |
|---|---|---|---|
| Logistic Regression | 0.738 | 0.476 | 0.355 |
| LightGBM | 0.768 | 0.536 | 0.401 |

If the riskiest 20% of applicants are declined, LightGBM catches 54% of the defaulters, and the default rate of approved loans drops from 8.1% to 4.6%.

The main drivers are the external credit scores, late payments on previous loans, employment length and age.

## Features

- Ratios: credit / income, annuity / income, credit / annuity
- External scores (EXT_SOURCE 1-3 and their mean)
- From previous loan payments: number of payments, % paid late, % late in the last 12 months, max days late
- Basic applicant info: age, years employed, children, region rating, car, education

## Files

- `credit_risk_lite.ipynb`: the full analysis (cleaning, features, EDA, models, evaluation, SHAP)
- `app.py`: Streamlit app
- `model.joblib`: the saved LightGBM model

## How to run

```
pip install -r requirements.txt
```
Download `application_train.csv` and `installments_payments.csv` from Kaggle into a `data/` folder, run the notebook, then:
```
streamlit run app.py
```

## Next steps

- Add the bureau data (loans at other lenders)
- Tune LightGBM
- Check calibration
- Validate on a later time period instead of a random split
