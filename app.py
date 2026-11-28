# Simple Streamlit app for the credit risk model.
# Run the notebook first (it creates model.joblib), then: streamlit run app.py

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import streamlit as st

saved = joblib.load('model.joblib')
model = saved['model']
features = saved['features']
med = saved['medians']

st.title('Credit Risk Prediction')
st.write('Enter applicant details to get the probability of default (LightGBM model).')

st.subheader('Applicant details')
col1, col2 = st.columns(2)
income = col1.number_input('Annual income', value=int(med['AMT_INCOME_TOTAL']), step=10000)
credit = col2.number_input('Loan amount', value=int(med['AMT_CREDIT']), step=10000)
annuity = col1.number_input('Yearly instalment', value=int(med['AMT_ANNUITY']), step=1000)
age = col2.slider('Age', 21, 69, int(med['AGE_YEARS']))
employed = col1.slider('Years employed', 0.0, 40.0, round(med['EMPLOYED_YEARS'], 1))
children = col2.slider('Children', 0, 6, 0)
region = col1.selectbox('Region rating (1 = best)', [1, 2, 3], index=1)
owns_car = col2.checkbox('Owns a car')
higher_edu = col1.checkbox('Higher education')
revolving = col2.checkbox('Revolving loan')

st.subheader('External scores (0 to 1)')
ext1 = st.slider('EXT_SOURCE_1', 0.0, 1.0, round(med['EXT_SOURCE_1'], 2))
ext2 = st.slider('EXT_SOURCE_2', 0.0, 1.0, round(med['EXT_SOURCE_2'], 2))
ext3 = st.slider('EXT_SOURCE_3', 0.0, 1.0, round(med['EXT_SOURCE_3'], 2))

st.subheader('Previous loan payments')
inst_count = st.number_input('Number of past payments', value=int(med['INST_COUNT']))
late_pct = st.slider('% of payments late', 0, 100, 0)
late_pct_12m = st.slider('% late in last 12 months', 0, 100, 0)
max_late = st.slider('Max days late', 0, 120, 0)

# build the same features as in the notebook
row = {
    'AMT_INCOME_TOTAL': income,
    'AMT_CREDIT': credit,
    'AMT_ANNUITY': annuity,
    'CNT_CHILDREN': children,
    'AGE_YEARS': age,
    'EMPLOYED_YEARS': employed,
    'REGION_RATING_CLIENT_W_CITY': region,
    'OWNS_CAR': int(owns_car),
    'IS_REVOLVING_LOAN': int(revolving),
    'HIGHER_EDUCATION': int(higher_edu),
    'EXT_SOURCE_1': ext1,
    'EXT_SOURCE_2': ext2,
    'EXT_SOURCE_3': ext3,
    'EXT_SOURCE_MEAN': (ext1 + ext2 + ext3) / 3,
    'CREDIT_INCOME_RATIO': credit / income,
    'ANNUITY_INCOME_RATIO': annuity / income,
    'CREDIT_TERM': credit / annuity,
    'INST_COUNT': inst_count,
    'INST_LATE_RATIO': late_pct / 100,
    'INST_MAX_DAYS_LATE': max_late,
    'INST_LATE_RATIO_12M': late_pct_12m / 100,
}
if inst_count == 0:  # no payment history -> these are unknown
    row['INST_LATE_RATIO'] = row['INST_MAX_DAYS_LATE'] = row['INST_LATE_RATIO_12M'] = np.nan

X = pd.DataFrame([row])[features]
prob = model.predict_proba(X)[0, 1]

st.subheader('Result')
st.metric('Probability of default', f'{prob:.1%}')

# approve below 5%, decline above 12% (about the riskiest 20% in the test set)
if prob < 0.05:
    st.success('Approve')
elif prob < 0.12:
    st.warning('Manual review')
else:
    st.error('Decline')

st.subheader('Top factors')
explainer = shap.TreeExplainer(model)
sv = pd.Series(explainer(X).values[0], index=features)
top = sv.reindex(sv.abs().sort_values().index).tail(8)

fig, ax = plt.subplots()
top.plot(kind='barh', ax=ax, color=['tab:red' if v > 0 else 'tab:green' for v in top])
ax.set_xlabel('SHAP value (red = increases risk, green = decreases risk)')
st.pyplot(fig)
