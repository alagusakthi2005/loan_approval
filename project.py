mport pandas as pd
import numpy as np
import seaborn [5]
21s
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from google.colab import files
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import gradio as gr


uploaded = files.upload()
df = pd.read_csv('loan_approval_dataset.csv')  


df.columns = df.columns.str.strip()


df.rename(columns={
    'income_annum': 'ApplicantIncome',
    'loan_amount': 'LoanAmount',
    'loan_term': 'Loan_Amount_Term',
    'cibil_score': 'Credit_History',
    'loan_status': 'Loan_Status' # Consistent naming for target
}, inplace=True)


print("First 5 rows:")
print(df.head())

print("\nShape:", df.shape)
print("Columns:", df.columns.tolist())
print("\nDataset info:")
df.info()

print("\nMissing values:\n", df.isnull().sum())
print("Duplicate rows:", df.duplicated().sum())

numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])


sns.countplot(x='Loan_Status', data=df)
plt.title("Loan Approval Distribution")
plt.show()

sns.scatterplot(x='ApplicantIncome', y='LoanAmount', hue='Loan_Status', data=df)
plt.title("Income vs Loan Amount by Approval Status")
plt.show()

df['Loan_Status'] = df['Loan_Status'].str.strip().map({'Approved': 1, 'Rejected': 0})
df.dropna(subset=['Loan_Status'], inplace=True)
df['Loan_Status'] = df['Loan_Status'].astype(int)


categorical_features_for_dummies = ['education', 'self_employed']
for col in categorical_features_for_dummies:
    df[col] = df[col].str.strip()
df_encoded = pd.get_dummies(df, columns=categorical_features_for_dummies, drop_first=True)


X = df_encoded.drop(['Loan_Status', 'loan_id'], axis=1)
y = df_encoded['Loan_Status']


[9]
56s
        'ApplicantIncome': applicant_income,
        'LoanAmount': loan_amount,
        'Loan_Amount_Term': loan_term,
        'Credit_History': credit_history,
        'residential_assets_value': residential_assets_value,
        'commercial_assets_value': commercial_assets_value,
        'luxury_assets_value': luxury_assets_value,
        'bank_asset_value': bank_asset_value,
        'education_Not Graduate': education_not_graduate,
        'self_employed_Yes': self_employed_yes

as sns
import matplotlib.pyplot as plt

from google.colab import files
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import gradio as gr


uploaded = files.upload()
df = pd.read_csv('loan_approval_dataset.csv')  


df.columns = df.columns.str.strip()


df.rename(columns={
    'income_annum': 'ApplicantIncome',
    'loan_amount': 'LoanAmount',
    'loan_term': 'Loan_Amount_Term',
    'cibil_score': 'Credit_History',
    'loan_status': 'Loan_Status' 
}, inplace=True)


print("First 5 rows:")
print(df.head())

print("\nShape:", df.shape)
print("Columns:", df.columns.tolist())
print("\nDataset info:")
df.info()

print("\nMissing values:\n", df.isnull().sum())
print("Duplicate rows:", df.duplicated().sum())

numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

df['Loan_Status'] = df['Loan_Status'].str.strip().map({'Approved': 1, 'Rejected': 0})
df.dropna(subset=['Loan_Status'], inplace=True)
df['Loan_Status'] = df['Loan_Status'].astype(int)


sns.countplot(x='Loan_Status', data=df)
plt.title("Loan Approval Distribution")
plt.show()

sns.scatterplot(x='ApplicantIncome', y='LoanAmount', hue='Loan_Status', data=df)
plt.title("Income vs Loan Amount by Approval Status")
plt.show()

categorical_features_for_dummies = ['education', 'self_employed']
for col in categorical_features_for_dummies:
    df[col] = df[col].str.strip()
df_encoded = pd.get_dummies(df, columns=categorical_features_for_dummies, drop_first=True)


X = df_encoded.drop(['Loan_Status', 'loan_id'], axis=1)
y = df_encoded['Loan_Status']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)


model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

dummy_applicant_data = pd.DataFrame(columns=X.columns)
new_applicant_values = {
    'no_of_dependents': 2,
    'ApplicantIncome': 5000000,
    'LoanAmount': 10000000,
    'Loan_Amount_Term': 360,
    'Credit_History': 700,
    'residential_assets_value': 1000000,
    'commercial_assets_value': 500000,
    'luxury_assets_value': 2000000,
    'bank_asset_value': 800000,
    'education_Not Graduate': 0,
    'self_employed_Yes': 0
}
for col in X.columns:
    if col not in new_applicant_values:
        new_applicant_values[col] = 0

new_df = pd.DataFrame([new_applicant_values], columns=X.columns)

new_scaled = scaler.transform(new_df)
prediction = model.predict(new_scaled)

print("✅ Predicted Loan Status:", "Approved" if prediction[0]==1 else "Rejected")


def predict_loan(no_of_dependents, applicant_income, loan_amount, loan_term, credit_history,
                 residential_assets_value, commercial_assets_value, luxury_assets_value, bank_asset_value,
                 education_not_graduate, self_employed_yes):

    input_df = pd.DataFrame([{
        'no_of_dependents': no_of_dependents,
        'ApplicantIncome': applicant_income,
        'LoanAmount': loan_amount,
        'Loan_Amount_Term': loan_term,
        'Credit_History': credit_history,
        'residential_assets_value': residential_assets_value,
        'commercial_assets_value': commercial_assets_value,
        'luxury_assets_value': luxury_assets_value,
        'bank_asset_value': bank_asset_value,
        'education_Not Graduate': education_not_graduate,
        'self_employed_Yes': self_employed_yes
    }], columns=X.columns)

    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)

    return "Approved" if prediction[0]==1 else "Rejected"

inputs = [
    gr.Number(label="Number of Dependents"),
    gr.Number(label="Applicant Income"),
    gr.Number(label="Loan Amount"),
    gr.Number(label="Loan Amount Term"),
    gr.Number(label="Credit History (CIBIL Score)"),
    gr.Number(label="Residential Assets Value"),
    gr.Number(label="Commercial Assets Value"),
    gr.Number(label="Luxury Assets Value"),
    gr.Number(label="Bank Asset Value"),
    gr.Number(label="Education: Not Graduate (0=Graduate, 1=Not Graduate)"),
    gr.Number(label="Self Employed: Yes (0=No, 1=Yes)")
]

output = gr.Textbox(label="Predicted Loan Status")

gr.Interface(
    fn=predict_loan,
    inputs=inputs,
    outputs=output,
    title="🏦 Loan Approval Predictor",
    description="Predict loan approval status using ML"
).launch()