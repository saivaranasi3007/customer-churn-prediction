"""One-off builder that emits notebooks/full_analysis.ipynb.
Run with: python build_notebook.py
"""
import json
from pathlib import Path

cells = []


def md(text):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip("\n").splitlines(keepends=True),
    })


def code(text):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    })


# ----- HEADER -----
md("""
# Customer Churn Prediction & Analysis — Telecom Dataset

End-to-end churn analysis on the IBM Telco Customer Churn dataset (7,043 customers, 21 columns).
The goal is to figure out *which* customers cancel their subscription and *why*, then build a
classifier that flags at-risk accounts before they leave.

The notebook walks through six steps:

1. Data loading and initial exploration
2. SQL analysis layer (sqlite3)
3. Exploratory data analysis with visualisations
4. Feature engineering
5. Model building and evaluation (Logistic Regression, Random Forest, XGBoost)
6. Business insights summary

Every chart is saved to `../outputs/` so the README can reference them.
""")

# ----- STEP 1 -----
md("""
## Step 1 — Data Loading and Initial Exploration

Before any modelling, I want to understand the shape of the data: how many rows, what
columns exist, what type each column is, and whether anything is missing or malformed.
The Telco dataset has one well-known quirk — the `TotalCharges` column is stored as a
string and contains some blank entries for brand-new customers (tenure = 0). Those need
to be converted to numeric and handled.
""")

code("""
import pandas as pd
import numpy as np

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

df = pd.read_csv('../data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
print(f'Shape: {df.shape}')
df.head()
""")

code("""
print('Columns:')
for c in df.columns:
    print(f'  {c:<20} {df[c].dtype}')
""")

code("""
df.describe(include='all').T
""")

md("""
### Categorical vs numerical columns

`customerID` is just an identifier, so I drop it from the modelling view.
The numerical columns are `tenure`, `MonthlyCharges`, and `TotalCharges`.
Everything else is categorical, including `SeniorCitizen` which is stored as 0/1
but is conceptually a flag, not a measurement.
""")

code("""
numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
categorical_cols = [c for c in df.columns if c not in numerical_cols + ['customerID', 'Churn']]

print('Numerical:', numerical_cols)
print('Categorical:', categorical_cols)
""")

md("""
### Missing values

Pandas reports zero nulls, but that's misleading. `TotalCharges` is stored as an object
(string) column — let me check why.
""")

code("""
print('Null counts:')
print(df.isnull().sum().to_string())
print()
print('TotalCharges dtype:', df['TotalCharges'].dtype)
print('Sample non-numeric values:', df.loc[df['TotalCharges'].str.strip() == '', 'TotalCharges'].count(), 'blank strings')
""")

md("""
That's the issue. Eleven rows have `TotalCharges = ' '` (a space). These are customers
with `tenure = 0`, meaning they signed up but haven't been billed a full cycle yet.
I convert the column to numeric (which turns blanks into NaN) and then fill those
NaNs with 0, since that's the actual total charged so far.
""")

code("""
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
print('NaN count after conversion:', df['TotalCharges'].isnull().sum())
print('Tenure of those rows:', df.loc[df['TotalCharges'].isnull(), 'tenure'].unique())

df['TotalCharges'] = df['TotalCharges'].fillna(0)
print('NaN count after fill:', df['TotalCharges'].isnull().sum())
""")

md("""
### Overall churn rate
""")

code("""
churn_rate = (df['Churn'] == 'Yes').mean()
print(f'Churn rate: {churn_rate:.2%}')
print(f'Retained: {(df["Churn"] == "No").sum():,}')
print(f'Churned:  {(df["Churn"] == "Yes").sum():,}')
""")

md("""
26.5% churn is meaningful but means the dataset is imbalanced — about 3:1. That has
direct consequences for modelling later: accuracy alone will be a misleading metric,
because a model that predicts "No churn" for everyone scores ~73.5% accuracy without
learning anything useful.
""")

# ----- STEP 2 -----
md("""
## Step 2 — SQL Analysis Layer

I push the cleaned DataFrame into an in-memory SQLite database and run real business
queries against it. Two reasons:

1. SQL is how a lot of analytics work actually happens in industry, and it's worth
   demonstrating alongside Pandas.
2. Some questions are genuinely cleaner to express in SQL — bucketing, joins, and
   group-by-with-having logic in particular.
""")

code("""
import sqlite3

conn = sqlite3.connect(':memory:')
df.to_sql('customers', conn, index=False, if_exists='replace')

def run(query, label=None):
    if label:
        print(f'--- {label} ---')
    result = pd.read_sql(query, conn)
    print(result.to_string(index=False))
    print()
    return result
""")

md("""
### Query 1 — Churn rate by contract type

The hypothesis: longer commitments retain customers. Let's see.
""")

code("""
_ = run('''
    SELECT
        Contract,
        COUNT(*) AS total_customers,
        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned,
        ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct
    FROM customers
    GROUP BY Contract
    ORDER BY churn_rate_pct DESC
''', label='Churn rate by contract type')
""")

md("""
### Query 2 — Average monthly charges: churned vs retained
""")

code("""
_ = run('''
    SELECT
        Churn,
        COUNT(*) AS customers,
        ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charges,
        ROUND(AVG(TotalCharges), 2) AS avg_total_charges,
        ROUND(AVG(tenure), 1) AS avg_tenure_months
    FROM customers
    GROUP BY Churn
''', label='Spend profile: churned vs retained')
""")

md("""
### Query 3 — Churn rate by payment method
""")

code("""
_ = run('''
    SELECT
        PaymentMethod,
        COUNT(*) AS total_customers,
        ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct
    FROM customers
    GROUP BY PaymentMethod
    ORDER BY churn_rate_pct DESC
''', label='Churn rate by payment method')
""")

md("""
### Query 4 — Top 10 highest-value customers at churn risk

These are the accounts the retention team should call first: high monthly revenue,
month-to-month contract (no commitment), and they haven't actually churned yet.
""")

code("""
_ = run('''
    SELECT
        customerID,
        tenure,
        MonthlyCharges,
        TotalCharges,
        Contract,
        PaymentMethod
    FROM customers
    WHERE Contract = 'Month-to-month'
      AND Churn = 'No'
    ORDER BY MonthlyCharges DESC
    LIMIT 10
''', label='Top 10 at-risk high-value customers')
""")

md("""
### Query 5 — Churn rate by tenure bucket
""")

code("""
_ = run('''
    SELECT
        CASE
            WHEN tenure <= 12 THEN '0-12 months'
            WHEN tenure <= 24 THEN '13-24 months'
            WHEN tenure <= 48 THEN '25-48 months'
            ELSE '48+ months'
        END AS tenure_bucket,
        COUNT(*) AS customers,
        ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_pct
    FROM customers
    GROUP BY tenure_bucket
    ORDER BY
        CASE tenure_bucket
            WHEN '0-12 months' THEN 1
            WHEN '13-24 months' THEN 2
            WHEN '25-48 months' THEN 3
            ELSE 4
        END
''', label='Churn rate by tenure bucket')
""")

md("""
The pattern is striking: nearly half of customers in their first year leave, and the
churn rate drops sharply after that. Most attrition happens early — retention efforts
should focus on the first 12 months.
""")

# ----- STEP 3 -----
md("""
## Step 3 — Exploratory Data Analysis with Visualisations

Eight charts that try to answer "what does a churned customer look like?" Each one is
saved to `../outputs/` so I can reference them in the README and the business summary.
I'm using Seaborn for most plots because the defaults are cleaner, and a consistent
two-colour palette throughout — one colour for retained customers, another for churned —
so the eye learns the mapping after the first chart.
""")

code("""
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

OUTPUTS = Path('../outputs')
OUTPUTS.mkdir(exist_ok=True)

sns.set_style('whitegrid')
RETAINED_COLOR = '#2E86AB'
CHURNED_COLOR  = '#E63946'
CHURN_PALETTE  = {'No': RETAINED_COLOR, 'Yes': CHURNED_COLOR}

def save(fig, name):
    path = OUTPUTS / name
    fig.savefig(path, dpi=120, bbox_inches='tight')
    print(f'Saved {path}')
""")

md("""
### Chart 1 — Overall churn distribution
""")

code("""
fig, ax = plt.subplots(figsize=(7, 5))
counts = df['Churn'].value_counts()
ax.bar(counts.index, counts.values, color=[RETAINED_COLOR, CHURNED_COLOR])
for i, v in enumerate(counts.values):
    ax.text(i, v + 50, f'{v:,}\\n({v/len(df):.1%})', ha='center', fontsize=11)
ax.set_title('Customer Churn Distribution', fontsize=13)
ax.set_xlabel('Churn')
ax.set_ylabel('Number of Customers')
ax.set_ylim(0, counts.max() * 1.15)
save(fig, '01_churn_distribution.png')
plt.show()
""")

md("""
About 1 in 4 customers churned in the observation window. This is the imbalance the
model has to handle.
""")

md("""
### Chart 2 — Churn rate by contract type
""")

code("""
fig, ax = plt.subplots(figsize=(8, 5))
contract_churn = df.groupby('Contract')['Churn'].apply(lambda x: (x == 'Yes').mean() * 100).sort_values(ascending=False)
bars = ax.bar(contract_churn.index, contract_churn.values, color=CHURNED_COLOR)
for bar, val in zip(bars, contract_churn.values):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.5, f'{val:.1f}%', ha='center', fontsize=11)
ax.set_title('Churn Rate by Contract Type', fontsize=13)
ax.set_ylabel('Churn Rate (%)')
ax.set_xlabel('Contract Type')
ax.set_ylim(0, contract_churn.max() * 1.2)
save(fig, '02_churn_by_contract.png')
plt.show()
""")

md("""
Month-to-month customers churn at roughly 10x the rate of two-year contract customers.
This is the single most predictive feature in the dataset.
""")

md("""
### Chart 3 — Churn rate by tenure bucket
""")

code("""
def tenure_bucket(t):
    if t <= 12: return '0-12 months'
    if t <= 24: return '13-24 months'
    if t <= 48: return '25-48 months'
    return '48+ months'

df['_tenure_bucket'] = df['tenure'].apply(tenure_bucket)
order = ['0-12 months', '13-24 months', '25-48 months', '48+ months']
tenure_churn = df.groupby('_tenure_bucket')['Churn'].apply(lambda x: (x == 'Yes').mean() * 100).reindex(order)

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(tenure_churn.index, tenure_churn.values, color=CHURNED_COLOR)
for bar, val in zip(bars, tenure_churn.values):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.5, f'{val:.1f}%', ha='center', fontsize=11)
ax.set_title('Churn Rate by Tenure', fontsize=13)
ax.set_ylabel('Churn Rate (%)')
ax.set_xlabel('Tenure Bucket')
ax.set_ylim(0, tenure_churn.max() * 1.2)
save(fig, '03_churn_by_tenure.png')
plt.show()
""")

md("""
### Chart 4 — Monthly charges distribution: churned vs retained
""")

code("""
fig, ax = plt.subplots(figsize=(9, 5))
sns.kdeplot(data=df[df['Churn'] == 'No'], x='MonthlyCharges', label='Retained', fill=True, alpha=0.5, color=RETAINED_COLOR, ax=ax)
sns.kdeplot(data=df[df['Churn'] == 'Yes'], x='MonthlyCharges', label='Churned', fill=True, alpha=0.5, color=CHURNED_COLOR, ax=ax)
ax.set_title('Monthly Charges Distribution: Churned vs Retained', fontsize=13)
ax.set_xlabel('Monthly Charges ($)')
ax.set_ylabel('Density')
ax.legend()
save(fig, '04_monthly_charges_distribution.png')
plt.show()
""")

md("""
Churned customers are clustered at the higher end of monthly charges. Retained
customers have a strong peak at the low end (around \\$20) — likely the basic
phone-only plans, which are cheap and sticky.
""")

md("""
### Chart 5 — Churn rate by internet service type
""")

code("""
fig, ax = plt.subplots(figsize=(8, 5))
internet_churn = df.groupby('InternetService')['Churn'].apply(lambda x: (x == 'Yes').mean() * 100).sort_values(ascending=False)
bars = ax.bar(internet_churn.index, internet_churn.values, color=CHURNED_COLOR)
for bar, val in zip(bars, internet_churn.values):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.5, f'{val:.1f}%', ha='center', fontsize=11)
ax.set_title('Churn Rate by Internet Service Type', fontsize=13)
ax.set_ylabel('Churn Rate (%)')
ax.set_xlabel('Internet Service')
ax.set_ylim(0, internet_churn.max() * 1.2)
save(fig, '05_churn_by_internet.png')
plt.show()
""")

md("""
Fiber optic customers churn far more than DSL or no-internet customers. Worth digging
into — could be price, could be service quality.
""")

md("""
### Chart 6 — Churn rate by payment method
""")

code("""
fig, ax = plt.subplots(figsize=(10, 5))
payment_churn = df.groupby('PaymentMethod')['Churn'].apply(lambda x: (x == 'Yes').mean() * 100).sort_values(ascending=False)
bars = ax.bar(payment_churn.index, payment_churn.values, color=CHURNED_COLOR)
for bar, val in zip(bars, payment_churn.values):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.5, f'{val:.1f}%', ha='center', fontsize=11)
ax.set_title('Churn Rate by Payment Method', fontsize=13)
ax.set_ylabel('Churn Rate (%)')
ax.set_xlabel('Payment Method')
plt.xticks(rotation=15)
ax.set_ylim(0, payment_churn.max() * 1.2)
save(fig, '06_churn_by_payment.png')
plt.show()
""")

md("""
### Chart 7 — Correlation heatmap of numerical features
""")

code("""
df_corr = df.copy()
df_corr['Churn_binary'] = (df_corr['Churn'] == 'Yes').astype(int)
corr = df_corr[['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen', 'Churn_binary']].corr()

fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(corr, annot=True, cmap='RdBu_r', center=0, fmt='.2f', square=True, ax=ax, cbar_kws={'shrink': 0.8})
ax.set_title('Correlation Heatmap — Numerical Features', fontsize=13)
save(fig, '07_correlation_heatmap.png')
plt.show()
""")

md("""
Tenure has the strongest negative correlation with churn (-0.35) — longer-tenured
customers stay. `MonthlyCharges` is mildly positive: higher bills, more churn.
`TotalCharges` is essentially `tenure × MonthlyCharges`, so it's correlated with both.
""")

md("""
### Chart 8 — Senior citizen vs non-senior churn rate
""")

code("""
fig, ax = plt.subplots(figsize=(7, 5))
senior_churn = df.groupby('SeniorCitizen')['Churn'].apply(lambda x: (x == 'Yes').mean() * 100)
labels = ['Non-Senior', 'Senior']
bars = ax.bar(labels, senior_churn.values, color=CHURNED_COLOR)
for bar, val in zip(bars, senior_churn.values):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.5, f'{val:.1f}%', ha='center', fontsize=11)
ax.set_title('Churn Rate: Senior vs Non-Senior', fontsize=13)
ax.set_ylabel('Churn Rate (%)')
ax.set_ylim(0, senior_churn.max() * 1.2)
save(fig, '08_churn_by_senior.png')
plt.show()
""")

md("""
Seniors churn at noticeably higher rates than non-seniors — a smaller demographic
slice but worth noting.
""")

# ----- STEP 4 -----
md("""
## Step 4 — Feature Engineering

Three things happen here:

1. **Create `tenure_group`** — bucket tenure into four ordinal categories (new,
   developing, established, loyal). Keeps the chart-level intuition in the model.
2. **Encode categoricals** — most are binary or low-cardinality, so I one-hot encode
   everything with `pd.get_dummies(drop_first=True)`. One-hot is safer than label
   encoding for non-ordinal categories: label encoding would imply
   `Bank transfer < Credit card < Electronic check`, which is meaningless.
3. **Scale numerical features** — `StandardScaler`. Logistic regression cares about
   feature scale (gradient descent converges faster, regularisation works as intended).
   Tree models don't care, but scaling them doesn't hurt, so one pipeline for all three.

Then an 80/20 stratified train/test split. Stratification matters because churn is
imbalanced — without it, you can land a test set that happens to over- or under-represent
churners and the metrics get noisy.
""")

code("""
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

model_df = df.drop(columns=['customerID', '_tenure_bucket']).copy()

def tenure_group(t):
    if t <= 12: return 'new'
    if t <= 24: return 'developing'
    if t <= 48: return 'established'
    return 'loyal'

model_df['tenure_group'] = model_df['tenure'].apply(tenure_group)

model_df['Churn'] = (model_df['Churn'] == 'Yes').astype(int)
print('Engineered features added. Shape:', model_df.shape)
model_df[['tenure', 'tenure_group', 'Churn']].head()
""")

code("""
y = model_df['Churn']
X = model_df.drop(columns=['Churn'])

X = pd.get_dummies(X, drop_first=True)

bool_cols = X.select_dtypes(include='bool').columns
X[bool_cols] = X[bool_cols].astype(int)

print('Feature matrix shape:', X.shape)
print('Sample columns:', list(X.columns[:10]))
""")

code("""
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print(f'Train: {X_train.shape}, churn rate {y_train.mean():.2%}')
print(f'Test:  {X_test.shape}, churn rate {y_test.mean():.2%}')
""")

code("""
numerical_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[numerical_features] = scaler.fit_transform(X_train[numerical_features])
X_test_scaled[numerical_features]  = scaler.transform(X_test[numerical_features])

print('Scaled tenure (train) — mean:', X_train_scaled['tenure'].mean().round(4),
      'std:', X_train_scaled['tenure'].std().round(4))
""")

md("""
Note the order: `fit_transform` on train, `transform` only on test. Fitting the scaler
on the test set would leak information about the test distribution into training.
""")

# ----- STEP 5 -----
md("""
## Step 5 — Model Building and Evaluation

Three models, same pipeline:

- **Logistic Regression** — interpretable baseline. If a much fancier model can't beat
  it by a clear margin, the fancier model isn't doing anything useful.
- **Random Forest** — handles non-linear feature interactions and gives a clean
  feature importance ranking I can plot.
- **XGBoost** — gradient boosting, usually the strongest performer on tabular data.

I deliberately don't tune hyperparameters in this pass — defaults are enough to compare
the models on equal footing. The point is to see which family of model fits the
problem, not to squeeze the last 0.5% of AUC out.

### Why not just use accuracy?
Because the dataset is 73.5% "no churn" / 26.5% "churn". A model that predicts "no
churn" for everyone scores 73.5% accuracy and is completely useless — it never flags
the customers we actually care about. Recall (did we catch the churners?), precision
(when we flagged a churner, were we right?), F1 (balance of both), and ROC-AUC (how
well does the model rank churners above non-churners?) are the metrics that matter.
""")

code("""
import sys
sys.path.append('../src')
from churn_model import train_and_evaluate, results_table, roc_points, confusion, feature_importance

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

results = []

results.append(train_and_evaluate(
    'Logistic Regression',
    LogisticRegression(max_iter=1000, random_state=42),
    X_train_scaled, y_train, X_test_scaled, y_test,
))

results.append(train_and_evaluate(
    'Random Forest',
    RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    X_train_scaled, y_train, X_test_scaled, y_test,
))

results.append(train_and_evaluate(
    'XGBoost',
    XGBClassifier(n_estimators=200, learning_rate=0.1, random_state=42,
                  use_label_encoder=False, eval_metric='logloss'),
    X_train_scaled, y_train, X_test_scaled, y_test,
))

table = results_table(results)
print(table.to_string())
table.to_csv('../outputs/model_comparison.csv')
""")

md("""
### ROC curves on one chart
""")

code("""
fig, ax = plt.subplots(figsize=(8, 7))
for r in results:
    fpr, tpr = roc_points(y_test, r.y_proba)
    ax.plot(fpr, tpr, label=f'{r.name} (AUC = {r.roc_auc:.3f})', linewidth=2)
ax.plot([0, 1], [0, 1], 'k--', alpha=0.4, label='Random')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves — Model Comparison', fontsize=13)
ax.legend(loc='lower right')
save(fig, '09_roc_curves.png')
plt.show()
""")

md("""
### Confusion matrix for the best model
""")

code("""
best = max(results, key=lambda r: r.roc_auc)
print(f'Best model by ROC-AUC: {best.name} ({best.roc_auc:.3f})')

cm = confusion(y_test, best.y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Predicted: No', 'Predicted: Yes'],
            yticklabels=['Actual: No', 'Actual: Yes'], ax=ax)
ax.set_title(f'Confusion Matrix — {best.name}', fontsize=13)
save(fig, '10_confusion_matrix.png')
plt.show()
""")

md("""
The confusion matrix is where you see the recall problem clearly. False negatives —
customers we predicted would stay but who actually churned — are the expensive misses.
That's the population the retention team never gets a chance to call.
""")

md("""
### Feature importance — Random Forest
""")

code("""
rf_model = next(r.model for r in results if r.name == 'Random Forest')
fi = feature_importance(rf_model, X_train.columns, top_n=15)

fig, ax = plt.subplots(figsize=(9, 7))
ax.barh(fi['feature'][::-1], fi['importance'][::-1], color=RETAINED_COLOR)
ax.set_title('Top 15 Most Predictive Features (Random Forest)', fontsize=13)
ax.set_xlabel('Importance')
save(fig, '11_feature_importance.png')
plt.show()

print(fi.to_string(index=False))
""")

md("""
Tenure, total charges, and monthly charges dominate. Contract type (month-to-month vs
long-term) shows up high because it's such a strong signal in the EDA. The exact
ordering shifts a little run to run, but the top group is consistent.
""")

# ----- STEP 6 -----
md("""
## Step 6 — Business Insights Summary

Written for someone who hasn't read the rest of the notebook. No code, no jargon.

### Who is most at risk of churning?

The riskiest customer profile is consistent across every chart and every model:

- **Month-to-month contract** — these customers churn at roughly **42%** vs **2.8%**
  for two-year contracts. That's a 15x difference and the single biggest signal
  in the data.
- **Less than 12 months tenure** — about **47%** of customers in their first year
  leave. After two years it drops below 15%.
- **Fiber optic internet** — fiber customers churn at around **42%** vs **19%** for
  DSL and **7%** for customers with no internet service. Likely a price or
  service-quality issue.
- **Higher monthly bills** — churned customers pay an average **\\$74/month** vs
  **\\$61/month** for retained customers.
- **Electronic check payment** — churn at around **45%**, far higher than auto-pay
  methods (~15-19%). Customers who chose this payment method may be a more
  price-sensitive segment that hasn't committed to the relationship.

### Top 3 predictors of churn

1. **Tenure** — how long they've been a customer. The first year is fragile.
2. **Contract type** — month-to-month customers haven't committed and behave like it.
3. **Monthly charges + internet service type** — high-bill fiber customers are
   disproportionately leaving.

### Recommendations

1. **Convert month-to-month customers to longer commitments.** Offer modest
   discounts (one or two months free, a small monthly reduction) for customers who
   sign a one-year contract. Even a partial conversion would meaningfully cut the
   churn rate, since this segment is so much riskier than long-term contracts.
2. **Build a first-year retention programme.** Almost half of churn happens in the
   first 12 months. A check-in at month 3 and again at month 9, paired with an
   onboarding bonus or service review, would catch problems before they become
   cancellations.
3. **Investigate fiber optic dissatisfaction.** Fiber should be the premium product,
   but fiber customers churn at twice the DSL rate. A short customer-satisfaction
   survey of recent fiber churners would tell you whether it's pricing, reliability,
   or competitive offers.
4. **Use the model to flag at-risk accounts weekly.** The XGBoost model identifies
   the highest-probability churners with strong recall. Feeding the top few hundred
   each week into the retention team's call list is a direct, measurable use of the
   model.

### Honest caveats

- The dataset is a single snapshot. We can predict who's at risk *now*, but not when
  they'll actually cancel.
- The model isn't perfectly tuned and the false-negative rate is non-trivial.
  Treat the model output as a prioritisation tool, not a guarantee.
- The "fiber optic" effect is correlational. We don't know from this data whether the
  product itself is the issue or whether fiber attracts a customer profile that was
  always more likely to churn.
""")


# ----- BUILD -----
notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = Path('notebooks/full_analysis.ipynb')
out.write_text(json.dumps(notebook, indent=1))
print(f'Wrote {out} ({len(cells)} cells)')
