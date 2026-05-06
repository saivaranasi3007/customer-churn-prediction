# Customer Churn Prediction & Analysis — Telecom Dataset

A telecom company has 7,043 customer records and wants to know which of them are about to cancel. This project takes the IBM Telco Customer Churn dataset, cleans it up, looks at it from several angles, builds a few classifiers, and turns the results into something a non-technical stakeholder could act on.

The headline finding is straightforward and a bit blunt: **contract type and tenure dominate everything else**. Customers on month-to-month contracts churn at 42.71% — customers on two-year contracts churn at 2.83%. That's a 15x gap. Almost half of all churn (47.44%) happens in the customer's first 12 months. Once you've kept someone past four years, churn drops to under 10%. Most of the modelling work is essentially a more nuanced version of those two facts.

Out of 7,043 customers, 1,869 churned — an overall rate of 26.54%.

## What I did

**1. Loaded and cleaned the data.** The CSV is mostly tidy, but `TotalCharges` is stored as a string and 11 rows contain a single space character instead of a number. Those are all customers with `tenure = 0` — they signed up but haven't been billed a full cycle. I converted the column to numeric and filled those NaNs with 0, since that's the actual amount they've been charged.

**2. Wrote a SQL layer.** I pushed the cleaned dataframe into an in-memory SQLite database and ran five queries against it: churn by contract, average spend for churned vs retained, churn by payment method, the top 10 highest-value at-risk customers, and churn by tenure bucket. SQL is genuinely cleaner than Pandas for some of these — bucketing tenure with a `CASE` statement reads better than chained `apply()` calls.

**3. Built eight charts.** Churn distribution, churn by contract, churn by tenure bucket, monthly charges KDE for churned vs retained, churn by internet service, churn by payment method, a correlation heatmap, and senior-citizen churn rate. All saved to `outputs/`. I used a consistent two-colour palette throughout (blue = retained, red = churned) so the eye learns the mapping after the first chart.

**4. Engineered features.** Added a `tenure_group` bucket (new / developing / established / loyal), one-hot encoded the categorical columns, and standard-scaled the three numerical columns. Split 80/20 with stratification, since the class balance is 73.5/26.5 and a non-stratified split is just noisy.

**5. Built and compared three models.** Logistic Regression (interpretable baseline), Random Forest (handles non-linearities, gives feature importance), and XGBoost (usually the strongest on tabular data). Same fit/score helper from `src/churn_model.py` for all three. Compared on accuracy, precision, recall, F1, and ROC-AUC, then plotted ROC curves for all three on one chart, a confusion matrix for the best model, and the top 15 features from Random Forest.

**6. Wrote a business summary.** Plain English, specific numbers, three concrete recommendations. The notebook ends with markdown cells aimed at someone who isn't going to read any of the code.

## Key findings

- **Month-to-month contracts churn at 42.71%, two-year contracts at 2.83%.** A 15x difference and the single biggest signal in the dataset.
- **47.44% of first-year customers churn.** That drops to 9.51% for customers past 48 months. The first 12 months are where almost all the damage happens.
- **Fiber optic customers churn at roughly 42% vs 19% for DSL.** Fiber should be the premium product, but it's losing customers more than twice as fast as the cheaper DSL option. Worth investigating whether it's a price issue or a service-quality issue.
- **Electronic check users churn at 45.29%, vs 15–16% for the automatic payment methods.** Not necessarily causal, but the segment behaves very differently from auto-pay customers.
- **Churned customers pay $74.44/month on average, vs $61.27 for retained ones.** Higher bills don't help — especially when paired with no contract commitment.

## Model results

Numbers from the notebook on a stratified 80/20 split with default-ish hyperparameters:

| Model               | Accuracy | Precision | Recall | F1     | ROC-AUC |
|---------------------|---------:|----------:|-------:|-------:|--------:|
| Logistic Regression |   0.8006 |    0.6576 | 0.5187 | 0.5800 |  0.8424 |
| Random Forest       |   0.7878 |    0.6307 | 0.4840 | 0.5477 |  0.8230 |
| XGBoost             |   0.7878 |    0.6206 | 0.5160 | 0.5635 |  0.8319 |

Logistic regression won on every metric. ROC-AUC is the one I care about most — it measures how well the model ranks churners above non-churners across all thresholds, which is exactly what the retention team needs when they're deciding who to call first. Logistic regression scored 0.8424 there, beating XGBoost (0.8319) and Random Forest (0.8230).

Worth noting: accuracy alone is a bad metric here. A model that predicts "no churn" for everyone scores 73.5% accuracy and is useless. Recall is what matters operationally — the customers we miss are the ones the retention team never gets to call. Even the best model only catches about 52% of actual churners at the default threshold, which sets a real expectation for how the model gets used.

## Tech stack

- Python 3.11
- Pandas, NumPy
- Matplotlib, Seaborn
- scikit-learn
- XGBoost
- SQLite (via Python's `sqlite3`)
- Jupyter

## How to run

1. Clone the repo and `cd` into it.
2. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and put `WA_Fn-UseC_-Telco-Customer-Churn.csv` in `data/`.
3. Set up a virtual environment and install dependencies:
   ```
   python -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
4. Launch the notebook:
   ```
   jupyter notebook notebooks/full_analysis.ipynb
   ```
5. Run cells top to bottom. Charts will save to `outputs/` as the notebook runs.

## What I learned

The thing that surprised me most was that the simplest model won. I went into this assuming XGBoost would top the leaderboard — that's the default story you hear about gradient boosting on tabular data. Instead, plain logistic regression beat both tree models across every metric I looked at. The reason, I think, is that the signal in this dataset really is mostly linear: contract type, tenure, monthly charges. Once you one-hot encode those, a linear decision boundary is roughly the right shape, and the tree models' extra capacity just gives them more room to overfit small noisy patterns. The lesson — which I half-knew but hadn't really felt — is that complexity isn't a free win. Always run a simple baseline. Sometimes the baseline is the answer.

The class imbalance was the other thing that landed in a different way than reading about it. Watching accuracy stay around 80% while recall sat near 52% made the textbook warning about imbalanced datasets feel concrete. A 0.5 default threshold is a *choice*, not a law of nature, and on a problem like this you'd almost certainly lower it in production to catch more churners at the cost of some precision. Staring at the confusion matrix and counting how many real churners the model missed at the default threshold made that obvious in a way that "use ROC-AUC, not accuracy" never quite did on its own.

The other thing — half-business, half-technical — is that the most useful chart in the whole notebook is the churn-by-contract bar chart. It's three bars. No model needed. A lot of data science work ends up being an elaborate confirmation of something a single GROUP BY would have shown you. The model is genuinely useful for ranking individual at-risk customers so the retention team knows where to spend their calls, but the strategic recommendation (move customers off month-to-month) was visible the moment I looked at the data.
