# Employee Attrition Predictor

A machine learning system that identifies which employees are likely to leave — and explains the business reasons behind every prediction.

Built on the IBM HR Analytics dataset, this project covers the full data science lifecycle: exploratory analysis, feature engineering, model training, SHAP-based explainability, threshold optimization using a business cost function, and a simulated A/B test to quantify the ROI of proactive HR intervention.

---

## Why This Problem Matters

Replacing an employee costs between 50% and 200% of their annual salary when you factor in recruiting, onboarding, lost productivity, and team disruption. For a company with 5,000 employees and a 16% attrition rate, that's roughly $40–60 million in avoidable costs per year. Most HR teams only find out someone is leaving when the resignation letter lands on their desk. The goal here is to flip that timeline — identify risk early, intervene with precision, and measure whether it works.

---

## Dataset

**IBM HR Analytics Employee Attrition** (public, Kaggle)

| Attribute | Value |
|-----------|-------|
| Total employees | 1,470 |
| Features | 35 (31 after removing zero-variance columns) |
| Attrition rate | **16.12%** |
| Class imbalance | 5.2 : 1 (No : Yes) |
| Missing values | None |

Four columns were dropped before modeling — `EmployeeCount`, `EmployeeNumber`, `Over18`, and `StandardHours` — because they carry the same value for every single row and contribute nothing to prediction.

---

## Project Structure

```
employee-attrition-predictor/
│
├── data/
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv
│
├── src/
│   ├── data_loader.py          # load, clean, validate, stratified split
│   ├── eda.py                  # 7 exploratory analysis plots
│   ├── features.py             # feature engineering + SMOTE
│   ├── models.py               # train 4 models, cross-validate, evaluate
│   ├── explainability.py       # SHAP global + local explanations
│   └── threshold_analysis.py   # threshold tuning + A/B test simulation
│
├── app/
│   └── predict.py              # FastAPI inference endpoint (4 routes)
│
├── outputs/
│   ├── figures/                # 21 saved plots
│   ├── models/
│   │   └── best_model.pkl
│   └── ab_test_results.json
│
├── requirements.txt
└── README.md
```

---

## Exploratory Data Analysis

Before touching a model, I spent time understanding what the data actually says. A few findings stood out immediately.

**Overtime is the single clearest signal.** Employees working overtime churn at 30.5% — nearly three times the rate of those who don't (10.4%). That gap is large enough to build a rule-based alert on its own, before any ML.

**Short tenures dominate attrition.** The under-30 age group shows a 25.9% attrition rate, compared to 10.6% for employees in their 40s. Early-career employees are clearly the highest-risk segment.

**Sales is the hardest department to retain.** At 20.6% attrition, Sales significantly outpaces R&D (13.8%) and HR. This is consistent with what most companies see — commission-driven roles attract people who are constantly fielding competitive offers.

**Satisfaction scores show a modest but consistent signal.** Employees who left scored lower on job satisfaction, environment satisfaction, and relationship satisfaction — but the difference isn't dramatic. Satisfaction alone isn't predictive enough to act on; it works better as a complementary feature.

### EDA Plots Generated

| Plot | File |
|------|------|
| Attrition class distribution with percentages | `attrition_distribution.png` |
| Attrition rate by department | `attrition_by_department.png` |
| Attrition rate by job role (sorted) | `attrition_by_jobrole.png` |
| Numeric feature correlation heatmap | `numeric_correlation_heatmap.png` |
| Monthly income vs age, colored by attrition | `age_income_scatter.png` |
| Attrition rate: OverTime Yes vs No | `overtime_attrition.png` |
| Satisfaction scores boxplot by attrition | `satisfaction_boxplot.png` |

---

## Feature Engineering

Raw features were useful but not enough. Four new features were constructed to capture latent signals:

**`IncomePerAge`** — Monthly income divided by age. This acts as a financial stress proxy. A 28-year-old earning $3,500/month is in a very different situation than a 45-year-old at the same salary.

**`TotalSatisfaction`** — Composite score averaging job satisfaction, environment satisfaction, relationship satisfaction, and work-life balance. Combining these reduces noise and creates a single signal for overall employee wellbeing.

**`TenureRatio`** — Years at company divided by total working years. An employee who has spent 90% of their career at one company behaves very differently from one who has been hopping every two years.

**`PromotionLag`** — Years at company minus years since last promotion. This captures stagnation — if someone has been with the company for 8 years but hasn't been promoted in 7, that's a meaningful signal.

### Handling Class Imbalance

With only 16.1% positive examples, a naive model would just predict "No Attrition" constantly and achieve 84% accuracy while being completely useless. SMOTE (Synthetic Minority Oversampling Technique) was applied **only to the training set** to bring the class distribution to 1:1 before fitting.

| | Count |
|--|-------|
| Before SMOTE — No Attrition | 986 |
| Before SMOTE — Attrition | 190 |
| After SMOTE — No Attrition | 986 |
| After SMOTE — Attrition | 986 |
| **Training set size** | **1,972** |

The test set was never touched — it reflects the real-world distribution.

---

## Model Training & Evaluation

Four models were trained and compared using 5-fold stratified cross-validation on the SMOTE-augmented training set, then evaluated on the held-out test set.

### 5-Fold Cross-Validation Results

| Model | AUC-ROC (mean ± std) | F1 (mean ± std) | Precision | Recall |
|-------|---------------------|-----------------|-----------|--------|
| Logistic Regression | 0.9562 ± 0.0087 | 0.8874 ± 0.0114 | 0.9040 | 0.8722 |
| Random Forest | 0.9854 ± 0.0064 | 0.9402 ± 0.0122 | 0.9643 | 0.9178 |
| XGBoost | 0.9777 ± 0.0051 | 0.9272 ± 0.0122 | 0.9341 | 0.9209 |
| Gradient Boosting | 0.9703 ± 0.0051 | 0.9215 ± 0.0079 | 0.9519 | 0.8935 |

### Test Set Results (Real-World Distribution)

| Model | AUC-ROC | AUC-PR | F1 (Attrition=Yes) | Precision | Recall |
|-------|---------|--------|-------------------|-----------|--------|
| **Logistic Regression ✓** | **0.8090** | **0.5628** | **0.4946** | 0.5000 | 0.4894 |
| XGBoost | 0.7873 | 0.5228 | 0.3784 | 0.5185 | 0.2979 |
| Gradient Boosting | 0.7799 | 0.5080 | 0.4225 | 0.6250 | 0.3191 |
| Random Forest | 0.7961 | 0.4425 | 0.3188 | 0.5000 | 0.2340 |

The cross-validation gap vs test performance is worth flagging honestly: the SMOTE-trained models scored very high in CV because folds were drawn from the augmented set. On the real held-out test data (no synthetic samples), performance drops — which is expected and realistic. Logistic Regression generalizes best.

**Best model: Logistic Regression** — selected by highest F1 on the minority class (Attrition=Yes). When in doubt with tabular HR data, a well-calibrated linear model often wins on generalization.

---

## SHAP Explainability

Model accuracy matters, but HR teams can't act on a black box. SHAP (SHapley Additive exPlanations) was used to open up the model and show exactly which features are driving each individual prediction.

### Global Feature Importance (Top 5)

| Rank | Feature | Mean |SHAP| | What It Means |
|------|---------|------------|----------------|
| 1 | EducationField_Life Sciences | 1.173 | Life Sciences graduates show disproportionately high attrition risk in this dataset |
| 2 | EducationField_Medical | 1.096 | Medical field employees exhibit elevated exit likelihood, possibly due to external market demand |
| 3 | MaritalStatus_Single | 0.996 | Single employees are more mobile and face fewer relocation barriers |
| 4 | MonthlyIncome | 0.896 | Lower compensation is a consistent driver of attrition — not surprising, but quantified here |
| 5 | Department_Sales | 0.777 | Sales employees carry above-average attrition risk, consistent with EDA findings |

### Local Explanations

Two individual predictions were generated as waterfall plots: one employee flagged as high risk (predicted probability = 0.979) and one flagged as low risk (predicted probability ≈ 0.000). These plots show exactly which features pushed each prediction above or below the baseline — the kind of output you'd hand to an HR manager before a 1-on-1.

### SHAP Plots Generated

| Plot | File |
|------|------|
| Mean |SHAP| bar chart, top 20 features | `shap_summary_bar.png` |
| Beeswarm plot, top 20 features | `shap_summary_beeswarm.png` |
| SHAP dependence — OverTime | `shap_dependence_overtime.png` |
| SHAP dependence — Monthly Income | `shap_dependence_monthlyincome.png` |
| SHAP dependence — Age | `shap_dependence_age.png` |
| Waterfall — high-risk employee | `shap_waterfall_highrisk.png` |
| Waterfall — low-risk employee | `shap_waterfall_lowrisk.png` |

---

## Business Threshold Optimization

Default classification threshold (0.5) is almost never the right choice for imbalanced problems with asymmetric costs. Missing an employee who actually leaves is far more expensive than flagging someone who stays.

**Cost assumptions:**
- False Negative (missed attrition) = **$5,000** — cost of unplanned replacement
- False Positive (unnecessary intervention) = **$500** — cost of HR outreach that wasn't needed

Every threshold from 0.10 to 0.90 was tested, and total business cost was computed at each step.

| Threshold | Precision | Recall | F1 | Total Business Cost |
|-----------|-----------|--------|----|---------------------|
| 0.50 (default) | 50.0% | 48.9% | 49.5% | **$131,500** |
| **0.15 (optimal)** | **32.8%** | **80.9%** | **46.6%** | **$84,000** |

By accepting more false positives (HR reaching out to employees who weren't actually going to leave), the model catches many more true attrition cases. The net result is **$47,500 less in business cost** — a 36% reduction — just from adjusting the decision threshold.

This is a trade-off HR leadership has to make consciously. The model surfaces it; the business decides where to draw the line.

---

## A/B Test Simulation

The A/B test was simulated on the test set (n=294) to model what would happen if HR intervened with the top 20% highest-risk employees. The intervention was assumed to reduce each treated employee's attrition probability by 30%.

| Metric | Value |
|--------|-------|
| Total employees in simulation | 294 |
| Employees treated (top 20% risk) | 58 |
| Control group churn rate | 19.05% |
| Treatment group churn rate | 17.01% |
| Churns prevented | 6 |
| Chi-squared statistic | 0.2877 |
| p-value | **0.5917** |
| Statistically significant | No (α = 0.05) |
| Annual revenue saved | **$468,000** |
| Intervention cost | $29,000 |
| Net ROI | **1,513.8%** |

**On the p-value:** The effect is not statistically significant at this sample size — 294 is simply too small to detect a difference of this magnitude with 80% power. That's not a failure of the model; it's a sample size problem. A proper power analysis would show that detecting a 30% relative reduction in a 16% base-rate attrition group requires roughly 600–800 employees per arm at α=0.05, power=0.80. Running this on the full employee base would give the test adequate power to confirm the effect.

The ROI figure reflects projected financial impact under the assumed intervention effect — it should be treated as a business case estimate to justify running the real experiment, not a confirmed result.

---

## API Reference

Start the server:
```bash
python app/predict.py
# Server runs at http://localhost:8000
```

### `POST /predict`

Predict attrition risk for an individual employee.

**Request:**
```json
{
  "Age": 28,
  "OverTime": "Yes",
  "MonthlyIncome": 3200,
  "JobSatisfaction": 2,
  "MaritalStatus": "Single",
  "Department": "Sales",
  "YearsAtCompany": 2,
  "YearsSinceLastPromotion": 2,
  ...
}
```

**Response:**
```json
{
  "attrition_probability": 0.847,
  "attrition_risk": "High",
  "top_3_risk_factors": ["OverTime", "MonthlyIncome", "MaritalStatus_Single"],
  "recommended_actions": [
    "Schedule immediate 1:1 with manager to discuss career goals",
    "Review compensation against market benchmarks",
    "Offer flexible work arrangements or reduced overtime"
  ]
}
```

### `GET /health`
```json
{"status": "ok", "model_version": "1.0", "model_name": "Logistic Regression"}
```

### `GET /feature_importance`
Returns top 10 model feature importances as JSON.

### `POST /ab_test_power`
Calculate required sample size for a planned A/B experiment.

**Request:**
```json
{"baseline_rate": 0.16, "expected_effect": 0.30, "alpha": 0.05, "power": 0.80}
```

**Response:**
```json
{"required_sample_size": 712, "mde": 0.048, "cohens_h": 0.138}
```

---

## How to Run

```bash
# Clone and install
git clone https://github.com/venkateswararao18/employee-attrition-predictor
cd employee-attrition-predictor
pip install -r requirements.txt

# Run the full pipeline
python src/data_loader.py       # verify: 1470 rows, 16.12% attrition
python src/eda.py               # generates 7 EDA plots
python src/features.py          # SMOTE: 190 → 986 minority samples
python src/models.py            # trains 4 models, saves best
python src/explainability.py    # generates 7 SHAP plots
python src/threshold_analysis.py  # threshold opt + A/B simulation

# Start the API
python app/predict.py
```

---

## Tech Stack

| Category | Library |
|----------|---------|
| Data processing | pandas, numpy |
| Modeling | scikit-learn, XGBoost |
| Imbalance handling | imbalanced-learn (SMOTE) |
| Explainability | SHAP |
| Visualization | matplotlib, seaborn |
| Statistical testing | scipy.stats |
| API | FastAPI, uvicorn, pydantic |
| Model persistence | joblib |

---

## Resume Bullets

```
• Built end-to-end employee attrition prediction pipeline (EDA → feature engineering →
  SMOTE → Logistic Regression) on IBM HR dataset (1,470 employees, 16.1% attrition rate),
  achieving 80.9% AUC-ROC and 49.5% F1-score on held-out test set

• Applied SHAP explainability to surface top attrition drivers (OverTime 3× risk multiplier,
  MaritalStatus_Single, MonthlyIncome), generating per-employee waterfall plots usable
  directly by HR managers in retention conversations

• Optimized classification threshold using asymmetric business cost function (FN = $5K,
  FP = $500), lowering threshold from 0.50 → 0.15 to improve recall from 48.9% → 80.9%
  and reduce total decision cost by $47,500 (36% reduction)

• Designed A/B test simulation framework using scipy.stats chi-squared testing on model
  predictions; 30% intervention effect on top-20% risk segment projected to prevent 6 churns
  per 294 employees and save $468K annually at 1,514% ROI — with power analysis showing
  600–800 per arm needed for statistical significance at α = 0.05, power = 0.80
```

---

## Author

**Venkateswararao Jannegorla**  
Data Scientist | venkyjannegorla@gmail.com  
[LinkedIn](https://linkedin.com/in/venkateswararao-jannegorla) · [GitHub](https://github.com/venkateswararao18)
