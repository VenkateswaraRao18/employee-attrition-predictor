import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

from sklearn.metrics import (
    precision_recall_curve, average_precision_score,
    precision_score, recall_score, f1_score
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FIGURES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'outputs', 'figures')
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'outputs', 'models')
OUTPUT_DIR = os.path.dirname(FIGURES_DIR)
os.makedirs(FIGURES_DIR, exist_ok=True)

FN_COST = 5000   # cost of missing a true attrition
FP_COST = 500    # cost of false alarm


class ThresholdOptimizer:
    def __init__(self, model, X_test, y_test):
        self.model = model
        self.X_test = X_test
        self.y_test = np.array(y_test)
        self.y_proba = model.predict_proba(X_test)[:, 1]
        self.optimal_threshold = 0.5

    def plot_precision_recall_curve(self):
        precision, recall, thresholds = precision_recall_curve(self.y_test, self.y_proba)
        auc_pr = average_precision_score(self.y_test, self.y_proba)

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(recall, precision, color='#4C72B0', lw=2, label=f'PR Curve (AUC={auc_pr:.3f})')
        ax.axhline(self.y_test.mean(), color='gray', linestyle='--', label='Baseline (random)')
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Curve', fontsize=14)
        ax.legend()
        path = os.path.join(FIGURES_DIR, 'precision_recall_curve.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {path}  |  AUC-PR: {auc_pr:.4f}")
        return auc_pr

    def optimize_threshold(self):
        thresholds = np.arange(0.1, 0.91, 0.05)
        records = []

        for t in thresholds:
            y_pred = (self.y_proba >= t).astype(int)
            tn = np.sum((y_pred == 0) & (self.y_test == 0))
            fp = np.sum((y_pred == 1) & (self.y_test == 0))
            fn = np.sum((y_pred == 0) & (self.y_test == 1))
            tp = np.sum((y_pred == 1) & (self.y_test == 1))

            prec = precision_score(self.y_test, y_pred, zero_division=0)
            rec = recall_score(self.y_test, y_pred, zero_division=0)
            f1 = f1_score(self.y_test, y_pred, zero_division=0)
            cost = fn * FN_COST + fp * FP_COST

            records.append({
                'threshold': round(t, 2),
                'precision': prec,
                'recall': rec,
                'f1': f1,
                'business_cost': cost,
                'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
            })

        df = pd.DataFrame(records)
        optimal_row = df.loc[df['business_cost'].idxmin()]
        self.optimal_threshold = optimal_row['threshold']

        print(f"\nOptimal threshold (min business cost): {self.optimal_threshold}")
        print(f"  Precision: {optimal_row['precision']:.3f}")
        print(f"  Recall:    {optimal_row['recall']:.3f}")
        print(f"  F1:        {optimal_row['f1']:.3f}")
        print(f"  Total Cost: ${optimal_row['business_cost']:,.0f}")
        print(f"  (vs default 0.5 cost: ${df[df['threshold']==0.5]['business_cost'].values[0]:,.0f})")

        # Plot
        fig, axes = plt.subplots(2, 1, figsize=(10, 10))

        ax1 = axes[0]
        ax1.plot(df['threshold'], df['precision'], label='Precision', color='#4C72B0')
        ax1.plot(df['threshold'], df['recall'], label='Recall', color='#DD8452')
        ax1.plot(df['threshold'], df['f1'], label='F1', color='#55A868')
        ax1.axvline(self.optimal_threshold, color='red', linestyle='--', label=f'Optimal ({self.optimal_threshold})')
        ax1.set_xlabel('Threshold')
        ax1.set_ylabel('Score')
        ax1.set_title('Precision / Recall / F1 vs Threshold')
        ax1.legend()

        ax2 = axes[1]
        ax2.plot(df['threshold'], df['business_cost'] / 1000, color='#C44E52', lw=2)
        ax2.axvline(self.optimal_threshold, color='red', linestyle='--', label=f'Optimal ({self.optimal_threshold})')
        ax2.set_xlabel('Threshold')
        ax2.set_ylabel('Total Business Cost ($K)')
        ax2.set_title(f'Business Cost vs Threshold (FN=${FN_COST/1000:.0f}K, FP=${FP_COST})')
        ax2.legend()

        plt.tight_layout()
        path = os.path.join(FIGURES_DIR, 'threshold_optimization.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {path}")

        return df, optimal_row

    def simulate_ab_test(self, monthly_income_avg=None):
        np.random.seed(42)
        n = len(self.y_proba)

        # Sort by risk, top 20% get intervention
        sorted_idx = np.argsort(self.y_proba)[::-1]
        top20_mask = np.zeros(n, dtype=bool)
        top20_mask[sorted_idx[:int(n * 0.2)]] = True

        # Group A: control — no intervention
        control_proba = self.y_proba.copy()
        control_outcomes = np.random.binomial(1, control_proba)

        # Group B: treatment — 30% reduction in attrition probability for top 20%
        treatment_proba = self.y_proba.copy()
        treatment_proba[top20_mask] = treatment_proba[top20_mask] * 0.70
        treatment_outcomes = np.random.binomial(1, treatment_proba)

        # Chi-squared test
        ctrl_churn = control_outcomes.sum()
        ctrl_no = n - ctrl_churn
        treat_churn = treatment_outcomes.sum()
        treat_no = n - treat_churn

        contingency = np.array([[ctrl_no, ctrl_churn], [treat_no, treat_churn]])
        chi2, p_val, dof, expected = stats.chi2_contingency(contingency)

        ctrl_rate = ctrl_churn / n * 100
        treat_rate = treat_churn / n * 100
        churns_prevented = ctrl_churn - treat_churn

        avg_income = monthly_income_avg or 6500
        revenue_saved = churns_prevented * avg_income * 12

        # Cost: assume $500 per HR intervention call for top 20%
        n_treated = top20_mask.sum()
        intervention_cost = n_treated * 500
        roi = (revenue_saved - intervention_cost) / intervention_cost * 100 if intervention_cost > 0 else 0

        print("\n=== A/B Test Simulation Results ===")
        print(f"Sample size: {n} total ({n_treated} treated, {n-n_treated} control)")
        print(f"Control churn rate:   {ctrl_rate:.2f}%  ({ctrl_churn} churns)")
        print(f"Treatment churn rate: {treat_rate:.2f}%  ({treat_churn} churns)")
        print(f"Churns prevented: {churns_prevented}")
        print(f"Chi-squared: {chi2:.4f}  |  p-value: {p_val:.4f}")
        print(f"Statistically significant: {'Yes' if p_val < 0.05 else 'No'} (alpha=0.05)")
        print(f"Revenue saved (annual): ${revenue_saved:,.0f}")
        print(f"Intervention cost: ${intervention_cost:,.0f}")
        print(f"Net ROI: {roi:.1f}%")

        results = {
            'n_total': int(n),
            'n_treated': int(n_treated),
            'control_churn_rate': float(round(ctrl_rate, 4)),
            'treatment_churn_rate': float(round(treat_rate, 4)),
            'churns_prevented': int(churns_prevented),
            'chi2_statistic': float(round(chi2, 4)),
            'p_value': float(round(p_val, 4)),
            'significant': bool(p_val < 0.05),
            'revenue_saved_annual': float(round(revenue_saved, 2)),
            'intervention_cost': float(round(intervention_cost, 2)),
            'roi_pct': float(round(roi, 2)),
        }

        path = os.path.join(OUTPUT_DIR, 'ab_test_results.json')
        with open(path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Saved: {path}")
        return results

    def run_all(self):
        auc_pr = self.plot_precision_recall_curve()
        _, optimal_row = self.optimize_threshold()
        ab_results = self.simulate_ab_test()
        return auc_pr, optimal_row, ab_results


if __name__ == '__main__':
    from src.data_loader import DataLoader
    from src.features import FeatureEngineer

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    loader = DataLoader()
    loader.load(os.path.join(base, 'data', 'WA_Fn-UseC_-HR-Employee-Attrition.csv'))
    loader.clean()
    loader.split()

    fe = FeatureEngineer()
    X_train, y_train = fe.fit_transform(loader.X_train, loader.y_train)
    X_test = fe.transform(loader.X_test)

    artifact = joblib.load(os.path.join(MODELS_DIR, 'best_model.pkl'))
    model = artifact['model']
    feature_names = artifact['feature_names']

    X_test_df = pd.DataFrame(X_test, columns=feature_names)
    avg_income = loader.df['MonthlyIncome'].mean() if hasattr(loader, 'df') else 6500

    optimizer = ThresholdOptimizer(model, X_test_df, loader.y_test)
    optimizer.run_all()
