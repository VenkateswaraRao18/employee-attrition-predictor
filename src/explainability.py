import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FIGURES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'outputs', 'figures')
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'outputs', 'models')
os.makedirs(FIGURES_DIR, exist_ok=True)


class SHAPExplainer:
    def __init__(self, model, X_test, feature_names=None):
        self.model = model
        self.X_test = X_test if isinstance(X_test, pd.DataFrame) else pd.DataFrame(X_test, columns=feature_names)
        self.feature_names = self.X_test.columns.tolist()
        self.explainer = None
        self.shap_values = None

    def compute_shap(self):
        print("Computing SHAP values (this may take a moment)...")
        from sklearn.linear_model import LogisticRegression, LinearRegression
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
        from xgboost import XGBClassifier

        if isinstance(self.model, (RandomForestClassifier, GradientBoostingClassifier, XGBClassifier)):
            self.explainer = shap.TreeExplainer(self.model)
            self.shap_values = self.explainer.shap_values(self.X_test)
            if isinstance(self.shap_values, list):
                self.shap_values = self.shap_values[1]
        elif isinstance(self.model, (LogisticRegression, LinearRegression)):
            self.explainer = shap.LinearExplainer(self.model, self.X_test)
            self.shap_values = self.explainer.shap_values(self.X_test)
        else:
            # Fallback: KernelExplainer on a small background sample
            background = shap.sample(self.X_test, 50)
            self.explainer = shap.KernelExplainer(self.model.predict_proba, background)
            self.shap_values = self.explainer.shap_values(self.X_test.iloc[:100])
            if isinstance(self.shap_values, list):
                self.shap_values = self.shap_values[1]

        self.shap_values = np.array(self.shap_values, dtype=float)
        print(f"SHAP values shape: {self.shap_values.shape}")
        return self.shap_values

    def _save(self, name):
        path = os.path.join(FIGURES_DIR, name)
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {path}")

    def plot_summary_bar(self):
        fig, ax = plt.subplots(figsize=(10, 7))
        shap.summary_plot(self.shap_values, self.X_test, plot_type='bar',
                          max_display=20, show=False)
        plt.title('SHAP Feature Importance (Mean |SHAP|)', fontsize=13)
        self._save('shap_summary_bar.png')

    def plot_summary_beeswarm(self):
        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(self.shap_values, self.X_test, max_display=20, show=False)
        plt.title('SHAP Beeswarm — Top 20 Features', fontsize=13)
        self._save('shap_summary_beeswarm.png')

    def plot_dependence(self, feature):
        if feature not in self.feature_names:
            print(f"Feature '{feature}' not found, skipping.")
            return
        fig, ax = plt.subplots(figsize=(8, 5))
        shap.dependence_plot(feature, self.shap_values, self.X_test,
                             interaction_index='auto', show=False, ax=ax)
        ax.set_title(f'SHAP Dependence — {feature}', fontsize=13)
        safe = feature.replace(' ', '_').replace('/', '_')
        self._save(f'shap_dependence_{safe.lower()}.png')

    def plot_waterfall(self, idx, label):
        sv = self.shap_values[idx]
        base = self.explainer.expected_value
        if isinstance(base, (list, np.ndarray)):
            base = float(base[1]) if len(base) > 1 else float(base[0])
        else:
            base = float(base)

        explanation = shap.Explanation(
            values=sv,
            base_values=base,
            data=self.X_test.iloc[idx].values,
            feature_names=self.feature_names,
        )
        fig, ax = plt.subplots(figsize=(10, 7))
        shap.waterfall_plot(explanation, max_display=15, show=False)
        plt.title(f'SHAP Waterfall — {label}', fontsize=13)
        self._save(f'shap_waterfall_{label.replace(" ", "_").lower()}.png')

    def plot_waterfall_samples(self, y_proba):
        high_risk_idx = np.argmax(y_proba)
        low_risk_idx = np.argmin(y_proba)
        print(f"\nHigh-risk employee index: {high_risk_idx} (p={y_proba[high_risk_idx]:.3f})")
        print(f"Low-risk employee index:  {low_risk_idx} (p={y_proba[low_risk_idx]:.3f})")
        self.plot_waterfall(high_risk_idx, 'highrisk')
        self.plot_waterfall(low_risk_idx, 'lowrisk')

    def print_business_insights(self):
        mean_abs_shap = np.abs(self.shap_values).mean(axis=0)
        feature_importance = pd.Series(mean_abs_shap, index=self.feature_names).sort_values(ascending=False)

        insights_map = {
            'OverTime': 'Employees working overtime are significantly more likely to leave',
            'MonthlyIncome': 'Lower income strongly predicts attrition',
            'Age': 'Younger employees show higher attrition risk',
            'TotalWorkingYears': 'Less experienced employees are more likely to leave',
            'YearsAtCompany': 'Short tenure correlates with higher attrition',
            'JobLevel': 'Entry-level employees have higher attrition risk',
            'TotalSatisfaction': 'Low overall satisfaction drives attrition',
            'StockOptionLevel': 'Employees with no stock options are more likely to leave',
            'YearsInCurrentRole': 'Stagnation in current role increases attrition risk',
            'DistanceFromHome': 'Longer commutes increase attrition probability',
        }

        print("\n=== Top 5 Attrition Drivers (SHAP) ===")
        for i, (feat, impact) in enumerate(feature_importance.head(5).items()):
            insight = insights_map.get(feat, f'{feat} has significant impact on attrition')
            print(f"  {i+1}. Feature: {feat:<35} | SHAP Impact: {impact:.4f} | Insight: {insight}")

        return feature_importance.head(10)

    def run_all(self, y_proba):
        self.compute_shap()
        self.plot_summary_bar()
        self.plot_summary_beeswarm()
        self.plot_dependence('OverTime')
        self.plot_dependence('MonthlyIncome')
        self.plot_dependence('Age')
        self.plot_waterfall_samples(y_proba)
        top_features = self.print_business_insights()
        print("\nAll SHAP plots saved.")
        return top_features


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
    y_proba = model.predict_proba(X_test_df)[:, 1]

    explainer = SHAPExplainer(model, X_test_df)
    explainer.run_all(y_proba)
