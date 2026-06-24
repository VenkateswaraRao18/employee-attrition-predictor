import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_auc_score,
    average_precision_score, f1_score
)
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FIGURES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'outputs', 'figures')
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'outputs', 'models')
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

MODELS = {
    'Logistic Regression': LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(class_weight='balanced', n_estimators=200, random_state=42),
    'XGBoost': XGBClassifier(scale_pos_weight=5, n_estimators=200, random_state=42, eval_metric='logloss', verbosity=0),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, random_state=42),
}


class ModelTrainer:
    def __init__(self):
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        self.feature_names = None

    def cross_validate_all(self, X_train, y_train):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        print("\n=== Cross-Validation Results (5-Fold) ===")
        for name, model in MODELS.items():
            scores = cross_validate(
                model, X_train, y_train, cv=cv,
                scoring=['roc_auc', 'f1', 'precision', 'recall'],
                n_jobs=-1
            )
            self.results[name] = {
                'cv_auc': scores['test_roc_auc'].mean(),
                'cv_auc_std': scores['test_roc_auc'].std(),
                'cv_f1': scores['test_f1'].mean(),
                'cv_f1_std': scores['test_f1'].std(),
                'cv_precision': scores['test_precision'].mean(),
                'cv_recall': scores['test_recall'].mean(),
            }
            print(f"\n{name}:")
            print(f"  AUC-ROC:   {scores['test_roc_auc'].mean():.4f} ± {scores['test_roc_auc'].std():.4f}")
            print(f"  F1:        {scores['test_f1'].mean():.4f} ± {scores['test_f1'].std():.4f}")
            print(f"  Precision: {scores['test_precision'].mean():.4f}")
            print(f"  Recall:    {scores['test_recall'].mean():.4f}")

    def train_and_evaluate(self, X_train, y_train, X_test, y_test, feature_names=None):
        self.feature_names = feature_names or (
            X_train.columns.tolist() if hasattr(X_train, 'columns') else None
        )
        print("\n=== Test Set Evaluation ===")
        best_f1 = -1

        for name, model in MODELS.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]

            auc = roc_auc_score(y_test, y_proba)
            auc_pr = average_precision_score(y_test, y_proba)
            f1 = f1_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, output_dict=True)

            self.results[name].update({
                'model': model,
                'test_auc': auc,
                'test_auc_pr': auc_pr,
                'test_f1': f1,
                'test_precision': report['1']['precision'],
                'test_recall': report['1']['recall'],
                'y_pred': y_pred,
                'y_proba': y_proba,
            })

            print(f"\n{name}:")
            print(f"  AUC-ROC: {auc:.4f}  |  AUC-PR: {auc_pr:.4f}")
            print(f"  F1 (Attrition=Yes): {f1:.4f}")
            print(classification_report(y_test, y_pred))

            # Confusion matrix plot
            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                        xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'])
            ax.set_title(f'Confusion Matrix — {name}')
            ax.set_ylabel('Actual')
            ax.set_xlabel('Predicted')
            safe_name = name.replace(' ', '_')
            path = os.path.join(FIGURES_DIR, f'confusion_matrix_{safe_name}.png')
            plt.savefig(path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"  Saved: {path}")

            if f1 > best_f1 or (f1 == best_f1 and auc > self.results.get(self.best_model_name, {}).get('test_auc', 0)):
                best_f1 = f1
                self.best_model_name = name
                self.best_model = model

        print(f"\n*** Best model: {self.best_model_name} ***")

    def save_best_model(self):
        path = os.path.join(MODELS_DIR, 'best_model.pkl')
        joblib.dump({
            'model': self.best_model,
            'model_name': self.best_model_name,
            'feature_names': self.feature_names,
        }, path)
        print(f"Best model saved: {path}")
        return path

    def plot_model_comparison(self):
        names = list(MODELS.keys())
        aucs = [self.results[n]['test_auc'] for n in names]
        f1s = [self.results[n]['test_f1'] for n in names]

        x = np.arange(len(names))
        width = 0.35
        fig, ax = plt.subplots(figsize=(10, 6))
        bars1 = ax.bar(x - width/2, aucs, width, label='AUC-ROC', color='#4C72B0')
        bars2 = ax.bar(x + width/2, f1s, width, label='F1 (Attrition=Yes)', color='#DD8452')

        for bar in bars1:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{bar.get_height():.3f}', ha='center', fontsize=9)
        for bar in bars2:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{bar.get_height():.3f}', ha='center', fontsize=9)

        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=15, ha='right')
        ax.set_ylim(0, 1.1)
        ax.set_ylabel('Score')
        ax.set_title('Model Comparison — AUC-ROC vs F1 Score')
        ax.legend()
        path = os.path.join(FIGURES_DIR, 'model_comparison.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {path}")

    def get_summary(self):
        rows = []
        for name in MODELS.keys():
            r = self.results[name]
            rows.append({
                'Model': name,
                'AUC-ROC': round(r['test_auc'], 4),
                'F1 (Attrition=Yes)': round(r['test_f1'], 4),
                'Precision': round(r['test_precision'], 4),
                'Recall': round(r['test_recall'], 4),
            })
        return pd.DataFrame(rows)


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

    trainer = ModelTrainer()
    trainer.cross_validate_all(X_train, y_train)
    trainer.train_and_evaluate(X_train, y_train, X_test, loader.y_test, feature_names=fe.feature_names)
    trainer.save_best_model()
    trainer.plot_model_comparison()
    print("\n=== Summary Table ===")
    print(trainer.get_summary().to_string(index=False))
