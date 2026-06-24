import { BarChart2, FlaskConical, Target, Zap } from 'lucide-react'
import { ModelComparisonChart, SHAPChart } from '../components/DashboardCharts'

const models = [
  { name: 'Logistic Regression', auc: 0.8090, aucpr: 0.5628, f1: 0.4946, prec: 0.5000, recall: 0.4894, best: true },
  { name: 'Random Forest',       auc: 0.7961, aucpr: 0.4425, f1: 0.3188, prec: 0.5000, recall: 0.2340, best: false },
  { name: 'XGBoost',             auc: 0.7873, aucpr: 0.5228, f1: 0.3784, prec: 0.5185, recall: 0.2979, best: false },
  { name: 'Gradient Boosting',   auc: 0.7799, aucpr: 0.5080, f1: 0.4225, prec: 0.6250, recall: 0.3191, best: false },
]

const shapFeatures = [
  { feature: 'EducationField_Life Sciences', shap: 1.173, insight: 'Life Sciences grads show disproportionately high attrition in this dataset' },
  { feature: 'EducationField_Medical',       shap: 1.096, insight: 'Medical field employees face elevated exit risk, likely due to external market demand' },
  { feature: 'MaritalStatus_Single',         shap: 0.996, insight: 'Single employees are more mobile and face fewer relocation barriers' },
  { feature: 'MonthlyIncome',                shap: 0.896, insight: 'Lower compensation is a consistent driver — lower pay pushes the probability up' },
  { feature: 'Department_Sales',             shap: 0.777, insight: 'Sales department carries above-average attrition risk, consistent with EDA findings' },
]

export default function ResultsPage() {
  return (
    <div className="max-w-7xl mx-auto px-6 py-12">

      {/* Header */}
      <div className="mb-10">
        <div className="flex items-center gap-3 mb-3">
          <div className="w-9 h-9 rounded-xl bg-cyan-600/20 flex items-center justify-center">
            <BarChart2 size={18} className="text-cyan-400" />
          </div>
          <h1 className="text-2xl font-bold">Model Results</h1>
        </div>
        <p className="text-slate-400 text-sm max-w-2xl">
          Full comparison of four models on the held-out test set, SHAP feature importance,
          threshold optimization, and A/B test simulation — all from real computation.
        </p>
      </div>

      {/* Model comparison */}
      <div className="card p-6 mb-6">
        <div className="flex items-center gap-2 mb-1">
          <Zap size={16} className="text-indigo-400" />
          <h2 className="font-semibold text-slate-200 text-sm">Model Comparison — Test Set</h2>
        </div>
        <p className="text-slate-500 text-xs mb-6">
          Best model selected by highest F1 on the minority class (Attrition=Yes).
          Cross-validation used 5-fold StratifiedKFold on SMOTE-augmented training data.
        </p>

        <div className="mb-6">
          <ModelComparisonChart />
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-slate-700">
                {['Model', 'AUC-ROC', 'AUC-PR', 'F1 (Attrition=Yes)', 'Precision', 'Recall'].map(h => (
                  <th key={h} className="text-left py-2.5 pr-4 text-slate-400 font-medium text-xs">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {models.map(m => (
                <tr key={m.name} className={`border-b border-slate-800 transition-colors ${m.best ? 'bg-indigo-900/10' : 'hover:bg-slate-800/30'}`}>
                  <td className="py-3 pr-4 text-xs">
                    <span className={m.best ? 'text-indigo-300 font-semibold' : 'text-slate-300'}>
                      {m.name}{m.best && ' ✓'}
                    </span>
                  </td>
                  <td className={`py-3 pr-4 text-xs font-mono ${m.best ? 'text-indigo-400 font-bold' : 'text-slate-400'}`}>{m.auc.toFixed(4)}</td>
                  <td className="py-3 pr-4 text-xs font-mono text-slate-400">{m.aucpr.toFixed(4)}</td>
                  <td className={`py-3 pr-4 text-xs font-mono ${m.best ? 'text-indigo-400 font-bold' : 'text-slate-400'}`}>{m.f1.toFixed(4)}</td>
                  <td className="py-3 pr-4 text-xs font-mono text-slate-400">{m.prec.toFixed(4)}</td>
                  <td className="py-3 pr-4 text-xs font-mono text-slate-400">{m.recall.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="text-slate-600 text-xs mt-4">
          Note: High CV scores (AUC 0.95–0.98) reflect SMOTE-augmented folds. The held-out
          test set (no synthetic samples) gives the honest generalization estimate above.
        </p>
      </div>

      <div className="grid md:grid-cols-2 gap-6 mb-6">

        {/* SHAP */}
        <div className="card p-6">
          <div className="flex items-center gap-2 mb-1">
            <Zap size={15} className="text-violet-400" />
            <h2 className="font-semibold text-slate-200 text-sm">SHAP Feature Importance</h2>
          </div>
          <p className="text-slate-500 text-xs mb-5">
            Mean absolute SHAP value — how much each feature shifts the prediction on average.
          </p>
          <SHAPChart />
        </div>

        {/* SHAP insights */}
        <div className="card p-6">
          <div className="flex items-center gap-2 mb-1">
            <Zap size={15} className="text-violet-400" />
            <h2 className="font-semibold text-slate-200 text-sm">Top 5 Attrition Drivers</h2>
          </div>
          <p className="text-slate-500 text-xs mb-5">Business interpretation of each top feature.</p>
          <div className="flex flex-col gap-3">
            {shapFeatures.map((f, i) => (
              <div key={i} className="p-3.5 rounded-lg bg-slate-900/60 border border-slate-700/40">
                <div className="flex items-center justify-between mb-1">
                  <span className="font-mono text-indigo-300 text-xs">{f.feature}</span>
                  <span className="text-violet-400 text-xs font-bold">{f.shap.toFixed(3)}</span>
                </div>
                <p className="text-slate-500 text-xs leading-relaxed">{f.insight}</p>
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="grid md:grid-cols-2 gap-6">

        {/* Threshold optimization */}
        <div className="card p-6">
          <div className="flex items-center gap-2 mb-1">
            <Target size={15} className="text-amber-400" />
            <h2 className="font-semibold text-slate-200 text-sm">Threshold Optimization</h2>
          </div>
          <p className="text-slate-500 text-xs mb-6">
            Business cost minimized using FN = $5,000 (missed attrition) and FP = $500 (false alarm).
          </p>

          <div className="grid grid-cols-2 gap-3 mb-5">
            {[
              { label: 'Default Threshold',   val: '0.50',    sub: '$131,500 cost' },
              { label: 'Optimal Threshold',   val: '0.15',    sub: '$84,000 cost', highlight: true },
              { label: 'Recall at Optimal',   val: '80.9%',   sub: 'vs 48.9% at 0.5' },
              { label: 'Cost Saving',         val: '$47,500', sub: '36% reduction',  highlight: true },
            ].map(item => (
              <div key={item.label} className={`p-3 rounded-lg border ${item.highlight ? 'border-amber-800/50 bg-amber-900/10' : 'border-slate-700/50 bg-slate-900/40'}`}>
                <div className={`text-lg font-bold ${item.highlight ? 'text-amber-400' : 'text-slate-200'}`}>{item.val}</div>
                <div className="text-slate-300 text-xs font-medium mt-0.5">{item.label}</div>
                <div className="text-slate-500 text-xs">{item.sub}</div>
              </div>
            ))}
          </div>

          <p className="text-slate-600 text-xs leading-relaxed">
            Accepting more false positives (unnecessary HR outreach) is justified when the cost
            of a missed attrition is 10× the cost of a false alarm. The business ultimately
            decides where to draw the line — the model quantifies the trade-off.
          </p>
        </div>

        {/* A/B test */}
        <div className="card p-6">
          <div className="flex items-center gap-2 mb-1">
            <FlaskConical size={15} className="text-green-400" />
            <h2 className="font-semibold text-slate-200 text-sm">A/B Test Simulation</h2>
          </div>
          <p className="text-slate-500 text-xs mb-6">
            Simulated HR intervention on top 20% highest-risk employees with a 30% assumed
            reduction in churn probability. Chi-squared significance test applied.
          </p>

          <div className="grid grid-cols-2 gap-3 mb-5">
            {[
              { label: 'Control Churn Rate',   val: '19.05%',    sub: '56 / 294 employees' },
              { label: 'Treatment Churn Rate', val: '17.01%',    sub: '50 / 294 employees' },
              { label: 'p-value',              val: '0.5917',    sub: 'Not significant (n too small)', warn: true },
              { label: 'Annual Revenue Saved', val: '$468K',     sub: '6 churns prevented', highlight: true },
              { label: 'Intervention Cost',    val: '$29K',      sub: '58 HR outreach sessions' },
              { label: 'Net ROI',              val: '1,514%',    sub: 'At assumed effect size', highlight: true },
            ].map(item => (
              <div key={item.label} className={`p-3 rounded-lg border ${
                item.highlight ? 'border-green-800/50 bg-green-900/10' :
                item.warn ? 'border-red-800/40 bg-red-900/10' :
                'border-slate-700/50 bg-slate-900/40'
              }`}>
                <div className={`text-base font-bold ${item.highlight ? 'text-green-400' : item.warn ? 'text-red-400' : 'text-slate-200'}`}>{item.val}</div>
                <div className="text-slate-300 text-xs font-medium mt-0.5">{item.label}</div>
                <div className="text-slate-500 text-xs">{item.sub}</div>
              </div>
            ))}
          </div>

          <div className="p-3 rounded-lg border border-amber-800/40 bg-amber-900/10">
            <p className="text-amber-300 text-xs leading-relaxed">
              <span className="font-semibold">On the p-value:</span> Not significant because 294 is too small
              a sample. Power analysis shows 600–800 employees per arm are needed at α=0.05, power=0.80.
              The ROI is a business case for running the real experiment — not a confirmed result.
            </p>
          </div>
        </div>
      </div>
    </div>
  )
}
