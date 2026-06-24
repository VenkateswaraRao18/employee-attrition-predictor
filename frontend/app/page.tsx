import Link from 'next/link'
import { Brain, BarChart2, LayoutDashboard, TrendingDown, DollarSign, Target, Zap } from 'lucide-react'

const stats = [
  { label: 'Employees Analyzed',  value: '1,470',   sub: 'IBM HR dataset' },
  { label: 'Attrition Rate',      value: '16.12%',  sub: 'Baseline in dataset' },
  { label: 'Model AUC-ROC',       value: '80.9%',   sub: 'Best model on test set' },
  { label: 'Projected ROI',       value: '1,514%',  sub: 'Via targeted intervention' },
]

const features = [
  {
    href: '/predict',
    icon: Brain,
    color: 'indigo',
    title: 'Live Prediction',
    desc: 'Enter any employee profile and get an attrition probability score with top risk drivers and recommended HR actions — powered by a Logistic Regression model trained on SMOTE-augmented data.',
    cta: 'Try the predictor →',
  },
  {
    href: '/dashboard',
    icon: LayoutDashboard,
    color: 'violet',
    title: 'EDA Dashboard',
    desc: 'Interactive charts covering attrition by department, overtime impact, age group trends, and satisfaction scores. Built directly from the IBM HR dataset with no fabricated numbers.',
    cta: 'Explore charts →',
  },
  {
    href: '/results',
    icon: BarChart2,
    color: 'cyan',
    title: 'Model Results',
    desc: 'Full model comparison across Logistic Regression, Random Forest, XGBoost, and Gradient Boosting. Plus SHAP feature importance, threshold optimization, and A/B test simulation.',
    cta: 'View results →',
  },
]

const pipeline = [
  { step: '01', title: 'Data Loading',        desc: '1,470 employees, 35 features, zero missing values. Four zero-variance columns dropped.' },
  { step: '02', title: 'EDA',                 desc: '7 exploratory plots revealing overtime (30.5% vs 10.4%) and department patterns.' },
  { step: '03', title: 'Feature Engineering', desc: '4 new features (IncomePerAge, TotalSatisfaction, TenureRatio, PromotionLag) + SMOTE.' },
  { step: '04', title: 'Model Training',      desc: '5-fold StratifiedKFold across 4 models. Best: Logistic Regression at AUC-ROC 0.8090.' },
  { step: '05', title: 'SHAP Explainability', desc: 'Global importance + per-employee waterfall plots to surface actionable HR insights.' },
  { step: '06', title: 'Threshold + A/B',     desc: 'Business cost optimization (FN=$5K, FP=$500) + A/B simulation saving $468K/year.' },
]

const stack = ['Python', 'scikit-learn', 'XGBoost', 'SHAP', 'SMOTE', 'FastAPI', 'scipy.stats', 'Next.js', 'Recharts', 'Tailwind CSS']

export default function Home() {
  return (
    <div className="max-w-7xl mx-auto px-6 py-16">

      {/* Hero */}
      <div className="text-center mb-20">
        <div className="inline-flex items-center gap-2 px-4 py-1.5 rounded-full border border-indigo-800/60 bg-indigo-900/20 text-indigo-400 text-sm font-medium mb-6">
          <Zap size={13} />
          Data Science Portfolio Project
        </div>
        <h1 className="text-5xl sm:text-6xl font-bold leading-tight mb-6">
          Employee{' '}
          <span className="gradient-text">Attrition</span>
          <br />Predictor
        </h1>
        <p className="text-slate-400 text-lg max-w-2xl mx-auto mb-10 leading-relaxed">
          An end-to-end machine learning pipeline that identifies which employees are likely to
          leave, explains the business drivers behind every prediction, and simulates the ROI
          of proactive HR interventions.
        </p>
        <div className="flex flex-wrap gap-4 justify-center">
          <Link href="/predict" className="btn-primary flex items-center gap-2 text-sm">
            <Brain size={16} />
            Try Live Prediction
          </Link>
          <Link
            href="/dashboard"
            className="flex items-center gap-2 px-6 py-2.5 rounded-lg border border-slate-700 text-slate-300 hover:border-slate-500 hover:text-white transition-colors text-sm font-semibold"
          >
            <LayoutDashboard size={16} />
            View Dashboard
          </Link>
        </div>
      </div>

      {/* Stats */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-20">
        {stats.map((s) => (
          <div key={s.label} className="card p-6 text-center">
            <div className="text-3xl font-bold text-indigo-400 mb-1">{s.value}</div>
            <div className="text-slate-200 font-medium text-sm mb-0.5">{s.label}</div>
            <div className="text-slate-500 text-xs">{s.sub}</div>
          </div>
        ))}
      </div>

      {/* Features */}
      <div className="mb-20">
        <h2 className="text-2xl font-bold text-center mb-3">What&apos;s Inside</h2>
        <p className="text-slate-500 text-center mb-10 text-sm">Three tools built on top of real model outputs</p>
        <div className="grid md:grid-cols-3 gap-6">
          {features.map((f) => {
            const Icon = f.icon
            const colorMap: Record<string, string> = {
              indigo: 'bg-indigo-600/15 text-indigo-400 group-hover:bg-indigo-600/25',
              violet: 'bg-violet-600/15 text-violet-400 group-hover:bg-violet-600/25',
              cyan:   'bg-cyan-600/15 text-cyan-400 group-hover:bg-cyan-600/25',
            }
            return (
              <Link key={f.href} href={f.href} className="card card-hover group p-7 flex flex-col gap-4 cursor-pointer">
                <div className={`w-11 h-11 rounded-xl flex items-center justify-center transition-colors ${colorMap[f.color]}`}>
                  <Icon size={22} />
                </div>
                <div>
                  <h3 className="font-semibold text-slate-100 mb-2">{f.title}</h3>
                  <p className="text-slate-400 text-sm leading-relaxed">{f.desc}</p>
                </div>
                <span className="text-indigo-400 text-sm font-medium mt-auto">{f.cta}</span>
              </Link>
            )
          })}
        </div>
      </div>

      {/* Pipeline */}
      <div className="mb-20">
        <h2 className="text-2xl font-bold text-center mb-3">ML Pipeline</h2>
        <p className="text-slate-500 text-center mb-10 text-sm">6-step end-to-end workflow from raw CSV to deployed API</p>
        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-4">
          {pipeline.map((p) => (
            <div key={p.step} className="card p-5 flex gap-4">
              <span className="text-indigo-600 font-mono text-xs font-bold pt-0.5 shrink-0">{p.step}</span>
              <div>
                <div className="font-semibold text-slate-100 text-sm mb-1">{p.title}</div>
                <div className="text-slate-400 text-xs leading-relaxed">{p.desc}</div>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Key insights */}
      <div className="mb-20">
        <h2 className="text-2xl font-bold text-center mb-10">Key Findings</h2>
        <div className="grid md:grid-cols-3 gap-6">
          <div className="card p-6 flex flex-col gap-3">
            <TrendingDown size={24} className="text-red-400" />
            <div className="text-2xl font-bold text-red-400">3×</div>
            <div className="font-semibold text-slate-200 text-sm">Overtime Risk Multiplier</div>
            <p className="text-slate-500 text-xs leading-relaxed">
              Employees on overtime churn at 30.5% vs 10.4% for those who aren&apos;t. The single
              clearest signal in the dataset — large enough to act on before any ML model.
            </p>
          </div>
          <div className="card p-6 flex flex-col gap-3">
            <DollarSign size={24} className="text-green-400" />
            <div className="text-2xl font-bold text-green-400">$468K</div>
            <div className="font-semibold text-slate-200 text-sm">Annual Revenue Saved</div>
            <p className="text-slate-500 text-xs leading-relaxed">
              Simulated A/B test on top 20% risk employees with a 30% intervention effect.
              Intervention cost: $29K. Projected net ROI: 1,514%. Power analysis suggests
              600–800 employees per arm for statistical significance.
            </p>
          </div>
          <div className="card p-6 flex flex-col gap-3">
            <Target size={24} className="text-amber-400" />
            <div className="text-2xl font-bold text-amber-400">36%</div>
            <div className="font-semibold text-slate-200 text-sm">Cost Reduction via Threshold Tuning</div>
            <p className="text-slate-500 text-xs leading-relaxed">
              Lowering classification threshold from 0.5 to 0.15 increases recall from 48.9% to
              80.9%, cutting total business cost from $131,500 to $84,000 — a saving of $47,500.
            </p>
          </div>
        </div>
      </div>

      {/* Tech stack */}
      <div className="text-center">
        <h2 className="text-2xl font-bold mb-8">Tech Stack</h2>
        <div className="flex flex-wrap justify-center gap-2">
          {stack.map((t) => (
            <span key={t} className="px-3 py-1.5 rounded-full border border-slate-700 text-slate-400 text-xs font-mono">
              {t}
            </span>
          ))}
        </div>
      </div>
    </div>
  )
}
