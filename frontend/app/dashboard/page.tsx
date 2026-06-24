import { LayoutDashboard, TrendingDown, Users, Clock, Briefcase } from 'lucide-react'
import { DeptChart, OvertimeChart, AgeChart, JobRoleChart } from '../components/DashboardCharts'

const insights = [
  { icon: Clock,        color: 'text-red-400',   bg: 'bg-red-900/15',    label: 'Overtime 3× Risk',        value: '30.5% vs 10.4%', sub: 'Attrition rate when working overtime vs not' },
  { icon: TrendingDown, color: 'text-amber-400',  bg: 'bg-amber-900/15',  label: 'Highest-Risk Dept',       value: 'Sales — 20.6%',   sub: 'vs 13.8% in R&D' },
  { icon: Users,        color: 'text-indigo-400', bg: 'bg-indigo-900/15', label: 'Youngest Age Group',      value: '<30 yrs — 25.9%', sub: 'Highest attrition by age segment' },
  { icon: Briefcase,    color: 'text-green-400',  bg: 'bg-green-900/15',  label: 'Highest-Risk Job Role',   value: 'Sales Rep 39.8%', sub: 'vs 16.2% for Research Scientists' },
]

export default function DashboardPage() {
  return (
    <div className="max-w-7xl mx-auto px-6 py-12">

      {/* Header */}
      <div className="mb-10">
        <div className="flex items-center gap-3 mb-3">
          <div className="w-9 h-9 rounded-xl bg-violet-600/20 flex items-center justify-center">
            <LayoutDashboard size={18} className="text-violet-400" />
          </div>
          <h1 className="text-2xl font-bold">EDA Dashboard</h1>
        </div>
        <p className="text-slate-400 text-sm max-w-2xl">
          Exploratory analysis of 1,470 IBM HR employees with a 16.12% attrition rate.
          All numbers are computed directly from the dataset — no estimates.
        </p>
      </div>

      {/* Insight cards */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-10">
        {insights.map((ins) => {
          const Icon = ins.icon
          return (
            <div key={ins.label} className={`card p-5 border border-slate-700`}>
              <div className={`w-9 h-9 rounded-lg ${ins.bg} flex items-center justify-center mb-3`}>
                <Icon size={18} className={ins.color} />
              </div>
              <div className={`text-base font-bold ${ins.color} mb-0.5`}>{ins.value}</div>
              <div className="text-slate-300 text-xs font-medium mb-1">{ins.label}</div>
              <div className="text-slate-500 text-xs">{ins.sub}</div>
            </div>
          )
        })}
      </div>

      {/* Charts grid */}
      <div className="grid md:grid-cols-2 gap-6 mb-6">

        {/* Attrition by Department */}
        <div className="card p-6">
          <h3 className="font-semibold text-slate-200 mb-1 text-sm">Attrition Rate by Department</h3>
          <p className="text-slate-500 text-xs mb-5">
            Sales leads with 20.6% — nearly 50% higher than R&D (13.8%).
          </p>
          <DeptChart />
        </div>

        {/* Overtime */}
        <div className="card p-6">
          <h3 className="font-semibold text-slate-200 mb-1 text-sm">Overtime vs Attrition Rate</h3>
          <p className="text-slate-500 text-xs mb-5">
            The most actionable single feature — a 3× multiplier on attrition risk.
          </p>
          <OvertimeChart />
        </div>

        {/* Age group */}
        <div className="card p-6">
          <h3 className="font-semibold text-slate-200 mb-1 text-sm">Attrition Rate by Age Group</h3>
          <p className="text-slate-500 text-xs mb-5">
            Under-30 employees churn at 25.9% — early career is the highest-risk segment.
          </p>
          <AgeChart />
        </div>

        {/* Job role */}
        <div className="card p-6">
          <h3 className="font-semibold text-slate-200 mb-1 text-sm">Top 5 Job Roles by Attrition Rate</h3>
          <p className="text-slate-500 text-xs mb-5">
            Sales Representatives have nearly 40% attrition — a retention crisis in that role.
          </p>
          <JobRoleChart />
        </div>
      </div>

      {/* Key correlations */}
      <div className="card p-6">
        <h3 className="font-semibold text-slate-200 mb-1 text-sm">Top Numeric Correlations with Attrition</h3>
        <p className="text-slate-500 text-xs mb-6">
          Pearson correlation between each numeric feature and the Attrition binary label.
          Negative correlations mean higher values → lower attrition.
        </p>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-slate-700">
                <th className="text-left py-2 text-slate-400 font-medium text-xs">Feature</th>
                <th className="text-right py-2 text-slate-400 font-medium text-xs">|Correlation|</th>
                <th className="text-left py-2 pl-6 text-slate-400 font-medium text-xs">Direction</th>
                <th className="text-left py-2 pl-4 text-slate-400 font-medium text-xs">Interpretation</th>
              </tr>
            </thead>
            <tbody>
              {[
                { feat: 'TotalWorkingYears',    corr: 0.171, dir: '↓', interp: 'More experience → stays longer' },
                { feat: 'JobLevel',             corr: 0.169, dir: '↓', interp: 'Higher role → lower exit risk' },
                { feat: 'YearsInCurrentRole',   corr: 0.161, dir: '↓', interp: 'Settled in role → less likely to leave' },
                { feat: 'MonthlyIncome',        corr: 0.160, dir: '↓', interp: 'Higher pay → lower attrition' },
                { feat: 'Age',                  corr: 0.159, dir: '↓', interp: 'Older employees are more stable' },
              ].map(r => (
                <tr key={r.feat} className="border-b border-slate-800 hover:bg-slate-800/30 transition-colors">
                  <td className="py-3 font-mono text-indigo-300 text-xs">{r.feat}</td>
                  <td className="py-3 text-right text-slate-300 text-xs">{r.corr.toFixed(3)}</td>
                  <td className="py-3 pl-6 text-green-400 text-xs font-bold">{r.dir}</td>
                  <td className="py-3 pl-4 text-slate-400 text-xs">{r.interp}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="text-slate-600 text-xs mt-4">
          Note: All correlations are weak to moderate (0.15–0.17). Attrition is a complex
          multi-factor outcome — no single feature is sufficient to predict it reliably.
        </p>
      </div>
    </div>
  )
}
