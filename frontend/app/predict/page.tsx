'use client'

import { useState } from 'react'
import { Brain, AlertTriangle, CheckCircle, MinusCircle, Loader2, ChevronDown, ChevronUp } from 'lucide-react'

const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

/* ---------- form field definitions ---------- */
type Field = {
  key: string
  label: string
  type: 'number' | 'select'
  options?: string[]
  min?: number
  max?: number
  default?: number | string
}

const SECTIONS: { title: string; fields: Field[] }[] = [
  {
    title: 'Personal Information',
    fields: [
      { key: 'Age', label: 'Age', type: 'number', min: 18, max: 70, default: 30 },
      { key: 'Gender', label: 'Gender', type: 'select', options: ['Male', 'Female'] },
      { key: 'MaritalStatus', label: 'Marital Status', type: 'select', options: ['Single', 'Married', 'Divorced'] },
      { key: 'Education', label: 'Education Level (1-5)', type: 'number', min: 1, max: 5, default: 3 },
      { key: 'EducationField', label: 'Education Field', type: 'select', options: ['Life Sciences', 'Medical', 'Marketing', 'Technical Degree', 'Human Resources', 'Other'] },
      { key: 'DistanceFromHome', label: 'Distance From Home (miles)', type: 'number', min: 0, max: 100, default: 10 },
    ],
  },
  {
    title: 'Job Details',
    fields: [
      { key: 'Department', label: 'Department', type: 'select', options: ['Research & Development', 'Sales', 'Human Resources'] },
      { key: 'JobRole', label: 'Job Role', type: 'select', options: ['Sales Executive', 'Research Scientist', 'Laboratory Technician', 'Manufacturing Director', 'Healthcare Representative', 'Manager', 'Sales Representative', 'Research Director', 'Human Resources'] },
      { key: 'JobLevel', label: 'Job Level (1-5)', type: 'number', min: 1, max: 5, default: 2 },
      { key: 'BusinessTravel', label: 'Business Travel', type: 'select', options: ['Non-Travel', 'Travel_Rarely', 'Travel_Frequently'] },
      { key: 'OverTime', label: 'Works Overtime?', type: 'select', options: ['No', 'Yes'] },
      { key: 'JobInvolvement', label: 'Job Involvement (1-4)', type: 'number', min: 1, max: 4, default: 3 },
    ],
  },
  {
    title: 'Experience & Tenure',
    fields: [
      { key: 'TotalWorkingYears', label: 'Total Working Years', type: 'number', min: 0, max: 40, default: 8 },
      { key: 'NumCompaniesWorked', label: 'Number of Companies Worked', type: 'number', min: 0, max: 10, default: 2 },
      { key: 'YearsAtCompany', label: 'Years at Company', type: 'number', min: 0, max: 40, default: 4 },
      { key: 'YearsInCurrentRole', label: 'Years in Current Role', type: 'number', min: 0, max: 20, default: 2 },
      { key: 'YearsSinceLastPromotion', label: 'Years Since Last Promotion', type: 'number', min: 0, max: 15, default: 1 },
      { key: 'YearsWithCurrManager', label: 'Years With Current Manager', type: 'number', min: 0, max: 20, default: 3 },
      { key: 'TrainingTimesLastYear', label: 'Training Times Last Year', type: 'number', min: 0, max: 10, default: 3 },
    ],
  },
  {
    title: 'Compensation',
    fields: [
      { key: 'MonthlyIncome', label: 'Monthly Income ($)', type: 'number', min: 1000, max: 20000, default: 5000 },
      { key: 'DailyRate', label: 'Daily Rate ($)', type: 'number', min: 100, max: 1500, default: 800 },
      { key: 'HourlyRate', label: 'Hourly Rate ($)', type: 'number', min: 30, max: 100, default: 65 },
      { key: 'MonthlyRate', label: 'Monthly Rate ($)', type: 'number', min: 2000, max: 27000, default: 14000 },
      { key: 'PercentSalaryHike', label: 'Salary Hike (%)', type: 'number', min: 10, max: 25, default: 14 },
      { key: 'StockOptionLevel', label: 'Stock Option Level (0-3)', type: 'number', min: 0, max: 3, default: 1 },
    ],
  },
  {
    title: 'Satisfaction & Performance',
    fields: [
      { key: 'JobSatisfaction', label: 'Job Satisfaction (1-4)', type: 'number', min: 1, max: 4, default: 3 },
      { key: 'EnvironmentSatisfaction', label: 'Environment Satisfaction (1-4)', type: 'number', min: 1, max: 4, default: 3 },
      { key: 'RelationshipSatisfaction', label: 'Relationship Satisfaction (1-4)', type: 'number', min: 1, max: 4, default: 3 },
      { key: 'WorkLifeBalance', label: 'Work-Life Balance (1-4)', type: 'number', min: 1, max: 4, default: 3 },
      { key: 'PerformanceRating', label: 'Performance Rating (1-4)', type: 'number', min: 1, max: 4, default: 3 },
    ],
  },
]

const defaultForm = Object.fromEntries(
  SECTIONS.flatMap(s => s.fields).map(f => [f.key, f.default ?? (f.type === 'select' ? f.options![0] : f.min ?? 0)])
)

type PredictResult = {
  attrition_probability: number
  attrition_risk: 'High' | 'Medium' | 'Low'
  top_3_risk_factors: string[]
  recommended_actions: string[]
}

const riskConfig = {
  High:   { color: 'text-red-400',   bg: 'bg-red-900/20 border-red-800/50',   icon: AlertTriangle,  label: 'High Risk' },
  Medium: { color: 'text-amber-400', bg: 'bg-amber-900/20 border-amber-800/50', icon: MinusCircle,   label: 'Medium Risk' },
  Low:    { color: 'text-green-400', bg: 'bg-green-900/20 border-green-800/50', icon: CheckCircle,  label: 'Low Risk' },
}

function ProbabilityRing({ probability }: { probability: number }) {
  const r = 54
  const circ = 2 * Math.PI * r
  const offset = circ * (1 - probability)
  const color = probability >= 0.65 ? '#f87171' : probability >= 0.35 ? '#fbbf24' : '#4ade80'

  return (
    <div className="relative w-36 h-36 flex items-center justify-center mx-auto">
      <svg className="rotate-[-90deg]" width="144" height="144">
        <circle cx="72" cy="72" r={r} fill="none" stroke="#1e293b" strokeWidth="10" />
        <circle
          cx="72" cy="72" r={r}
          fill="none"
          stroke={color}
          strokeWidth="10"
          strokeLinecap="round"
          strokeDasharray={circ}
          strokeDashoffset={offset}
          style={{ transition: 'stroke-dashoffset 1s ease' }}
        />
      </svg>
      <div className="absolute text-center">
        <div className="text-2xl font-bold" style={{ color }}>{(probability * 100).toFixed(1)}%</div>
        <div className="text-slate-500 text-xs">Risk Score</div>
      </div>
    </div>
  )
}

export default function PredictPage() {
  const [form, setForm] = useState<Record<string, string | number>>(defaultForm)
  const [openSections, setOpenSections] = useState<Record<number, boolean>>({ 0: true })
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<PredictResult | null>(null)
  const [error, setError] = useState('')

  const toggleSection = (i: number) => setOpenSections(prev => ({ ...prev, [i]: !prev[i] }))

  const handleChange = (key: string, val: string) => {
    setForm(prev => ({
      ...prev,
      [key]: isNaN(Number(val)) || val === '' ? val : Number(val),
    }))
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setLoading(true)
    setError('')
    setResult(null)
    try {
      const res = await fetch(`${API}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(form),
      })
      if (!res.ok) {
        const err = await res.json()
        throw new Error(err.detail || 'Prediction failed')
      }
      const data = await res.json()
      setResult(data)
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : 'Could not connect to API. Make sure the backend is running.')
    } finally {
      setLoading(false)
    }
  }

  const cfg = result ? riskConfig[result.attrition_risk] : null

  return (
    <div className="max-w-5xl mx-auto px-6 py-12">
      <div className="mb-10">
        <div className="flex items-center gap-3 mb-3">
          <div className="w-9 h-9 rounded-xl bg-indigo-600/20 flex items-center justify-center">
            <Brain size={18} className="text-indigo-400" />
          </div>
          <h1 className="text-2xl font-bold">Attrition Risk Predictor</h1>
        </div>
        <p className="text-slate-400 text-sm">
          Fill in the employee profile below. The model will return an attrition probability,
          risk category, top drivers, and recommended HR actions.
        </p>
      </div>

      <form onSubmit={handleSubmit} className="space-y-4">
        {SECTIONS.map((section, si) => (
          <div key={si} className="card overflow-hidden">
            <button
              type="button"
              className="w-full flex items-center justify-between px-6 py-4 text-left hover:bg-slate-800/40 transition-colors"
              onClick={() => toggleSection(si)}
            >
              <span className="font-semibold text-slate-200 text-sm">{section.title}</span>
              {openSections[si] ? <ChevronUp size={16} className="text-slate-400" /> : <ChevronDown size={16} className="text-slate-400" />}
            </button>
            {openSections[si] && (
              <div className="px-6 pb-6 border-t border-slate-700/50">
                <div className="grid grid-cols-2 md:grid-cols-3 gap-4 mt-4">
                  {section.fields.map(f => (
                    <div key={f.key}>
                      <label className="block text-slate-400 text-xs mb-1.5 font-medium">{f.label}</label>
                      {f.type === 'select' ? (
                        <select
                          value={String(form[f.key])}
                          onChange={e => handleChange(f.key, e.target.value)}
                        >
                          {f.options!.map(o => <option key={o} value={o}>{o}</option>)}
                        </select>
                      ) : (
                        <input
                          type="number"
                          min={f.min}
                          max={f.max}
                          value={String(form[f.key])}
                          onChange={e => handleChange(f.key, e.target.value)}
                        />
                      )}
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        ))}

        <div className="flex justify-center pt-2">
          <button type="submit" className="btn-primary flex items-center gap-2 px-8 py-3" disabled={loading}>
            {loading ? <Loader2 size={16} className="animate-spin" /> : <Brain size={16} />}
            {loading ? 'Analyzing...' : 'Predict Attrition Risk'}
          </button>
        </div>
      </form>

      {error && (
        <div className="mt-6 p-4 rounded-xl border border-red-800/50 bg-red-900/10 text-red-400 text-sm">
          {error}
        </div>
      )}

      {result && cfg && (
        <div className="mt-8 animate-fadein">
          <h2 className="text-lg font-bold mb-4 text-center">Prediction Result</h2>
          <div className="grid md:grid-cols-2 gap-6">

            {/* Probability + risk */}
            <div className={`card p-6 flex flex-col items-center gap-4 border ${cfg.bg}`}>
              <ProbabilityRing probability={result.attrition_probability} />
              <div className={`flex items-center gap-2 px-4 py-1.5 rounded-full border text-sm font-semibold ${cfg.bg} ${cfg.color}`}>
                {(() => { const Icon = cfg.icon; return <Icon size={14} /> })()}
                {cfg.label}
              </div>
              <p className="text-slate-500 text-xs text-center max-w-xs">
                {result.attrition_risk === 'High'
                  ? 'This employee is at significant risk of leaving. Immediate HR action recommended.'
                  : result.attrition_risk === 'Medium'
                  ? 'Moderate risk detected. Schedule a check-in and review satisfaction drivers.'
                  : 'Low attrition risk. Continue current engagement practices.'}
              </p>
            </div>

            {/* Drivers + actions */}
            <div className="flex flex-col gap-4">
              <div className="card p-5">
                <h3 className="text-sm font-semibold text-slate-300 mb-3">Top 3 Risk Factors</h3>
                <div className="flex flex-col gap-2">
                  {result.top_3_risk_factors.map((f, i) => (
                    <div key={i} className="flex items-center gap-3 p-2.5 rounded-lg bg-slate-900/50 border border-slate-700/50">
                      <span className="text-indigo-500 font-mono text-xs font-bold">#{i + 1}</span>
                      <span className="text-slate-300 text-sm font-mono">{f}</span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="card p-5">
                <h3 className="text-sm font-semibold text-slate-300 mb-3">Recommended HR Actions</h3>
                <div className="flex flex-col gap-2">
                  {result.recommended_actions.map((a, i) => (
                    <div key={i} className="flex items-start gap-2.5 text-slate-400 text-xs leading-relaxed">
                      <CheckCircle size={13} className="text-green-500 mt-0.5 shrink-0" />
                      {a}
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
