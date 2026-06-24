'use client'

import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Cell, Legend,
} from 'recharts'

const DEPT_DATA = [
  { dept: 'Sales',   rate: 20.6, fill: '#f87171' },
  { dept: 'HR',      rate: 18.9, fill: '#fb923c' },
  { dept: 'R&D',     rate: 13.8, fill: '#4ade80' },
]

const OT_DATA = [
  { label: 'OverTime: Yes', rate: 30.5, fill: '#f87171' },
  { label: 'OverTime: No',  rate: 10.4, fill: '#4ade80' },
]

const AGE_DATA = [
  { group: '<30',   rate: 25.9, fill: '#f87171' },
  { group: '30-40', rate: 13.7, fill: '#fb923c' },
  { group: '40-50', rate: 10.6, fill: '#4ade80' },
  { group: '>50',   rate: 12.6, fill: '#a3e635' },
]

const ROLE_DATA = [
  { role: 'Sales Rep',       rate: 39.8, fill: '#f87171' },
  { role: 'Lab Technician',  rate: 23.9, fill: '#fb923c' },
  { role: 'HR',              rate: 23.1, fill: '#fbbf24' },
  { role: 'Sales Executive', rate: 17.5, fill: '#facc15' },
  { role: 'R&D Scientist',   rate: 16.2, fill: '#a3e635' },
]

const SHAP_DATA = [
  { feature: 'EduField_LifeSci', value: 1.173 },
  { feature: 'EduField_Medical', value: 1.096 },
  { feature: 'MaritalSt_Single', value: 0.996 },
  { feature: 'MonthlyIncome',    value: 0.896 },
  { feature: 'Dept_Sales',       value: 0.777 },
]

const tooltipStyle = {
  contentStyle: { background: '#1e293b', border: '1px solid #334155', borderRadius: 8, fontSize: 12 },
  labelStyle: { color: '#94a3b8' },
  itemStyle: { color: '#f8fafc' },
}

export function DeptChart() {
  return (
    <ResponsiveContainer width="100%" height={220}>
      <BarChart data={DEPT_DATA} margin={{ top: 10, right: 20, left: 0, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
        <XAxis dataKey="dept" tick={{ fill: '#94a3b8', fontSize: 12 }} axisLine={false} tickLine={false} />
        <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} tickFormatter={v => `${v}%`} domain={[0, 30]} />
        <Tooltip {...tooltipStyle} formatter={(v) => [`${v}%`, 'Attrition Rate']} />
        <Bar dataKey="rate" radius={[6, 6, 0, 0]}>
          {DEPT_DATA.map((d, i) => <Cell key={i} fill={d.fill} />)}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}

export function OvertimeChart() {
  return (
    <ResponsiveContainer width="100%" height={220}>
      <BarChart data={OT_DATA} margin={{ top: 10, right: 20, left: 0, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
        <XAxis dataKey="label" tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} />
        <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} tickFormatter={v => `${v}%`} domain={[0, 40]} />
        <Tooltip {...tooltipStyle} formatter={(v) => [`${v}%`, 'Attrition Rate']} />
        <Bar dataKey="rate" radius={[6, 6, 0, 0]}>
          {OT_DATA.map((d, i) => <Cell key={i} fill={d.fill} />)}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}

export function AgeChart() {
  return (
    <ResponsiveContainer width="100%" height={220}>
      <BarChart data={AGE_DATA} margin={{ top: 10, right: 20, left: 0, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
        <XAxis dataKey="group" tick={{ fill: '#94a3b8', fontSize: 12 }} axisLine={false} tickLine={false} />
        <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} tickFormatter={v => `${v}%`} domain={[0, 35]} />
        <Tooltip {...tooltipStyle} formatter={(v) => [`${v}%`, 'Attrition Rate']} />
        <Bar dataKey="rate" radius={[6, 6, 0, 0]}>
          {AGE_DATA.map((d, i) => <Cell key={i} fill={d.fill} />)}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}

export function JobRoleChart() {
  return (
    <ResponsiveContainer width="100%" height={240}>
      <BarChart data={ROLE_DATA} layout="vertical" margin={{ top: 0, right: 40, left: 10, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
        <XAxis type="number" tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} tickFormatter={v => `${v}%`} domain={[0, 50]} />
        <YAxis type="category" dataKey="role" tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} width={105} />
        <Tooltip {...tooltipStyle} formatter={(v) => [`${v}%`, 'Attrition Rate']} />
        <Bar dataKey="rate" radius={[0, 6, 6, 0]}>
          {ROLE_DATA.map((d, i) => <Cell key={i} fill={d.fill} />)}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}

export function SHAPChart() {
  return (
    <ResponsiveContainer width="100%" height={220}>
      <BarChart data={SHAP_DATA} layout="vertical" margin={{ top: 0, right: 40, left: 10, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
        <XAxis type="number" tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} domain={[0, 1.4]} />
        <YAxis type="category" dataKey="feature" tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} width={130} />
        <Tooltip {...tooltipStyle} formatter={(v) => [typeof v === 'number' ? v.toFixed(3) : v, 'Mean |SHAP|']} />
        <Bar dataKey="value" fill="#6366f1" radius={[0, 6, 6, 0]} />
      </BarChart>
    </ResponsiveContainer>
  )
}

export function ModelComparisonChart() {
  const data = [
    { model: 'Logistic Reg', auc: 0.809, f1: 0.495 },
    { model: 'Random Forest', auc: 0.796, f1: 0.319 },
    { model: 'XGBoost', auc: 0.787, f1: 0.378 },
    { model: 'Grad Boost', auc: 0.780, f1: 0.423 },
  ]
  return (
    <ResponsiveContainer width="100%" height={240}>
      <BarChart data={data} margin={{ top: 10, right: 20, left: 0, bottom: 20 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
        <XAxis dataKey="model" tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} angle={-10} textAnchor="end" />
        <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} axisLine={false} tickLine={false} domain={[0, 1]} />
        <Tooltip {...tooltipStyle} />
        <Legend wrapperStyle={{ fontSize: 12, color: '#94a3b8', paddingTop: 8 }} />
        <Bar dataKey="auc" name="AUC-ROC" fill="#6366f1" radius={[4, 4, 0, 0]} />
        <Bar dataKey="f1"  name="F1 (Attrition)" fill="#06b6d4" radius={[4, 4, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  )
}
