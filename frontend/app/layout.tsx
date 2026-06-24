import type { Metadata } from 'next'
import './globals.css'
import Navbar from './components/Navbar'

export const metadata: Metadata = {
  title: 'Employee Attrition Predictor',
  description: 'ML-powered employee attrition risk prediction with SHAP explainability and A/B test simulation',
}

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <Navbar />
        <main className="min-h-screen">{children}</main>
        <footer className="border-t border-slate-800 mt-20 py-8 text-center text-slate-500 text-sm">
          <p>
            Built by{' '}
            <span className="text-indigo-400 font-medium">Venkateswararao Jannegorla</span>
            &nbsp;·&nbsp;IBM HR Analytics Dataset&nbsp;·&nbsp;
            Logistic Regression · SHAP · FastAPI · Next.js
          </p>
        </footer>
      </body>
    </html>
  )
}
