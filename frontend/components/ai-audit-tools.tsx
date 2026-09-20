'use client'

import { useState } from 'react'
import { Check, CircleHelp, Sparkles } from 'lucide-react'

type ImportMapping = {
  canonical_field: string
  source_column: string
  confidence: 'high' | 'medium' | 'low'
  reason: string
}

type ImportAssistantResponse = {
  source_format: string
  provider: string
  model: string
  mappings: ImportMapping[]
  mapping: Record<string, string>
  missing_required_fields: string[]
  ready_for_review: boolean
  review_notes: string[]
  privacy_note: string
}

type Guidance = {
  executive_summary: string
  why_prioritized: string[]
  possible_legitimate_explanations: string[]
  suggested_audit_procedures: string[]
  documents_to_request: string[]
  questions_for_management: string[]
  assertions_impacted: string[]
  limitations: string[]
}

function AiList({ title, items }: { title: string; items: string[] }) {
  if (!items.length) return null
  return <section className="ai-guidance-section"><strong>{title}</strong><ul>{items.map((item, index) => <li key={`${title}-${index}`}>{item}</li>)}</ul></section>
}

export function AiExplanation({ sessionId, transactionId }: { sessionId: string; transactionId: string }) {
  const [guidance, setGuidance] = useState<Guidance | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const generate = async () => {
    setBusy(true); setError(null)
    try {
      const response = await fetch(`/api/ai/transactions/${encodeURIComponent(sessionId)}/${encodeURIComponent(transactionId)}/explanation`, { method: 'POST', credentials: 'include' })
      const payload = await response.json().catch(() => null)
      if (!response.ok) throw new Error(payload?.detail || 'AI guidance is unavailable right now.')
      setGuidance(payload.guidance as Guidance)
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'AI guidance is unavailable right now.')
    } finally { setBusy(false) }
  }

  return <section className="ai-guidance"><div className="ai-guidance-head"><div><span className="eyebrow">AI AUDIT GUIDANCE</span><p>Generate suggested follow-up from this transaction’s existing evidence.</p></div><button className="secondary-button" onClick={generate} disabled={busy}><Sparkles size={15} />{busy ? 'Preparing guidance…' : guidance ? 'Refresh guidance' : 'Explain with AI'}</button></div>{error && <p className="error-message">{error}</p>}{guidance && <div className="ai-guidance-body"><p className="ai-summary">{guidance.executive_summary}</p><AiList title="Why it was prioritized" items={guidance.why_prioritized} /><AiList title="Possible legitimate explanations" items={guidance.possible_legitimate_explanations} /><AiList title="Suggested audit procedures" items={guidance.suggested_audit_procedures} /><AiList title="Documents to request" items={guidance.documents_to_request} /><AiList title="Questions for management" items={guidance.questions_for_management} /><AiList title="Assertions to consider" items={guidance.assertions_impacted} /><AiList title="Limitations" items={guidance.limitations} /><small><CircleHelp size={12} />AI guidance is based only on the stored LedgerLens evidence. It is not an audit conclusion or fraud determination.</small></div>}</section>
}

export function AiImportAssistant({ file, onUseMapping }: { file: File | null; onUseMapping: (mapping: Record<string, string>) => void }) {
  const [result, setResult] = useState<ImportAssistantResponse | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [applied, setApplied] = useState(false)

  const inspect = async () => {
    if (!file) return
    setBusy(true); setError(null); setResult(null); setApplied(false)
    try {
      const form = new FormData(); form.append('file', file)
      const response = await fetch('/api/ai/import-assist', { method: 'POST', body: form, credentials: 'include' })
      const payload = await response.json().catch(() => null)
      if (!response.ok) throw new Error(payload?.detail || 'The AI could not inspect this export.')
      setResult(payload as ImportAssistantResponse)
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'The AI could not inspect this export.')
    } finally { setBusy(false) }
  }

  return <section className="ai-import-assistant"><div><span className="eyebrow">AI IMPORT ASSISTANT</span><h3>Need help with an unfamiliar export?</h3><p>LedgerLens reads the file locally, then sends only column names and redacted sample values to Gemini for a mapping proposal.</p></div><button className="secondary-button" onClick={inspect} disabled={!file || busy}><Sparkles size={15} />{busy ? 'Inspecting export…' : 'Ask AI to map columns'}</button>{error && <p className="error-message">{error}</p>}{result && <div className="ai-import-result"><p className="success-message">{result.source_format.replace('_', ' ')} preview reviewed with {result.model}. {result.privacy_note}</p><div className="mapping-grid">{result.mappings.map((item) => <div key={item.canonical_field}><strong>{item.canonical_field.replaceAll('_', ' ')}</strong><span>{item.source_column}</span><small className={`mapping-${item.confidence}`}>{item.confidence} confidence · {item.reason}</small></div>)}</div>{result.missing_required_fields.length > 0 ? <p className="error-message">Before analysis, map: {result.missing_required_fields.map((field) => field.replaceAll('_', ' ')).join(', ')}.</p> : <button className="primary-button" onClick={() => { onUseMapping(result.mapping); setApplied(true) }}><Check size={15} />{applied ? 'Mapping will be applied on upload' : 'Use proposed mapping'}</button>}{result.review_notes.map((note, index) => <p className="ai-import-note" key={index}>{note}</p>)}</div>}</section>
}
