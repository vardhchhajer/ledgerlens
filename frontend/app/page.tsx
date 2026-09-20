import Link from 'next/link'
import {
  AlertTriangle,
  ArrowRight,
  BarChart3,
  Check,
  ChevronRight,
  CircleHelp,
  Database,
  FileCheck2,
  FileSpreadsheet,
  Search,
  ShieldCheck,
  Sparkles,
  UploadCloud,
} from 'lucide-react'
import { SiteAuth } from '../components/site-auth'

const signals = [
  ['Duplicate patterns', 'Surface repeated vouchers, references, amounts, and counterparties.'],
  ['Unusual transactions', 'Use Isolation Forest scoring to rank transactions outside normal patterns.'],
  ['Round-trip indicators', 'Highlight offsetting movements that may deserve supporting-document review.'],
  ['Posting delays', 'Identify entries whose posting dates differ unusually from their source dates.'],
  ['GST consistency', 'Compare available GST and book fields for review-worthy differences.'],
  ['Month-end concentration', 'Find unusual transaction volume or value close to period end.'],
]

const workflow = [
  ['01', 'Bring the population', 'Upload CSV, XLSX, XLS, or a Tally XML export.'],
  ['02', 'Normalize the ledger', 'LedgerLens maps fields and reports missing audit context.'],
  ['03', 'Run review signals', 'Rules, statistical tests, and anomaly scoring examine the population.'],
  ['04', 'Prioritize the work', 'Transactions, accounts, and counterparties are ranked for review.'],
  ['05', 'Inspect the evidence', 'Open a transaction to see the signals behind its review score.'],
  ['06', 'Record the follow-up', 'Track reviewer status and notes in a saved audit environment.'],
]

const faqs = [
  ['Does LedgerLens decide that a transaction is fraudulent?', 'No. It prioritizes unusual activity and explains the signals it found. The auditor validates evidence and makes the professional conclusion.'],
  ['Which files can I upload?', 'The current analyzer accepts CSV, XLSX, XLS, and Tally XML exports. Proprietary Tally .001 backup files must first be exported from Tally.'],
  ['Does it connect directly to an ERP?', 'It does not connect to or execute against your ERP. You can paste a read-only query, receive a canonical export query, run it in your approved database tool, and paste the output back into LedgerLens.'],
  ['Are audit sessions saved?', 'Yes. Audit environments are stored by the local backend in SQLite, so you can reopen analyzed sessions from the workspace.'],
]

function Brand() {
  return (
    <span className="ll-brand">
      <span className="ll-brand-mark"><ShieldCheck size={19} /></span>
      <span><strong>LedgerLens</strong><small>Audit Analytics</small></span>
    </span>
  )
}

export default function LandingPage() {
  return (
    <main className="ll-landing">
      <header className="ll-nav-wrap">
        <nav className="ll-nav" aria-label="Main navigation">
          <Link href="/" aria-label="LedgerLens home"><Brand /></Link>
          <div className="ll-nav-links">
            <a href="#platform">Platform</a>
            <a href="#signals">Review signals</a>
            <a href="#workflow">How it works</a>
            <a href="#questions">FAQs</a>
          </div>
          <div className="ll-nav-actions">
            <SiteAuth />
            <Link className="ll-button ll-button-small" href="/workspace">Open workspace <ArrowRight size={15} /></Link>
          </div>
        </nav>
      </header>

      <section className="ll-hero">
        <div className="ll-hero-glow" aria-hidden="true" />
        <div className="ll-container ll-hero-grid">
          <div className="ll-hero-copy">
            <span className="ll-kicker"><Sparkles size={14} /> AI-assisted audit analytics</span>
            <h1>Find what deserves a <em>closer look.</em></h1>
            <p className="ll-hero-lead">Screen complete transaction populations, surface unusual financial activity, and understand why each item was prioritized—before detailed audit procedures begin.</p>
            <div className="ll-hero-actions">
              <Link className="ll-button" href="/workspace">Start an audit review <ArrowRight size={17} /></Link>
              <a className="ll-button ll-button-ghost" href="#workflow">See how it works <ChevronRight size={16} /></a>
            </div>
            <div className="ll-hero-proof">
              <span><Check size={14} /> Explainable signals</span>
              <span><Check size={14} /> Saved audit environments</span>
              <span><Check size={14} /> Auditor-led conclusions</span>
            </div>
          </div>

          <div className="ll-product-frame" aria-label="LedgerLens product preview">
            <div className="ll-frame-top">
              <div className="ll-window-dots"><i /><i /><i /></div>
              <span>Audit review dashboard</span>
              <span className="ll-live-pill"><i /> Saved workspace</span>
            </div>
            <div className="ll-frame-body">
              <aside className="ll-preview-sidebar">
                <span className="ll-mini-mark"><ShieldCheck size={14} /></span>
                <i className="active" /><i /><i /><i /><i />
              </aside>
              <div className="ll-preview-main">
                <div className="ll-preview-heading"><div><small>AUDIT ANALYTICS</small><strong>Review overview</strong></div><span><UploadCloud size={13} /> Upload data</span></div>
                <div className="ll-preview-stats">
                  <div><span>Transactions analyzed</span><strong>24</strong><small>Current dataset</small></div>
                  <div><span>Priority items</span><strong>8</strong><small>Ranked for review</small></div>
                  <div><span>Signal families</span><strong>7</strong><small>Available checks</small></div>
                </div>
                <div className="ll-preview-panels">
                  <div className="ll-risk-chart">
                    <span>RISK PROFILE</span><strong>Population distribution</strong>
                    <div><i /><ul><li><b className="red" />High <strong>3</strong></li><li><b className="amber" />Medium <strong>5</strong></li><li><b className="teal" />Low <strong>16</strong></li></ul></div>
                  </div>
                  <div className="ll-signal-chart">
                    <span>REVIEW SIGNALS</span><strong>Detector coverage</strong>
                    {[78, 55, 42, 30].map((width, index) => <div className="ll-mini-bar" key={width}><small>{['Duplicate', 'Month-end', 'Posting delay', 'Benford'][index]}</small><i><b style={{ width: `${width}%` }} /></i></div>)}
                  </div>
                </div>
                <div className="ll-preview-table">
                  <div><span>PRIORITY WORKLIST</span><strong>Transactions to review</strong></div>
                  <div className="ll-table-head"><span>Transaction</span><span>Counterparty</span><span>Signal</span><span>Risk</span></div>
                  <div className="ll-table-row"><span><b>TXN-019</b><small>31 Mar 2026</small></span><span>Northstar Traders</span><span><em>Month-end spike</em></span><span><mark>High</mark></span></div>
                  <div className="ll-table-row"><span><b>TXN-008</b><small>18 Mar 2026</small></span><span>Meridian Works</span><span><em>Duplicate pattern</em></span><span><mark className="medium">Medium</mark></span></div>
                </div>
              </div>
            </div>
            <div className="ll-floating-card"><Search size={17} /><div><span>Explainable review</span><strong>See why an item was ranked</strong></div></div>
          </div>
        </div>
      </section>

      <section className="ll-trust-strip" aria-label="Platform facts">
        <div className="ll-container ll-facts">
          <div><strong>7</strong><span>review signal families</span></div>
          <div><strong>4</strong><span>accepted export formats</span></div>
          <div><strong>1</strong><span>ranked audit worklist</span></div>
          <div><strong>Human</strong><span>judgment stays in control</span></div>
        </div>
      </section>

      <section className="ll-section" id="platform">
        <div className="ll-container">
          <div className="ll-section-heading">
            <div><span className="ll-overline">BUILT FOR FOCUSED AUDIT WORK</span><h2>From ledger population to defensible follow-up.</h2></div>
            <p>LedgerLens brings ingestion, anomaly screening, prioritization, and reviewer notes into one calm workspace—without presenting machine-generated scores as audit conclusions.</p>
          </div>
          <div className="ll-feature-grid">
            <article className="ll-feature ll-feature-wide">
              <div className="ll-icon"><FileSpreadsheet size={20} /></div>
              <span>FLEXIBLE INGESTION</span><h3>Start with the exports you already use.</h3>
              <p>Analyze common ledger files, a Tally XML export, or pasted output from a generated read-only ERP query.</p>
              <div className="ll-file-row"><i>CSV</i><i>XLSX</i><i>XLS</i><i>XML</i></div>
            </article>
            <article className="ll-feature">
              <div className="ll-icon"><BarChart3 size={20} /></div>
              <span>RISK-BASED REVIEW</span><h3>A worklist, not a wall of rows.</h3>
              <p>Combined scores bring higher-priority transactions to the top while preserving access to the full population.</p>
            </article>
            <article className="ll-feature">
              <div className="ll-icon"><CircleHelp size={20} /></div>
              <span>EXPLAINABILITY</span><h3>Evidence beside every score.</h3>
              <p>Each transaction detail shows the detector evidence, review reason, and available context.</p>
            </article>
            <article className="ll-feature ll-feature-wide ll-feature-dark">
              <div>
                <div className="ll-icon"><Database size={20} /></div>
                <span>CONTINUOUS WORKSPACE</span><h3>Return to the audit where you left it.</h3>
                <p>Saved audit environments retain analyzed sessions in the local SQLite-backed service.</p>
              </div>
              <div className="ll-environment-list"><div><i /><span><strong>Q4 ledger review</strong><small>24 rows · Ready</small></span><b>Open</b></div><div><i /><span><strong>Vendor population</strong><small>1,280 rows · Ready</small></span><b>Open</b></div><div><i /><span><strong>Year-end journals</strong><small>462 rows · Ready</small></span><b>Open</b></div></div>
            </article>
          </div>
        </div>
      </section>

      <section className="ll-section ll-signals-section" id="signals">
        <div className="ll-container ll-signals-layout">
          <div className="ll-sticky-copy"><span className="ll-overline">REVIEW SIGNALS</span><h2>Different anomalies leave different traces.</h2><p>LedgerLens combines deterministic checks, statistical analysis, and machine-learning scores. A finding is a prompt for investigation—not a verdict.</p><Link className="ll-inline-link" href="/workspace">Explore the workspace <ArrowRight size={15} /></Link></div>
          <div className="ll-signal-list">
            {signals.map(([title, description], index) => <article key={title}><span>{String(index + 1).padStart(2, '0')}</span><div><h3>{title}</h3><p>{description}</p></div><AlertTriangle size={18} /></article>)}
          </div>
        </div>
      </section>

      <section className="ll-workflow" id="workflow">
        <div className="ll-container">
          <div className="ll-workflow-heading"><span className="ll-overline">HOW IT WORKS</span><h2>A clear path from upload to audit action.</h2><p>Every stage is designed to keep the auditor informed about the data, the signals, and the limits of the analysis.</p></div>
          <div className="ll-workflow-grid">
            {workflow.map(([number, title, description]) => <article key={number}><span>{number}</span><div className="ll-step-icon">{number === '01' ? <UploadCloud size={20} /> : number === '02' ? <FileCheck2 size={20} /> : number === '03' ? <Sparkles size={20} /> : number === '04' ? <BarChart3 size={20} /> : number === '05' ? <Search size={20} /> : <ShieldCheck size={20} />}</div><h3>{title}</h3><p>{description}</p></article>)}
          </div>
        </div>
      </section>

      <section className="ll-section ll-principle">
        <div className="ll-container ll-principle-grid">
          <div className="ll-principle-card"><ShieldCheck size={34} /><blockquote>“The platform should narrow the field. The auditor should make the call.”</blockquote><p>LedgerLens keeps explanations, supporting context, and a professional-judgment reminder close to every prioritized item.</p></div>
          <div><span className="ll-overline">RESPONSIBLE BY DESIGN</span><h2>Useful automation with visible boundaries.</h2><ul><li><Check size={16} /><span><strong>Transparent scoring</strong>See the signals contributing to a transaction’s position.</span></li><li><Check size={16} /><span><strong>Data-quality context</strong>Know which fields were available, missing, or excluded.</span></li><li><Check size={16} /><span><strong>No direct ERP access</strong>Queries are prepared for you to review and run in your own tool.</span></li><li><Check size={16} /><span><strong>Review trail</strong>Record investigation status and notes alongside the audit session.</span></li></ul></div>
        </div>
      </section>

      <section className="ll-section ll-faq" id="questions">
        <div className="ll-container ll-faq-grid">
          <div><span className="ll-overline">COMMON QUESTIONS</span><h2>Know exactly what the platform does.</h2><p>Clear inputs, clear outputs, and no mystery claims.</p></div>
          <div className="ll-faq-list">{faqs.map(([question, answer]) => <details key={question}><summary>{question}<span>+</span></summary><p>{answer}</p></details>)}</div>
        </div>
      </section>

      <section className="ll-cta">
        <div className="ll-container ll-cta-inner"><div><span className="ll-overline">READY TO REVIEW</span><h2>Give every transaction a fair look.</h2><p>Open the workspace, sign in with your email, and analyze your first ledger export.</p></div><Link className="ll-button ll-button-light" href="/workspace">Open LedgerLens <ArrowRight size={17} /></Link></div>
      </section>

      <footer className="ll-footer"><div className="ll-container"><Brand /><p>AI-assisted financial audit anomaly detection for focused, explainable review.</p><div><a href="#platform">Platform</a><a href="#workflow">How it works</a><Link href="/workspace">Log in</Link></div><small>LedgerLens provides review prioritization, not audit opinions or fraud conclusions.</small></div></footer>
    </main>
  )
}
