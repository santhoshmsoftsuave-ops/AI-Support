import { useState, useEffect, useRef, useCallback } from 'react'

const API = ''  // proxied via Vite → http://localhost:8000

const FILTERS = [
  { value: null,                                     label: 'All articles' },
  { value: { product_area: 'Customer Support' },     label: 'Customer Support' },
  { value: { product_area: 'Developer Documentation' }, label: 'Developer Docs' },
  { value: { product_area: 'Insurance Claims' },     label: 'Insurance Claims' },
  { value: { product_area: 'HR Policy' },            label: 'HR Policy' },
  { value: { product_area: 'Legal Contracts' },      label: 'Legal Contracts' },
  { value: { product_area: 'Recipes & Food' },       label: 'Recipes & Food' },
]

const MODEL_INFO = {
  1: {
    label: 'Model 1',
    subtitle: 'Table-Aware · BGE-base',
    badge: 'm1',
    description: 'Table-Aware chunking preserves full table rows as single chunks. BGE-base embeddings with simple cosine-similarity retrieval.',
    pipeline: ['Table-Aware Chunking', 'BGE-base Embeddings', 'ChromaDB Vector Search', 'Top-K Retrieval', 'LLM Answer + Citations'],
  },
  2: {
    label: 'Model 2',
    subtitle: 'Hybrid BM25 + Vector',
    badge: 'm2',
    description: 'Hybrid pipeline combining BM25 keyword search and BGE-M3 vector search, fused with Reciprocal Rank Fusion (RRF) for stronger retrieval on exact identifiers and semantic queries.',
    pipeline: ['Structure-Aware Chunking', 'BGE-M3 Embeddings', 'BM25 (Top-10) + Vector (Top-10)', 'RRF Fusion → Top-5', 'LLM Answer + Citations'],
  },
}

const GOLDEN_QUESTIONS = [
  { qid: 'Q01', question: 'What is the resolution for ERR-601 Rate Limit Exceeded in CloudDesk?', chunk_id: 'ART-001-table_aware-0007', tag: 'Customer Support' },
  { qid: 'Q02', question: 'What SDK error code is thrown when the DataStream publish rate limit of 500 messages per second is exceeded, and what is the recommended action?', chunk_id: 'ART-005-table_aware-0019', tag: 'Developer Docs' },
  { qid: 'Q03', question: 'What information must be included when completing the SF-CL-01 claim form?', chunk_id: 'ART-004-table_aware-0019', tag: 'Insurance Claims' },
  { qid: 'Q04', question: 'What change did amendment A-2025-02 introduce and what was the monthly pricing impact?', chunk_id: 'ART-006-table_aware-0005', tag: 'Legal Contracts' },
  { qid: 'Q05', question: 'What is the target first response time and update cadence for a P1 Critical support ticket?', chunk_id: 'ART-001-table_aware-0012', tag: 'Customer Support' },
  { qid: 'Q06', question: 'How many weeks of parental leave does a Manager receive as primary carer?', chunk_id: 'ART-003-table_aware-0004', tag: 'HR Policy' },
  { qid: 'Q07', question: 'What is the deductible and processing time for a Vehicle Collision claim under SafeGuard Insurance?', chunk_id: 'ART-004-table_aware-0003', tag: 'Insurance Claims' },
  { qid: 'Q08', question: 'Which pasta shapes are recommended for Carbonara sauce, and is Carbonara vegetarian?', chunk_id: 'ART-002-table_aware-0011', tag: 'Recipes & Food' },
  { qid: 'Q09', question: "What is CloudDesk's refund policy for new subscriptions?", chunk_id: 'ART-001-table_aware-0016', tag: 'Customer Support' },
  { qid: 'Q10', question: 'How many days does a party have to remedy a material breach before the contract can be terminated immediately?', chunk_id: 'ART-006-table_aware-0016', tag: 'Legal Contracts' },
  { qid: 'Q11', question: 'What is the minimum number of on-site days per week required for an Associate under the hybrid work policy?', chunk_id: 'ART-003-table_aware-0009', tag: 'HR Policy' },
  { qid: 'Q12', question: 'What form must an employee submit to raise a formal grievance, and what is the submission deadline?', chunk_id: 'ART-003-table_aware-0018', tag: 'HR Policy' },
]

const TAG_COLORS = {
  'Customer Support':   '#3b82f6',
  'Developer Docs':     '#8b5cf6',
  'Insurance Claims':   '#f59e0b',
  'Legal Contracts':    '#ef4444',
  'HR Policy':          '#10b981',
  'Recipes & Food':     '#f97316',
}

function fmtDate(iso) {
  const d = new Date(iso)
  return d.toLocaleDateString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })
}

// ── Icons ────────────────────────────────────────────────────────────────────
const IconPlus = () => (
  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round">
    <line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/>
  </svg>
)
const IconChat = () => (
  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
    <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>
  </svg>
)
const IconTrash = () => (
  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
    <polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14H6L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/>
  </svg>
)
const IconSend = () => (
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round">
    <line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/>
  </svg>
)
const IconBot = () => (
  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
    <rect x="3" y="11" width="18" height="10" rx="2"/><circle cx="12" cy="5" r="2"/>
    <path d="M12 7v4"/><line x1="8" y1="16" x2="8" y2="16"/><line x1="16" y1="16" x2="16" y2="16"/>
  </svg>
)
const IconUser = () => (
  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
    <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>
  </svg>
)
const IconChevron = ({ open }) => (
  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round"
    style={{ transform: open ? 'rotate(90deg)' : 'rotate(0deg)', transition: 'transform 0.15s' }}>
    <polyline points="9 18 15 12 9 6"/>
  </svg>
)
const IconCheck = () => (
  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round">
    <polyline points="20 6 9 17 4 12"/>
  </svg>
)

// ── ChunksPanel ──────────────────────────────────────────────────────────────
function ChunksPanel({ chunks }) {
  const [open, setOpen] = useState(false)
  if (!chunks || chunks.length === 0) return null
  return (
    <div>
      <button className="chunks-toggle" onClick={() => setOpen(o => !o)}>
        <IconChevron open={open} />
        {open ? 'Hide' : 'Show'} retrieved chunks ({chunks.length})
      </button>
      {open && (
        <div className="chunks-panel">
          <table className="chunks-table">
            <thead>
              <tr><th>#</th><th>Score</th><th>Article</th><th>Type</th><th>Preview</th></tr>
            </thead>
            <tbody>
              {chunks.map(c => (
                <tr key={c.chunk_id}>
                  <td>{c.rank}</td>
                  <td>
                    <div className="score-bar-wrap">
                      <div className="score-bar" style={{ width: `${Math.min(c.score * 60, 60)}px` }} />
                      <span className="score-val">{(c.score * 100).toFixed(1)}%</span>
                    </div>
                  </td>
                  <td>
                    <div style={{ fontWeight: 600, fontSize: 11 }}>{c.article_id}</div>
                    <div style={{ color: '#94a3b8', fontSize: 10, marginTop: 2 }}>{c.product_area}</div>
                  </td>
                  <td>
                    <span className={`chunk-type-badge ${c.chunk_type || 'paragraph'}`}>
                      {c.is_table ? 'table' : (c.chunk_type || '—')}
                    </span>
                  </td>
                  <td style={{ maxWidth: 240, color: '#6b7280', fontSize: 11 }}>{c.text_preview}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

// ── Message ──────────────────────────────────────────────────────────────────
function Message({ msg }) {
  const isUser = msg.role === 'user'
  return (
    <div className={`message-row ${isUser ? 'user' : 'assistant'}`}>
      <div className={`avatar ${isUser ? 'user' : 'assistant'}`}>
        {isUser ? <IconUser /> : <IconBot />}
      </div>
      <div className="bubble-wrap">
        <div className={`bubble ${isUser ? 'user' : msg.refused ? 'refused' : 'assistant'}`}>
          {msg.content}
        </div>
        {!isUser && (
          <>
            {msg.citations && msg.citations.length > 0 && (
              <div className="citations">
                <div className="citations-title">📎 Citations</div>
                {msg.citations.map((c, i) => (
                  <div key={i} className="citation-item">
                    <span className="citation-id">{c.article_id}</span>
                    <span>{c.excerpt}</span>
                  </div>
                ))}
              </div>
            )}
            <ChunksPanel chunks={msg.retrieved_chunks} />
            <div className="msg-meta">
              <span className={`model-badge ${MODEL_INFO[msg.model]?.badge || 'm1'}`}>
                {MODEL_INFO[msg.model]?.label || `Model ${msg.model}`}
              </span>
              <span>Top-{msg.top_k}</span>
              {msg.filter && <span>· {Object.values(msg.filter)[0]}</span>}
              <span style={{ marginLeft: 'auto' }}>{fmtDate(msg.timestamp)}</span>
            </div>
          </>
        )}
      </div>
    </div>
  )
}

// ── ThinkingIndicator ────────────────────────────────────────────────────────
function ThinkingIndicator() {
  return (
    <div className="thinking-row">
      <div className="avatar assistant"><IconBot /></div>
      <div className="thinking-bubble">
        <div className="dot" /><div className="dot" /><div className="dot" />
      </div>
    </div>
  )
}

// ── RunAll Modal ─────────────────────────────────────────────────────────────
function RunAllModal({ open, loading, progress, results, model, onModelChange, onRun, onClose }) {
  if (!open) return null

  const hits = results ? results.filter(r => r.hit).length : 0
  const total = results ? results.length : 12
  const pct = results ? Math.round((hits / total) * 100) : 0

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal" onClick={e => e.stopPropagation()}>
        <div className="modal-header">
          <div className="modal-title">Golden Set — Hit@3 Evaluation</div>
          <button className="modal-close" onClick={onClose}>✕</button>
        </div>

        {/* Model selector + Run button */}
        <div className="modal-controls">
          <span className="setting-label">Model</span>
          <button
            className={`modal-model-btn ${model === 1 ? 'active' : ''}`}
            onClick={() => onModelChange(1)}
            disabled={loading}
          >M1</button>
          <button
            className={`modal-model-btn ${model === 2 ? 'active' : ''}`}
            onClick={() => onModelChange(2)}
            disabled={loading}
          >M2</button>
          <button className="modal-run-btn" onClick={onRun} disabled={loading}>
            {loading ? `Running ${progress}/12…` : '▶ Run All'}
          </button>
        </div>

        {/* Progress bar while loading */}
        {loading && (
          <div className="modal-progress-wrap">
            <div className="modal-progress-bar" style={{ width: `${(progress / 12) * 100}%` }} />
          </div>
        )}

        {/* Results */}
        {results && !loading && (
          <>
            <div className="modal-summary">
              <div className={`modal-hitrate ${pct === 100 ? 'perfect' : pct >= 75 ? 'good' : 'poor'}`}>
                {hits}/{total}
              </div>
              <div className="modal-hitrate-label">Hit@3 — {pct}%</div>
              <div className="modal-model-used">
                Model {model} · {model === 1 ? 'Vector-only' : 'BM25 + Vector → RRF'}
              </div>
            </div>

            <div className="modal-table-wrap">
              <table className="modal-table">
                <thead>
                  <tr>
                    <th>QID</th>
                    <th>Question</th>
                    <th>Tag</th>
                    <th>Hit@3</th>
                    <th>Rank</th>
                  </tr>
                </thead>
                <tbody>
                  {results.map(r => (
                    <tr key={r.qid} className={r.hit ? 'row-hit' : 'row-miss'}>
                      <td className="qid-cell">{r.qid}</td>
                      <td className="q-cell" title={r.question}>{r.question.length > 65 ? r.question.slice(0, 65) + '…' : r.question}</td>
                      <td>
                        <span className="golden-tag" style={{ background: TAG_COLORS[r.tag] || '#64748b' }}>
                          {r.tag}
                        </span>
                      </td>
                      <td className="hit-cell">
                        {r.hit ? <span className="hit-yes">✓ HIT</span> : <span className="hit-no">✗ MISS</span>}
                      </td>
                      <td className="rank-cell">{r.rank || '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}

        {!results && !loading && (
          <div className="modal-placeholder">
            Select a model and click <strong>Run All</strong> to evaluate all 12 golden questions.
          </div>
        )}
      </div>
    </div>
  )
}

// ── Sidebar ──────────────────────────────────────────────────────────────────
function Sidebar({ sessions, sessionModels, activeId, onNew, onSelect, onDelete, onAskQuestion, onRunAll }) {
  const [showGolden, setShowGolden] = useState(true)

  return (
    <div className="sidebar">
      <div className="sidebar-header">RAG App · Week 4</div>
      <button className="btn-new-chat" onClick={onNew}>
        <IconPlus /> New Chat
      </button>

      {/* Golden Set */}
      <div className="sidebar-section">
        <div className="sidebar-section-row">
          <button className="sidebar-section-toggle" onClick={() => setShowGolden(o => !o)}>
            <IconChevron open={showGolden} />
            <span>Golden Set (12 Questions)</span>
          </button>
          <button className="btn-run-all" onClick={onRunAll} title="Run all 12 questions and measure Hit@3">
            ▶ Run All
          </button>
        </div>
        {showGolden && (
          <div className="golden-list">
            {GOLDEN_QUESTIONS.map(q => (
              <button
                key={q.qid}
                className="golden-item"
                onClick={() => onAskQuestion(q.question)}
                title={q.question}
              >
                <span className="golden-qid">{q.qid}</span>
                <span className="golden-text">{q.question}</span>
                <span className="golden-tag" style={{ background: TAG_COLORS[q.tag] || '#64748b' }}>
                  {q.tag}
                </span>
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Sessions */}
      <div className="sidebar-section-label">Chats</div>
      <div className="session-list">
        {sessions.length === 0 && (
          <div className="sidebar-empty">No sessions yet.<br />Click New Chat to start.</div>
        )}
        {sessions.map(s => {
          const m = sessionModels[s.id]
          return (
            <div
              key={s.id}
              className={`session-item ${s.id === activeId ? 'active' : ''}`}
              onClick={() => onSelect(s.id)}
            >
              <span className="session-icon"><IconChat /></span>
              <div className="session-info">
                <div className="session-name">{s.name}</div>
                <div className="session-date">
                  {m && <span className={`session-model-tag m${m}`}>M{m}</span>}
                  {fmtDate(s.created_at)}
                </div>
              </div>
              <button
                className="btn-delete"
                onClick={e => { e.stopPropagation(); onDelete(s.id) }}
                title="Delete session"
              >
                <IconTrash />
              </button>
            </div>
          )
        })}
      </div>
    </div>
  )
}

// ── ModelSelect (welcome screen) ─────────────────────────────────────────────
function ModelSelect({ onCreate }) {
  return (
    <div className="model-select-screen">
      <div className="model-select-header">
        <div className="model-select-icon">🤖</div>
        <h1 className="model-select-title">RAG Application</h1>
        <p className="model-select-sub">Choose a retrieval model to start a new chat session</p>
      </div>

      <div className="model-cards">
        {[1, 2].map(m => {
          const info = MODEL_INFO[m]
          return (
            <button
              key={m}
              className={`model-card model-card-${m}`}
              onClick={() => onCreate(m)}
            >
              <div className="model-card-header">
                <span className={`model-badge ${info.badge}`}>{info.label}</span>
                <span className="model-card-subtitle">{info.subtitle}</span>
              </div>
              <p className="model-card-desc">{info.description}</p>
              <ul className="model-card-pipeline">
                {info.pipeline.map((step, i) => (
                  <li key={i}>
                    <IconCheck />
                    <span>{step}</span>
                  </li>
                ))}
              </ul>
              <div className="model-card-cta">
                Start with {info.label} →
              </div>
            </button>
          )
        })}
      </div>
    </div>
  )
}

// ── SettingsBar (no model dropdown — model locked per session) ───────────────
function SettingsBar({ activeModel, topK, filterIdx, onTopK, onFilter, disabled }) {
  const info = MODEL_INFO[activeModel] || MODEL_INFO[1]
  return (
    <div className="settings-bar">
      <div className="setting-group">
        <span className={`model-badge ${info.badge}`} style={{ fontSize: 12, padding: '4px 12px' }}>
          {info.label} — {info.subtitle}
        </span>
      </div>
      <div className="settings-divider" />
      <div className="setting-group">
        <span className="setting-label">Top-K</span>
        <select className="setting-select" value={topK} onChange={e => onTopK(Number(e.target.value))} disabled={disabled}>
          <option value={3}>Top-3</option>
          <option value={5}>Top-5</option>
        </select>
      </div>
      <div className="settings-divider" />
      <div className="setting-group">
        <span className="setting-label">Filter</span>
        <select className="setting-select" value={filterIdx} onChange={e => onFilter(Number(e.target.value))} disabled={disabled}>
          {FILTERS.map((f, i) => (
            <option key={i} value={i}>{f.label}</option>
          ))}
        </select>
      </div>
    </div>
  )
}

// ── App ──────────────────────────────────────────────────────────────────────
export default function App() {
  const [sessions, setSessions] = useState([])
  const [activeId, setActiveId] = useState(null)
  const [messages, setMessages] = useState([])
  const [sessionModels, setSessionModels] = useState({})  // sessionId → 1|2
  const [topK, setTopK] = useState(5)
  const [filterIdx, setFilterIdx] = useState(0)
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [modelLoading, setModelLoading] = useState(false)

  // Run All modal state
  const [runAllOpen, setRunAllOpen] = useState(false)
  const [runAllLoading, setRunAllLoading] = useState(false)
  const [runAllProgress, setRunAllProgress] = useState(0)
  const [runAllResults, setRunAllResults] = useState(null)
  const [runAllModel, setRunAllModel] = useState(1)

  const bottomRef = useRef(null)
  const textareaRef = useRef(null)

  useEffect(() => {
    fetch(`${API}/api/sessions`)
      .then(r => r.json())
      .then(setSessions)
      .catch(() => {})
  }, [])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  // Create a new session with a chosen model
  const createSession = useCallback(async (chosenModel) => {
    const res = await fetch(`${API}/api/sessions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({}),
    })
    const s = await res.json()
    setSessions(prev => [s, ...prev])
    setActiveId(s.id)
    setMessages([])
    setSessionModels(prev => ({ ...prev, [s.id]: chosenModel }))
  }, [])

  // "New Chat" button → go back to model selection screen
  const handleNewChat = useCallback(() => {
    setActiveId(null)
    setMessages([])
  }, [])

  const selectSession = useCallback(async (id) => {
    setActiveId(id)
    const res = await fetch(`${API}/api/sessions/${id}/messages`)
    const msgs = await res.json()
    setMessages(msgs)
  }, [])

  const deleteSession = useCallback(async (id) => {
    await fetch(`${API}/api/sessions/${id}`, { method: 'DELETE' })
    setSessions(prev => prev.filter(s => s.id !== id))
    if (activeId === id) {
      setActiveId(null)
      setMessages([])
    }
  }, [activeId])

  const activeModel = sessionModels[activeId] || 1

  const sendMessage = useCallback(async () => {
    const q = input.trim()
    if (!q || !activeId || loading) return

    setInput('')
    setMessages(prev => [...prev, {
      id: `tmp-${Date.now()}`,
      role: 'user',
      content: q,
      timestamp: new Date().toISOString(),
    }])
    setLoading(true)
    setModelLoading(true)

    try {
      const res = await fetch(`${API}/api/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: activeId,
          query: q,
          model: activeModel,
          top_k: topK,
          filter: FILTERS[filterIdx].value,
        }),
      })
      if (!res.ok) {
        const err = await res.json()
        throw new Error(err.detail || 'Server error')
      }
      const msg = await res.json()
      setMessages(prev => [...prev, msg])
      setSessions(prev => prev.map(s =>
        s.id === activeId ? { ...s, name: q.slice(0, 45) + (q.length > 45 ? '…' : '') } : s
      ))
    } catch (e) {
      setMessages(prev => [...prev, {
        id: `err-${Date.now()}`,
        role: 'assistant',
        content: `Error: ${e.message}`,
        refused: true,
        citations: [],
        retrieved_chunks: [],
        model: activeModel,
        top_k: topK,
        timestamp: new Date().toISOString(),
      }])
    } finally {
      setLoading(false)
      setModelLoading(false)
      textareaRef.current?.focus()
    }
  }, [input, activeId, loading, activeModel, topK, filterIdx])

  const handleRunAll = useCallback(async () => {
    setRunAllLoading(true)
    setRunAllProgress(0)
    setRunAllResults(null)

    // Create a temporary session
    let sessId = null
    try {
      const sessRes = await fetch(`${API}/api/sessions`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: '__eval__' }),
      })
      const sess = await sessRes.json()
      sessId = sess.id

      const results = []
      for (let i = 0; i < GOLDEN_QUESTIONS.length; i++) {
        const q = GOLDEN_QUESTIONS[i]
        setRunAllProgress(i + 1)

        const chatRes = await fetch(`${API}/api/chat`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ session_id: sessId, query: q.question, model: runAllModel, top_k: 3 }),
        })
        const msg = await chatRes.json()

        const retrievedIds = (msg.retrieved_chunks || []).map(c => c.chunk_id)
        const hit = retrievedIds.includes(q.chunk_id)
        const rankIdx = retrievedIds.indexOf(q.chunk_id)
        results.push({
          qid: q.qid, question: q.question, tag: q.tag,
          hit, rank: hit ? rankIdx + 1 : null, refused: msg.refused,
        })
      }
      setRunAllResults(results)
    } finally {
      if (sessId) {
        await fetch(`${API}/api/sessions/${sessId}`, { method: 'DELETE' }).catch(() => {})
      }
      setRunAllLoading(false)
    }
  }, [runAllModel])

  const onKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      sendMessage()
    }
  }

  return (
    <div className="layout">
      <Sidebar
        sessions={sessions}
        sessionModels={sessionModels}
        activeId={activeId}
        onNew={handleNewChat}
        onSelect={selectSession}
        onDelete={deleteSession}
        onAskQuestion={q => setInput(q)}
        onRunAll={() => setRunAllOpen(true)}
      />

      <RunAllModal
        open={runAllOpen}
        loading={runAllLoading}
        progress={runAllProgress}
        results={runAllResults}
        model={runAllModel}
        onModelChange={setRunAllModel}
        onRun={handleRunAll}
        onClose={() => { if (!runAllLoading) setRunAllOpen(false) }}
      />

      <div className="main">
        {!activeId ? (
          <ModelSelect onCreate={createSession} />
        ) : (
          <>
            <SettingsBar
              activeModel={activeModel}
              topK={topK}
              filterIdx={filterIdx}
              onTopK={setTopK}
              onFilter={setFilterIdx}
              disabled={loading}
            />

            {modelLoading && (
              <div className="model-loading">
                ⏳ Loading model… this may take a moment on first use.
              </div>
            )}

            <div className="chat-messages">
              {messages.length === 0 && !loading && (
                <div className="empty-chat">
                  <div className="empty-chat-icon">🤖</div>
                  <h2>Ask anything</h2>
                  <p>
                    Ask questions about Customer Support, HR Policy, Insurance,
                    Developer Docs, Legal Contracts, or Recipes.
                  </p>
                </div>
              )}
              {messages.map(msg => (
                <Message key={msg.id} msg={msg} />
              ))}
              {loading && <ThinkingIndicator />}
              <div ref={bottomRef} />
            </div>

            <div className="input-bar">
              <textarea
                ref={textareaRef}
                className="input-textarea"
                rows={1}
                placeholder="Ask a question… (Enter to send, Shift+Enter for newline)"
                value={input}
                onChange={e => setInput(e.target.value)}
                onKeyDown={onKeyDown}
                disabled={loading}
                style={{ height: 'auto' }}
                onInput={e => {
                  e.target.style.height = 'auto'
                  e.target.style.height = Math.min(e.target.scrollHeight, 160) + 'px'
                }}
              />
              <button
                className="btn-send"
                onClick={sendMessage}
                disabled={!input.trim() || loading}
                title="Send (Enter)"
              >
                <IconSend />
              </button>
            </div>
          </>
        )}
      </div>
    </div>
  )
}
