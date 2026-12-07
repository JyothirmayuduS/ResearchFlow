import { useState } from 'react'
import {
  Home,
  Folder,
  BookOpen,
  LayoutGrid,
  ChevronRight,
  ChevronDown,
  Settings,
  CircleHelp,
  Search,
  Bell,
  Paperclip,
  CloudUpload,
  Sparkles,
  FileText,
  Quote,
  BarChart3,
  Lightbulb,
  FlaskConical,
  ArrowRight,
  type LucideIcon,
} from 'lucide-react'
import { LogoMark } from './LogoMark'

const NAV_ITEMS: { id: string; label: string; icon: LucideIcon }[] = [
  { id: 'home', label: 'Home', icon: Home },
  { id: 'projects', label: 'My Projects', icon: Folder },
  { id: 'library', label: 'Research Library', icon: BookOpen },
  { id: 'templates', label: 'Templates', icon: LayoutGrid },
]

const RECENT = [
  'Fake Review Detection',
  'AI for Healthcare',
  'Plant Disease Detection',
]

const TABS: { id: string; label: string; icon: LucideIcon }[] = [
  { id: 'search', label: 'Smart Paper Search', icon: Search },
  { id: 'summarize', label: 'Smart Summarization', icon: FileText },
  { id: 'citation', label: 'Citation Generator', icon: Quote },
  { id: 'report', label: 'Research Report', icon: BarChart3 },
]

const ACTIONS: { label: string; icon: LucideIcon }[] = [
  {
    label: 'Summarize the methodology used in the latest paper',
    icon: FileText,
  },
  {
    label: 'Generate an APA citation for this article',
    icon: BarChart3,
  },
  {
    label: 'Find research gaps in this topic',
    icon: Lightbulb,
  },
  {
    label: 'Suggest experiment methods',
    icon: FlaskConical,
  },
]

export default function App() {
  const [activeNav, setActiveNav] = useState('home')
  const [activeTab, setActiveTab] = useState('search')
  const [query, setQuery] = useState('')
  const [ask, setAsk] = useState('')

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <LogoMark size={28} />
          <span className="brand-name">ResearchFlow</span>
        </div>

        <nav className="nav" aria-label="Primary">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              type="button"
              className={`nav-item${activeNav === id ? ' active' : ''}`}
              onClick={() => setActiveNav(id)}
            >
              <Icon />
              {label}
            </button>
          ))}
        </nav>

        <div className="sidebar-divider" />

        <button type="button" className="recent-header">
          <span>Recent Projects</span>
          <ChevronRight />
        </button>

        <div className="recent-list">
          {RECENT.map((name) => (
            <button key={name} type="button" className="recent-item">
              <span className="recent-icon" aria-hidden>
                <FileText />
              </span>
              {name}
            </button>
          ))}
        </div>

        <div className="sidebar-spacer" />

        <div className="upgrade-card">
          <Sparkles className="upgrade-spark" strokeWidth={1.75} />
          <div className="upgrade-title">Upgrade to Pro</div>
          <p className="upgrade-desc">
            Unlock advanced research features and AI insights.
          </p>
          <button type="button" className="upgrade-btn">
            Upgrade
          </button>
        </div>

        <div className="sidebar-footer">
          <button type="button" className="footer-item">
            <Settings />
            Settings
          </button>
          <button type="button" className="footer-item">
            <CircleHelp />
            Help &amp; Support
          </button>
        </div>
      </aside>

      <div className="main">
        <header className="topbar">
          <label className="search-pill">
            <Search />
            <input
              type="search"
              placeholder="Search anything..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              aria-label="Search anything"
            />
            <span className="kbd-hint">⌘ K</span>
          </label>
          <button type="button" className="icon-circle" aria-label="Notifications">
            <Bell />
          </button>
          <div className="avatar" aria-label="User Suresh">
            S
          </div>
        </header>

        <main className="content">
          <section className="hero">
            <div className="hero-logo">
              <LogoMark size={40} variant="hero" />
            </div>
            <h1 className="greeting">Good Evening, Suresh.</h1>
            <h2 className="subhead">What would you like to explore today?</h2>
            <p className="tagline">
              Turn your research ideas into impactful insights with ResearchFlow.
            </p>

            <div className="tabs" role="tablist" aria-label="Research tools">
              {TABS.map(({ id, label, icon: Icon }) => (
                <button
                  key={id}
                  type="button"
                  role="tab"
                  aria-selected={activeTab === id}
                  className={`tab${activeTab === id ? ' active' : ''}`}
                  onClick={() => setActiveTab(id)}
                >
                  <Icon />
                  {label}
                </button>
              ))}
            </div>
          </section>

          <section className="input-card">
            <textarea
              className="ask-input"
              placeholder="Ask anything..."
              rows={3}
              value={ask}
              onChange={(e) => setAsk(e.target.value)}
              aria-label="Ask anything"
            />
            <div className="input-toolbar">
              <button type="button" className="tool-btn" aria-label="Attach file">
                <Paperclip />
              </button>
              <button type="button" className="tool-btn" aria-label="Upload">
                <CloudUpload />
              </button>
              <button type="button" className="tool-btn" aria-label="Enhance">
                <Sparkles />
              </button>
              <span className="toolbar-divider" aria-hidden />
              <button type="button" className="mode-pill">
                Research Mode
                <ChevronDown />
              </button>
              <span className="toolbar-spacer" />
              <button type="button" className="send-btn" aria-label="Send">
                <ArrowRight />
              </button>
            </div>
          </section>

          <section className="actions-section">
            <div className="actions-divider">
              <span>Or try these popular actions</span>
            </div>
            <div className="actions-grid">
              {ACTIONS.map(({ label, icon: Icon }) => (
                <button key={label} type="button" className="action-card">
                  <Icon />
                  <span>{label}</span>
                </button>
              ))}
            </div>
          </section>
        </main>
      </div>
    </div>
  )
}
