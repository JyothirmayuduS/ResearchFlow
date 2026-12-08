"use client";

import { useEffect, useState } from "react";
import "./juice-landing.css";

/** Juice landing port — gen_gsP6PfG93SWiTY7_SQx9rJ1P */
export function LandingPage() {
  const [menuOpen, setMenuOpen] = useState(false);

  useEffect(() => {
    // FAQ accordion
    const triggers = Array.from(document.querySelectorAll(".juice-landing .faq-trigger"));
    const onFaqClick = (event: Event) => {
      const trigger = event.currentTarget as HTMLButtonElement;
      const item = trigger.closest(".faq-item");
      if (!item) return;
      const answer = item.querySelector(".faq-answer") as HTMLElement | null;
      if (!answer) return;
      const isOpen = item.classList.contains("open");

      document.querySelectorAll(".juice-landing .faq-item.open").forEach((openItem) => {
        openItem.classList.remove("open");
        openItem.querySelector(".faq-trigger")?.setAttribute("aria-expanded", "false");
        const openAnswer = openItem.querySelector(".faq-answer") as HTMLElement | null;
        if (openAnswer) openAnswer.style.maxHeight = "";
      });

      if (!isOpen) {
        item.classList.add("open");
        trigger.setAttribute("aria-expanded", "true");
        answer.style.maxHeight = `${answer.scrollHeight}px`;
      }
    };
    triggers.forEach((t) => t.addEventListener("click", onFaqClick));

    const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (prefersReduced) {
      document.getElementById("verifyCard")?.classList.add("verified-done");
      return () => {
        triggers.forEach((t) => t.removeEventListener("click", onFaqClick));
      };
    }

    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          const el = entry.target as HTMLElement;

          if (el.id === "universityRow") {
            el.querySelectorAll(".uni-mark").forEach((m, i) => {
              window.setTimeout(() => m.classList.add("is-visible"), i * 60);
            });
          } else if (el.classList.contains("product-card")) {
            const cards = Array.from(document.querySelectorAll(".juice-landing .product-card"));
            const idx = cards.indexOf(el);
            const delay = idx % 2 === 1 ? 100 : 0;
            window.setTimeout(() => {
              el.classList.add("is-visible");
              if (el.id === "verifyCard") {
                window.setTimeout(() => el.classList.add("verified-done"), 1250);
              }
            }, delay);
          } else if (el.id === "disciplinesGrid") {
            el.querySelectorAll(".discipline-card").forEach((c, i) => {
              window.setTimeout(() => c.classList.add("is-visible"), i * 70);
            });
          }

          observer.unobserve(el);
        });
      },
      { threshold: 0.15 },
    );

    const uniRow = document.getElementById("universityRow");
    if (uniRow) observer.observe(uniRow);
    document.querySelectorAll(".juice-landing .product-card").forEach((card) => observer.observe(card));
    const discGrid = document.getElementById("disciplinesGrid");
    if (discGrid) observer.observe(discGrid);

    const closingCrop = document.getElementById("closingWsCrop");
    const closingBand = document.querySelector(".juice-landing .closing-band");
    let ticking = false;
    const onScroll = () => {
      if (!closingCrop || !closingBand || ticking) return;
      ticking = true;
      window.requestAnimationFrame(() => {
        const rect = (closingBand as HTMLElement).getBoundingClientRect();
        const vh = window.innerHeight;
        if (rect.top < vh && rect.bottom > 0) {
          const progress = Math.min(1, Math.max(0, (vh - rect.top) / (vh + rect.height * 0.5)));
          const tx = 40 * (1 - progress);
          closingCrop.style.transform = `scale(0.8) translateX(${tx.toFixed(1)}px)`;
        }
        ticking = false;
      });
    };
    window.addEventListener("scroll", onScroll, { passive: true });

    return () => {
      triggers.forEach((t) => t.removeEventListener("click", onFaqClick));
      observer.disconnect();
      window.removeEventListener("scroll", onScroll);
    };
  }, []);

  return (
    <div className="juice-landing">

  <div className="announcement-bar">
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M5.8 11.3 2 22l10.7-3.79" />
      <path d="M4 3h.01" />
      <path d="M22 8h.01" />
      <path d="M15 2h.01" />
      <path d="M22 20h.01" />
      <path d="m22 2-2.24.75a2.9 2.9 0 0 0-1.96 3.12v0c.1.86-.57 1.63-1.45 1.63h-.38c-.86 0-1.6.6-1.76 1.44L14 10" />
      <path d="m22 13-.82-.33c-.86-.34-1.82.2-1.98 1.11v0c-.11.7-.72 1.22-1.43 1.22H17" />
      <path d="m11 2 .33.82c.34.86-.2 1.82-1.11 1.98v0C9.52 4.9 9 5.52 9 6.23V7" />
      <path d="M11 13c1.93 1.93 2.83 4.17 2 5-.83.83-3.07-.07-5-2-1.93-1.93-2.83-4.17-2-5 .83-.83 3.07.07 5 2Z" />
    </svg>
    <span className="announcement-text">ResearchFlow is now in public launch — from research idea to evidence-backed publication</span>
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <line x1="5" y1="12" x2="19" y2="12" />
      <polyline points="12 5 19 12 12 19" />
    </svg>
  </div>

  
  <header className="rf-container">
    <nav className="nav-header" aria-label="Primary">
      <a href="/" className="brand-lockup">
        <svg width="22" height="22" viewBox="0 0 24 24" aria-hidden="true">
          <polygon points="3,3 17,3 21,7 21,21 7,21 3,17" fill="#080808" />
          <path d="M8 15h4v-3h4V9" fill="none" stroke="#ffffff" strokeWidth="2" strokeLinecap="square" />
        </svg>
        <span>ResearchFlow</span>
      </a>

      <div className="nav-links">
        <a href="/" className="nav-link active">Home</a>
        <a href="#pricing" className="nav-link">Pricing</a>
        <a href="#blog" className="nav-link">Blog</a>
        <a href="#faq" className="nav-link">FAQ</a>
        <a href="#contact" className="nav-link">Contact</a>
      </div>

      <div className="nav-actions">
        <a href="/login" className="btn-pill btn-outline">Login</a>
        <a href="/signup" className="btn-pill btn-black">Get Started</a>
      </div>

      <button
        type="button"
        className="menu-toggle"
        id="menuToggle"
        aria-expanded={menuOpen}
        aria-controls="mobileDropdown"
        onClick={() => setMenuOpen((v) => !v)}
      >
        Menu
      </button>
      <div className={`mobile-dropdown${menuOpen ? " open" : ""}`} id="mobileDropdown">
        <a href="/">Home</a>
        <a href="#pricing">Pricing</a>
        <a href="#blog">Blog</a>
        <a href="#faq">FAQ</a>
        <a href="#contact">Contact</a>
      </div>
    </nav>
  </header>

  <main>
    
    <section className="rf-container hero">
      <h1 className="hero-headline">
        <span className="hero-line-wrap"><span className="hero-line">Everything you need to take</span></span>
        <span className="hero-line-wrap"><span className="hero-line hero-line-2">research from idea to impact</span></span>
      </h1>
      <p className="hero-subtitle">
        An end-to-end research development and evidence verification platform — guide your work from research idea to evidence-backed publication.
      </p>
      <div className="hero-cta-group">
        <a href="/signup" className="btn-pill btn-black">
          <span>Start for Free</span>
          <svg className="arrow-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <line x1="5" y1="12" x2="19" y2="12" />
            <polyline points="12 5 19 12 12 19" />
          </svg>
        </a>
        <a href="#productGrid" className="btn-pill btn-ghost">Watch Demo</a>
      </div>

      
      <div className="hero-workspace-stage">
        <div className="hero-dot-grid" aria-hidden="true"></div>
        <div className="workspace-window" role="region" aria-label="ResearchFlow workspace preview">
          
          <aside className="ws-sidebar">
            <div className="ws-sidebar-top">
              <svg width="34" height="34" viewBox="0 0 24 24" aria-hidden="true">
                <polygon points="3,3 17,3 21,7 21,21 7,21 3,17" fill="#080808" />
                <path d="M8 15h4v-3h4V9" fill="none" stroke="#ffffff" strokeWidth="2" strokeLinecap="square" />
              </svg>

              <div className="ws-search">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
                  <circle cx="11" cy="11" r="8" />
                  <line x1="21" y1="21" x2="16.65" y2="16.65" />
                </svg>
                <span>Search anything...</span>
              </div>

              <div>
                <div className="ws-group-title">Papers</div>
                <div className="ws-nav-list">
                  <div className="ws-nav-item active">
                    <div className="ws-nav-left">
                      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round"><path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1 0-5H20" /></svg>
                      <span>All Papers</span>
                    </div>
                    <span className="ws-count">128</span>
                  </div>
                  <div className="ws-nav-item">
                    <div className="ws-nav-left">
                      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2" /></svg>
                      <span>Favorites</span>
                    </div>
                    <span className="ws-count">12</span>
                  </div>
                  <div className="ws-nav-item">
                    <div className="ws-nav-left">
                      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round"><rect x="3" y="4" width="18" height="4" rx="1" /><path d="M5 8v10a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8" /></svg>
                      <span>Archived</span>
                    </div>
                    <span className="ws-count">8</span>
                  </div>
                </div>
              </div>

              <div>
                <div className="ws-group-title">Collections</div>
                <div className="ws-nav-list">
                  <div className="ws-nav-item">
                    <div className="ws-nav-left">
                      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z" /></svg>
                      <span>AI Research</span>
                    </div>
                    <span className="ws-count">24</span>
                  </div>
                  <div className="ws-nav-item">
                    <div className="ws-nav-left">
                      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z" /></svg>
                      <span>Neuroscience</span>
                    </div>
                    <span className="ws-count">18</span>
                  </div>
                  <div className="ws-nav-item">
                    <div className="ws-nav-left">
                      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z" /></svg>
                      <span>Literature Review</span>
                    </div>
                    <span className="ws-count">32</span>
                  </div>
                </div>
              </div>

              <div>
                <div className="ws-group-title">Quick Actions</div>
                <div className="ws-nav-list">
                  <div className="ws-nav-item">
                    <div className="ws-nav-left">
                      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" /><polyline points="14 2 14 8 20 8" /><line x1="12" y1="18" x2="12" y2="12" /><line x1="9" y1="15" x2="15" y2="15" /></svg>
                      <span>Add Paper</span>
                    </div>
                  </div>
                  <div className="ws-nav-item">
                    <div className="ws-nav-left">
                      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round"><path d="M12 20h9" /><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z" /></svg>
                      <span>Create Note</span>
                    </div>
                  </div>
                  <div className="ws-nav-item">
                    <div className="ws-nav-left">
                      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" /><polyline points="7 10 12 15 17 10" /><line x1="12" y1="15" x2="12" y2="3" /></svg>
                      <span>Export BibTeX</span>
                    </div>
                  </div>
                </div>
              </div>
            </div>

            <div className="ws-user">
              <div className="ws-user-info">
                <div className="ws-avatar">A</div>
                <div style={{minWidth: '0'}}>
                  <div className="ws-user-name">Alex Johnson</div>
                  <div className="ws-user-email">ajohnson@university.edu</div>
                </div>
              </div>
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#666666" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
                <circle cx="12" cy="12" r="3" />
                <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" />
              </svg>
            </div>
          </aside>

          
          <div className="ws-main">
            <div className="ws-main-header">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
                <path d="m3 9 9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z" />
                <polyline points="9 22 9 12 15 12 15 22" />
              </svg>
              <span>Home</span>
            </div>
            <div className="ws-main-body">
              <div className="ws-dark-toggle">
                <div className="ws-toggle-pill"></div>
                <span>Dark mode</span>
              </div>
              <div className="ws-empty-title">No projects yet</div>
              <div className="ws-empty-sub">Create your first project to start organizing your research.</div>
              <div className="ws-empty-ring" aria-hidden="true"></div>
            </div>
          </div>

          
          <aside className="ws-right">
            <div className="ws-tabs">
              <div className="ws-tab active">Chat</div>
              <div className="ws-tab">Summary</div>
            </div>
            <div className="ws-chat-bottom">
              <div className="ws-sources-chip">
                <span>Sources</span>
                <span>12 papers selected</span>
              </div>
              <div className="ws-chat-input">
                <span>Ask anything about your papers...</span>
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
                  <line x1="22" y1="2" x2="11" y2="13" />
                  <polygon points="22 2 15 22 11 13 2 9 22 2" />
                </svg>
              </div>
              <div className="ws-disclaimer">AI can make mistakes. Please double-check responses.</div>
            </div>
          </aside>
        </div>
        <p className="hero-caption">Your complete research workspace — from discovery to publication</p>
      </div>
    </section>

    
    <section className="rf-container trust-strip">
      <p className="trust-label">Built for researchers across leading universities</p>
      <div className="university-row" id="universityRow">
        <span className="uni-mark">STANFORD</span>
        <span className="uni-mark">HARVARD</span>
        <span className="uni-mark uni-serif">Princeton</span>
        <span className="uni-mark uni-serif">Yale</span>
        <span className="uni-mark uni-condensed">MIT</span>
        <span className="uni-mark uni-serif">Oxford</span>
        <span className="uni-mark uni-condensed">COLUMBIA</span>
      </div>
    </section>

    
    <section className="rf-container intro-section">
      <h2 className="section-headline">One platform for the entire research lifecycle</h2>
      <p className="intro-copy">
        ResearchFlow connects idea analysis, literature discovery, methodology comparison, evidence verification, and publication prep in one workflow — with claim-to-evidence traceability.
      </p>
    </section>

    
    <section className="rf-container product-grid" id="productGrid">
      
      <article className="product-card">
        <div className="product-tile">
          <div className="tile-bg tile-indigo"></div>
          <div className="tile-windows">
            <div className="mini-overlap-pair">
              <div className="mini-win mini-win-back">
                <div className="mini-bar"><span className="mini-dot"></span><span className="mini-dot"></span><span className="mini-dot"></span><span className="mini-title">Evidence</span></div>
                <div className="mini-row" style={{fontWeight: '600', color: '#111111'}}>Neural Networks in Computer Vision</div>
                <div className="mini-row">Attention Is All You Need</div>
                <div className="mini-row">Deep Residual Learning</div>
                <div className="mini-row">Vision Transformer</div>
                <div className="mini-row">Convolutional Neural Networks</div>
                <div className="mini-row">ImageNet Classification</div>
              </div>
              <div className="mini-win mini-win-front">
                <div className="mini-bar"><span className="mini-dot"></span><span className="mini-dot"></span><span className="mini-dot"></span><span className="mini-title">Writing</span></div>
                <div style={{fontWeight: '600', fontSize: '9px', marginBottom: '4px'}}>Introduction</div>
                <div style={{fontSize: '8.5px', color: '#555', lineHeight: '1.4'}}>Deep learning has transformed computer vision.<span style={{display: 'inline-block', width: '1px', height: '9px', background: '#bbbbbb', marginLeft: '2px', verticalAlign: 'middle'}}></span></div>
              </div>
            </div>
          </div>
        </div>
        <h3 className="product-title">Evidence-based writing</h3>
        <p className="product-copy">Write with confidence knowing every claim is connected to your verified sources.</p>
      </article>

      
      <article className="product-card">
        <div className="product-tile">
          <div className="tile-bg tile-violet"></div>
          <div className="tile-windows">
            <div className="mini-win" style={{width: '92%'}}>
              <div className="mini-bar"><span className="mini-dot"></span><span className="mini-dot"></span><span className="mini-dot"></span><span className="mini-title">Evidence Map</span></div>
              <div style={{fontSize: '8px', color: '#666', marginBottom: '6px'}}>Research paper about deep learning applications in healthcare diagnostics</div>
              <div style={{display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '6px'}}>
                <div>
                  <div style={{fontWeight: '600', fontSize: '8px', marginBottom: '3px'}}>Table of Contents</div>
                  <div className="mini-row">Introduction</div>
                  <div className="mini-row">Literature Review</div>
                  <div className="mini-row">Methodology</div>
                </div>
                <div>
                  <div className="mini-row">Results</div>
                  <div className="mini-row">Discussion</div>
                  <div style={{marginTop: '6px', fontSize: '8px', color: '#6366f6', fontWeight: '600'}}>3 sources mapped</div>
                </div>
              </div>
            </div>
          </div>
        </div>
        <h3 className="product-title">Evidence mapping</h3>
        <p className="product-copy">See exactly which parts of your draft are supported — and where gaps remain.</p>
      </article>

      
      <article className="product-card" id="verifyCard">
        <div className="product-tile">
          <div className="tile-bg tile-rose"></div>
          <div className="tile-windows">
            <div className="verify-diagram">
              <div className="verify-col">
                <div className="verify-node">
                  <strong>Source 1</strong>
                  <div>Attention Is All You Need</div>
                  <span className="verify-badge">arXiv preprint</span>
                </div>
                <div className="verify-node">
                  <strong>Source 2</strong>
                  <div>Deep Residual Learning for...</div>
                  <span className="verify-badge">Peer-reviewed</span>
                </div>
              </div>
              <svg className="verify-lines-svg" viewBox="0 0 44 120" aria-hidden="true">
                <path className="verify-path" d="M 0 30 C 20 30, 24 22, 44 22" />
                <path className="verify-path" d="M 0 90 C 20 90, 24 62, 44 62" />
                <path className="verify-path" d="M 0 90 C 20 90, 24 102, 44 102" />
              </svg>
              <div className="verify-col">
                <div className="verify-node">
                  <strong>Claim 1</strong>
                  <div>Transformers outperform RNNs on long sequences.</div>
                </div>
                <div className="verify-node">
                  <strong>Claim 2</strong>
                  <div>Residual connections enable deeper networks.</div>
                </div>
                <div className="verify-node verify-check-row">
                  <span className="verify-circle">
                    <svg viewBox="0 0 24 24" fill="none" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round"><polyline points="20 6 9 17 4 12" /></svg>
                  </span>
                  <span>Verified</span>
                </div>
              </div>
            </div>
          </div>
        </div>
        <h3 className="product-title">Source verification</h3>
        <p className="product-copy">AI cross-checks your citations against the actual content of your sources.</p>
      </article>

      
      <article className="product-card">
        <div className="product-tile">
          <div className="tile-bg tile-emerald"></div>
          <div className="tile-windows">
            <div className="mini-overlap-pair">
              <div className="mini-win mini-win-back" style={{width: '66%'}}>
                <div className="mini-bar"><span className="mini-dot"></span><span className="mini-dot"></span><span className="mini-dot"></span><span className="mini-title">Writing</span></div>
                <div style={{display: 'flex', gap: '8px', fontSize: '8px', color: '#888', marginBottom: '6px'}}>
                  <span>Draft</span>
                  <span style={{color: '#111', fontWeight: '600'}}>Review</span>
                  <span>Finalize</span>
                </div>
                <div style={{fontSize: '8.5px', lineHeight: '1.4', color: '#333'}}>Deep learning models achieve human-level performance on visual recognition tasks [Smith et al., 2023].</div>
              </div>
              <div className="mini-win mini-win-front" style={{width: '46%'}}>
                <div className="mini-bar"><span className="mini-dot"></span><span className="mini-dot"></span><span className="mini-dot"></span><span className="mini-title">Export</span></div>
                <div style={{display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '4px'}}>
                  <div className="mini-row" style={{textAlign: 'center'}}>PDF</div>
                  <div className="mini-row" style={{textAlign: 'center'}}>LaTeX</div>
                  <div className="mini-row" style={{textAlign: 'center'}}>Word</div>
                  <div className="mini-row" style={{textAlign: 'center'}}>BibTeX</div>
                </div>
              </div>
            </div>
          </div>
        </div>
        <h3 className="product-title">Write, review, export</h3>
        <p className="product-copy">Move from rough draft to polished manuscript with AI-assisted editing and formatting.</p>
      </article>

      
      <article className="product-card wide">
        <div className="product-tile">
          <div className="tile-bg tile-amber"></div>
          <div className="tile-windows">
            <div className="mini-overlap-pair" style={{maxWidth: '740px'}}>
              <div className="mini-win mini-win-back" style={{width: '52%'}}>
                <div className="mini-bar"><span className="mini-dot"></span><span className="mini-dot"></span><span className="mini-dot"></span><span className="mini-title">Reports</span></div>
                <div style={{fontWeight: '600', fontSize: '9px'}}>Weekly Research Summary</div>
                <div style={{fontSize: '7.5px', color: '#888', marginBottom: '6px'}}>Generated May 20, 2026</div>
                <div style={{fontWeight: '600', fontSize: '8px', marginBottom: '2px'}}>Key Findings</div>
                <div className="mini-row">3 new papers added to your collection</div>
              </div>
              <div className="mini-win mini-win-front" style={{width: '52%'}}>
                <div className="mini-bar"><span className="mini-dot"></span><span className="mini-dot"></span><span className="mini-dot"></span><span className="mini-title">Chat</span></div>
                <div className="mini-row" style={{background: '#f1f1f1', color: '#111'}}>Summarize the key themes across my AI papers</div>
                <div style={{fontSize: '8px', color: '#555', lineHeight: '1.35', margin: '4px 0'}}>Based on your 12 papers, the dominant themes are: 1. Transformer architectures 2. Self-supervised learning 3. Multimodal models</div>
                <div style={{fontSize: '7.5px', color: '#aaa', borderTop: '1px solid #eee', paddingTop: '4px'}}>Ask a follow-up...</div>
              </div>
            </div>
          </div>
        </div>
        <h3 className="product-title">Smart reports</h3>
        <p className="product-copy">Generate literature reviews, summaries, and reports from your entire library in seconds.</p>
      </article>
    </section>

    
    <section className="rf-container integrations-section">
      <h2 className="section-headline" style={{textAlign: 'center'}}>Intelligent tools that work together</h2>
      <div className="integrations-grid">
        <div className="integration-card">
          <div className="integration-disc">
            <svg width="32" height="32" viewBox="0 0 24 24" aria-hidden="true">
              <polygon points="3,3 17,3 21,7 21,21 7,21 3,17" fill="#080808" />
              <path d="M8 15h4v-3h4V9" fill="none" stroke="#ffffff" strokeWidth="2" strokeLinecap="square" />
            </svg>
          </div>
          <div>
            <h3 className="integration-title">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71" /><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71" /></svg>
              <span>Connected to your tools</span>
            </h3>
            <p className="integration-copy">Bring in papers from academic search and PDFs. Keep notes, briefs, and evidence linked as you draft.</p>
          </div>
        </div>

        <div className="integration-card">
          <div className="integration-disc">
            <svg width="32" height="32" viewBox="0 0 24 24" aria-hidden="true">
              <polygon points="3,3 17,3 21,7 21,21 7,21 3,17" fill="#080808" />
              <path d="M8 15h4v-3h4V9" fill="none" stroke="#ffffff" strokeWidth="2" strokeLinecap="square" />
            </svg>
          </div>
          <div>
            <h3 className="integration-title">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71" /><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71" /></svg>
              <span>Fits into your process</span>
            </h3>
            <p className="integration-copy">Whether you work solo or with a team, ResearchFlow adapts to the way you research.</p>
          </div>
        </div>

        <div className="integration-card">
          <div className="integration-disc">
            <svg width="32" height="32" viewBox="0 0 24 24" aria-hidden="true">
              <polygon points="3,3 17,3 21,7 21,21 7,21 3,17" fill="#080808" />
              <path d="M8 15h4v-3h4V9" fill="none" stroke="#ffffff" strokeWidth="2" strokeLinecap="square" />
            </svg>
          </div>
          <div>
            <h3 className="integration-title"><span>Built for real research</span></h3>
            <p className="integration-copy">Every feature is designed with researchers, for researchers — no distractions, no bloat.</p>
          </div>
        </div>
      </div>

      <div className="quote-box">
        <blockquote className="quote-text">“I cut my literature review time in half.”</blockquote>
        <div className="quote-author">
          <div className="quote-initial">S</div>
          <div>
            <div className="quote-name">Sarah M.</div>
            <div className="quote-role">PhD Candidate, Computational Biology</div>
          </div>
        </div>
      </div>
    </section>

    
    <section className="rf-container disciplines-section">
      <h2 className="section-headline" style={{textAlign: 'center'}}>Built for every discipline</h2>
      <div className="disciplines-grid" id="disciplinesGrid">
        <article className="discipline-card">
          <div>
            <svg className="discipline-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <line x1="12" y1="3" x2="12" y2="21" />
              <path d="M5 7c3-2 11-2 14 0" />
              <path d="M8 11c2.5 1.5 5.5 1.5 8 0" />
              <path d="M9 15c2 1.2 4 1.2 6 0" />
            </svg>
            <h3 className="discipline-title">Medical Research</h3>
          </div>
          <div className="discipline-tags">
            <span className="tag-pill">Clinical Trials</span>
            <span className="tag-pill">Patient Data</span>
            <span className="tag-pill">HIPAA</span>
            <span className="tag-pill">Case Studies</span>
            <span className="tag-pill">Diagnosis</span>
          </div>
        </article>

        <article className="discipline-card">
          <div>
            <svg className="discipline-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <polygon points="12 3 3 8 21 8 12 3" />
              <line x1="6" y1="10" x2="6" y2="18" />
              <line x1="10" y1="10" x2="10" y2="18" />
              <line x1="14" y1="10" x2="14" y2="18" />
              <line x1="18" y1="10" x2="18" y2="18" />
              <line x1="3" y1="20" x2="21" y2="20" />
            </svg>
            <h3 className="discipline-title">University Research</h3>
          </div>
          <div className="discipline-tags">
            <span className="tag-pill">Thesis</span>
            <span className="tag-pill">Dissertation</span>
            <span className="tag-pill">Peer Review</span>
            <span className="tag-pill">Academic Writing</span>
            <span className="tag-pill">Citations</span>
          </div>
        </article>

        <article className="discipline-card">
          <div>
            <svg className="discipline-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M9 3h6" />
              <path d="M10 3v6l-5 9a2 2 0 0 0 1.7 3h10.6a2 2 0 0 0 1.7-3l-5-9V3" />
              <line x1="7" y1="15" x2="17" y2="15" />
            </svg>
            <h3 className="discipline-title">Chemistry Research</h3>
          </div>
          <div className="discipline-tags">
            <span className="tag-pill">Molecular</span>
            <span className="tag-pill">Compounds</span>
            <span className="tag-pill">Lab Notes</span>
            <span className="tag-pill">Reactions</span>
            <span className="tag-pill">Synthesis</span>
          </div>
        </article>

        <article className="discipline-card">
          <div>
            <svg className="discipline-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M6 3c0 5 12 5 12 10s-12 5-12 10" />
              <path d="M18 3c0 5-12 5-12 10s12 5 12 10" />
              <line x1="8" y1="6" x2="16" y2="6" />
              <line x1="8" y1="18" x2="16" y2="18" />
            </svg>
            <h3 className="discipline-title">Biology Research</h3>
          </div>
          <div className="discipline-tags">
            <span className="tag-pill">Genomics</span>
            <span className="tag-pill">Specimens</span>
            <span className="tag-pill">Field Data</span>
            <span className="tag-pill">Taxonomy</span>
            <span className="tag-pill">Ecology</span>
          </div>
        </article>

        <article className="discipline-card">
          <div>
            <svg className="discipline-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M9.5 3a4.5 4.5 0 0 0-4.5 4.5c0 1.2.5 2.3 1.2 3.1A4 4 0 0 0 5 14a4 4 0 0 0 4 4h1v3" />
              <path d="M14.5 3a4.5 4.5 0 0 1 4.5 4.5c0 1.2-.5 2.3-1.2 3.1A4 4 0 0 1 19 14a4 4 0 0 1-4 4h-1v3" />
            </svg>
            <h3 className="discipline-title">Neuroscience Research</h3>
          </div>
          <div className="discipline-tags">
            <span className="tag-pill">Brain Imaging</span>
            <span className="tag-pill">fMRI</span>
            <span className="tag-pill">Cognition</span>
            <span className="tag-pill">Neural Pathways</span>
            <span className="tag-pill">Stimuli</span>
          </div>
        </article>

        <article className="discipline-card">
          <div>
            <svg className="discipline-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <circle cx="7" cy="8" r="3" />
              <circle cx="17" cy="8" r="3" />
              <circle cx="12" cy="17" r="3" />
              <line x1="9.5" y1="9.5" x2="14.5" y2="9.5" />
              <line x1="8.5" y1="10.5" x2="10.5" y2="14.5" />
              <line x1="15.5" y1="10.5" x2="13.5" y2="14.5" />
            </svg>
            <h3 className="discipline-title">Social Sciences Research</h3>
          </div>
          <div className="discipline-tags">
            <span className="tag-pill">Surveys</span>
            <span className="tag-pill">Demographics</span>
            <span className="tag-pill">Interviews</span>
            <span className="tag-pill">Sociology</span>
            <span className="tag-pill">Behavior</span>
          </div>
        </article>
      </div>
    </section>

    
    <section className="rf-container faq-section" id="faq">
      <div className="faq-panel">
        <div>
          <h2 className="section-headline">Frequently asked<br />questions</h2>
          <p className="faq-subtitle">
            Find answers to common questions about ResearchFlow, or reach out to our team if you need help.
          </p>
        </div>

        <div className="faq-list">
          <div className="faq-item">
            <button type="button" className="faq-trigger" aria-expanded="false">
              <span>What is ResearchFlow and who is it for?</span>
              <svg className="faq-chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round"><polyline points="6 9 12 15 18 9" /></svg>
            </button>
            <div className="faq-answer">
              <div className="faq-answer-inner">
                ResearchFlow is an AI-powered end-to-end research development and evidence verification platform for students and researchers. It guides you from research idea through literature, methods, evidence checks, and publication prep — without inventing unsupported claims.
              </div>
            </div>
          </div>

          <div className="faq-item">
            <button type="button" className="faq-trigger" aria-expanded="false">
              <span>How does the AI assist with my research?</span>
              <svg className="faq-chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round"><polyline points="6 9 12 15 18 9" /></svg>
            </button>
            <div className="faq-answer">
              <div className="faq-answer-inner">
                ResearchFlow's AI cross-checks your claims against your uploaded PDFs and references, highlights unsupported statements, and summarizes themes across your library—without generating fabricated citations.
              </div>
            </div>
          </div>

          <div className="faq-item">
            <button type="button" className="faq-trigger" aria-expanded="false">
              <span>Can I import my existing references and notes?</span>
              <svg className="faq-chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round"><polyline points="6 9 12 15 18 9" /></svg>
            </button>
            <div className="faq-answer">
              <div className="faq-answer-inner">
                You can create projects, run Idea Analyst into an approved research brief, discover papers via academic search, and upload PDFs for analysis. Broader reference-manager import/export expands as the roadmap lands.
              </div>
            </div>
          </div>

          <div className="faq-item">
            <button type="button" className="faq-trigger" aria-expanded="false">
              <span>Is my research data secure and private?</span>
              <svg className="faq-chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round"><polyline points="6 9 12 15 18 9" /></svg>
            </button>
            <div className="faq-answer">
              <div className="faq-answer-inner">
                Your papers, notes, and drafts are encrypted in transit and at rest. We never train public models on your private research data.
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>

    
    <section className="closing-band" id="start">
      <div className="rf-container closing-grid">
        <div>
          <h2 className="closing-headline">Start your next research<br />project with ResearchFlow</h2>
          <p className="closing-copy">
            Start with Idea Analyst and an approved research brief. Free to begin — no credit card required.
          </p>
          <div className="closing-cta">
            <a href="/signup" className="btn-pill btn-black">
              <span>Start for Free</span>
              <svg className="arrow-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <line x1="5" y1="12" x2="19" y2="12" />
                <polyline points="12 5 19 12 12 19" />
              </svg>
            </a>
          </div>
        </div>

        <div className="closing-panel">
          <div className="closing-ws-crop" id="closingWsCrop">
            <div className="ws-sidebar" style={{padding: '14px'}}>
              <div className="ws-group-title">Evidence Map</div>
              <div className="ws-nav-list">
                <div className="ws-nav-item active"><span>Introduction</span><span className="ws-count">4</span></div>
                <div className="ws-nav-item"><span>Literature Review</span><span className="ws-count">12</span></div>
                <div className="ws-nav-item"><span>Methodology</span><span className="ws-count">6</span></div>
                <div className="ws-nav-item"><span>Results</span><span className="ws-count">8</span></div>
              </div>
            </div>
            <div className="ws-main">
              <div className="ws-main-header"><span>Workspace</span></div>
              <div className="ws-main-body">
                <div className="ws-empty-title">No projects yet</div>
                <div className="ws-empty-sub">Create your first project to start organizing your research.</div>
                <div className="ws-empty-ring"></div>
              </div>
            </div>
            <div className="ws-right">
              <div className="ws-tabs">
                <div className="ws-tab">Chat</div>
                <div className="ws-tab active">Summary</div>
              </div>
              <div style={{fontSize: '10.5px', color: '#666', lineHeight: '1.5', marginTop: '16px'}}>
                12 sources verified across 4 sections. Ready for export to LaTeX or Word.
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  </main>

  
  <footer className="rf-container site-footer">
    <div className="footer-columns">
      <div className="footer-brand-col">
        <a href="/" className="brand-lockup">
          <svg width="26" height="26" viewBox="0 0 24 24" aria-hidden="true">
            <polygon points="3,3 17,3 21,7 21,21 7,21 3,17" fill="#080808" />
            <path d="M8 15h4v-3h4V9" fill="none" stroke="#ffffff" strokeWidth="2" strokeLinecap="square" />
          </svg>
          <span>ResearchFlow</span>
        </a>
        <p className="footer-brand-desc">End-to-end research development &amp; evidence verification — from idea to evidence-backed publication.</p>
        <div className="footer-socials">
          <a href="#" aria-label="LinkedIn">
            <svg viewBox="0 0 24 24" fill="currentColor"><path d="M16 8a6 6 0 0 1 6 6v7h-4v-7a2 2 0 0 0-2-2 2 2 0 0 0-2 2v7h-4v-7a6 6 0 0 1 6-6z" /><rect x="2" y="9" width="4" height="12" /><circle cx="4" cy="4" r="2" /></svg>
          </a>
          <a href="#" aria-label="X">
            <svg viewBox="0 0 24 24" fill="currentColor"><path d="M18.244 2.25h3.308l-7.227 8.26 8.502 11.24H16.17l-5.214-6.817L4.99 21.75H1.68l7.73-8.835L1.254 2.25H8.08l4.713 6.231zm-1.161 17.52h1.833L7.084 4.126H5.117z" /></svg>
          </a>
          <a href="#" aria-label="YouTube">
            <svg viewBox="0 0 24 24" fill="currentColor"><path d="M23.498 6.186a3.016 3.016 0 0 0-2.122-2.136C19.505 3.545 12 3.545 12 3.545s-7.505 0-9.377.505A3.017 3.017 0 0 0 .502 6.186C0 8.07 0 12 0 12s0 3.93.502 5.814a3.016 3.016 0 0 0 2.122 2.136c1.871.505 9.376.505 9.376.505s7.505 0 9.377-.505a3.015 3.015 0 0 0 2.122-2.136C24 15.93 24 12 24 12s0-3.93-.502-5.814zM9.545 15.568V8.432L15.818 12l-6.273 3.568z" /></svg>
          </a>
        </div>
      </div>

      <div>
        <div className="footer-col-title">Pages</div>
        <div className="footer-link-list">
          <a href="/">Home</a>
          <a href="#pricing">Pricing</a>
          <a href="#blog">Blog</a>
          <a href="#faq">FAQ</a>
          <a href="#contact">Contact</a>
        </div>
      </div>

      <div>
        <div className="footer-col-title">Contact</div>
        <div className="footer-link-list">
          <a href="mailto:hello@researchflow.ai">Mail us</a>
          <a href="tel:+10000000000">Call us</a>
        </div>
      </div>

      <div>
        <div className="footer-col-title">Company</div>
        <div className="footer-link-list">
          <a href="#">About</a>
          <a href="#">Careers</a>
          <a href="#">Privacy Policy</a>
          <a href="#">Terms of Service</a>
        </div>
      </div>

      <div>
        <div className="footer-col-title">Resources</div>
        <div className="footer-link-list">
          <a href="#">Blog</a>
          <a href="#">Help Center</a>
          <a href="#">API Documentation</a>
        </div>
      </div>
    </div>

    <div className="footer-wordmark" aria-hidden="true">ResearchFlow</div>

    <div className="footer-legal">
      <span>© 2026 ResearchFlow. All rights reserved.</span>
      <div className="footer-legal-right">
        <a href="#">Status</a>
        <a href="#">Sitemap</a>
        <a href="#" className="ph-badge">
          <span className="ph-disc">P</span>
          <span className="ph-text">
            <span className="ph-small">Available on</span>
            <span className="ph-main">Product Hunt</span>
          </span>
        </a>
      </div>
    </div>
  </footer>
    </div>
  );
}
