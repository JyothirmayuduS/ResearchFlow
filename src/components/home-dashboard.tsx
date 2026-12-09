"use client";

import { useActionState, useEffect, useState } from "react";
import {
  ArrowRight,
  BarChart3,
  ChevronDown,
  CloudUpload,
  FileText,
  FlaskConical,
  Lightbulb,
  Paperclip,
  Quote,
  Search,
  Sparkles,
} from "lucide-react";
import { LogoMark } from "@/components/logo-mark";
import { createProjectFromAsk, type ProjectActionState } from "@/lib/actions/projects";
import { clientLocalHour, greetingForHour } from "@/lib/utils";
import type { AuditLog, ResearchProject } from "@/lib/types";
import Link from "next/link";

const TABS = [
  { id: "search", label: "Smart Paper Search", icon: Search },
  { id: "summarize", label: "Smart Summarization", icon: FileText },
  { id: "citation", label: "Citation Generator", icon: Quote },
  { id: "report", label: "Research Report", icon: BarChart3 },
] as const;

const ACTIONS = [
  {
    label: "Start a new research project draft",
    icon: FileText,
    ask: "New research project draft",
  },
  {
    label: "Save a research idea to explore later",
    icon: Lightbulb,
    ask: "Research idea to explore",
  },
  {
    label: "Outline a literature review topic",
    icon: BarChart3,
    ask: "Literature review topic",
  },
  {
    label: "Capture an experiment question",
    icon: FlaskConical,
    ask: "Experiment question",
  },
] as const;

export function HomeDashboard({
  firstName,
  recentProjects,
  activity,
}: {
  firstName: string;
  recentProjects: ResearchProject[];
  activity: AuditLog[];
}) {
  const [activeTab, setActiveTab] = useState<string>("search");
  const [ask, setAsk] = useState("");
  const [greeting, setGreeting] = useState<string | null>(null);
  const [state, formAction, pending] = useActionState(
    createProjectFromAsk,
    {} as ProjectActionState,
  );

  useEffect(() => {
    setGreeting(greetingForHour(clientLocalHour()));
  }, []);

  return (
    <div className="rf-dash rf-home">
      <div className="rf-home-mark" aria-hidden="true">
        <LogoMark size={40} />
      </div>
      <h1 className="rf-home-title">
        {greeting ? `${greeting}, ${firstName}.` : `Hello, ${firstName}.`}
      </h1>
      <p className="rf-home-sub">What would you like to explore today?</p>
      <p className="rf-home-tag">
        Turn your research ideas into impactful insights with ResearchFlow.
      </p>

      <div className="rf-mode-row" role="tablist" aria-label="Research tools">
        {TABS.map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            type="button"
            role="tab"
            aria-selected={activeTab === id}
            onClick={() => setActiveTab(id)}
            className={`rf-mode-pill${activeTab === id ? " on" : ""}`}
          >
            <Icon strokeWidth={1.75} />
            {label}
          </button>
        ))}
      </div>

      <form action={formAction} className="rf-composer">
        <textarea
          name="ask"
          value={ask}
          onChange={(e) => setAsk(e.target.value)}
          placeholder="Describe a research idea… (opens Idea Analyst)"
          rows={3}
          aria-label="Research idea"
          onKeyDown={(e) => {
            // Enter = start; Shift+Enter = new line
            if (e.key !== "Enter" || e.shiftKey) return;
            if (e.nativeEvent.isComposing || e.keyCode === 229) return;
            e.preventDefault();
            if (!ask.trim() || pending) return;
            e.currentTarget.form?.requestSubmit();
          }}
        />
        <div className="rf-composer-bar">
          <button type="button" className="rf-icon-round" aria-label="Attach file" disabled>
            <Paperclip strokeWidth={1.75} />
          </button>
          <button type="button" className="rf-icon-round" aria-label="Upload" disabled>
            <CloudUpload strokeWidth={1.75} />
          </button>
          <button
            type="button"
            className="rf-icon-round"
            aria-label="Enhance"
            disabled
            title="Use Idea Analyst from the project workspace"
          >
            <Sparkles strokeWidth={1.75} />
          </button>
          <span className="rf-mode-select">
            Research Mode
            <ChevronDown strokeWidth={2} />
          </span>
          <span className="rf-composer-spacer" />
          <button
            type="submit"
            disabled={pending || !ask.trim()}
            className="rf-send"
            aria-label="Save research idea as project"
            title="Enter to send · Shift+Enter for new line"
          >
            <ArrowRight strokeWidth={2} />
          </button>
        </div>
        <p className="rf-composer-hint">Enter to send · Shift+Enter for new line</p>
        {state.error ? <p className="rf-composer-error">{state.error}</p> : null}
      </form>

      <div className="rf-actions-label">Or try these popular actions</div>
      <div className="rf-action-grid">
        {ACTIONS.map(({ label, icon: Icon, ask: seed }) => (
          <button
            key={label}
            type="button"
            className="rf-action-card"
            onClick={() => setAsk(seed)}
          >
            <Icon strokeWidth={1.75} />
            <span>{label}</span>
          </button>
        ))}
      </div>

      <section className="rf-split">
        <div>
          <div className="rf-panel-h">
            <h3>Recent projects</h3>
            <Link href="/projects">View all</Link>
          </div>
          {recentProjects.length === 0 ? (
            <p className="rf-empty">
              No projects yet. Use the Ask box above to save an idea.
            </p>
          ) : (
            <div className="rf-list">
              {recentProjects.map((p) => (
                <Link key={p.id} href={`/projects/${p.id}`} className="rf-list-item">
                  <div className="rf-list-title">{p.title}</div>
                  <div className="rf-list-meta">
                    {p.status}
                    {p.domain ? ` · ${p.domain}` : ""}
                  </div>
                </Link>
              ))}
            </div>
          )}
        </div>
        <div>
          <div className="rf-panel-h">
            <h3>Recent activity</h3>
          </div>
          {activity.length === 0 ? (
            <p className="rf-empty">Activity from project changes will show here.</p>
          ) : (
            <div className="rf-list">
              {activity.map((a) => (
                <div key={a.id} className="rf-list-item">
                  <div className="rf-list-title">{a.action.replaceAll(".", " ")}</div>
                  <div className="rf-list-meta">
                    {new Date(a.created_at).toLocaleString()}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </section>

      <Link href="/projects/new" className="rf-home-cta">
        Create research project
        <ArrowRight strokeWidth={2} />
      </Link>
    </div>
  );
}
