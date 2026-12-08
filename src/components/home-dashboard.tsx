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
import { clientLocalHour, cn, greetingForHour } from "@/lib/utils";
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
  // Compute after mount so SSR UTC cannot force the wrong band (e.g. Afternoon → Evening).
  const [greeting, setGreeting] = useState<string | null>(null);
  const [state, formAction, pending] = useActionState(
    createProjectFromAsk,
    {} as ProjectActionState,
  );

  useEffect(() => {
    setGreeting(greetingForHour(clientLocalHour()));
  }, []);

  return (
    <div className="mx-auto flex w-full max-w-[820px] flex-col items-center px-5 pb-12 pt-6 sm:px-10">
      <section className="w-full text-center">
        <div className="mb-4 flex justify-center text-neutral-950">
          <LogoMark size={40} />
        </div>
        <h1 className="mb-1.5 text-[34px] font-bold leading-tight tracking-tight">
          {greeting ? `${greeting}, ${firstName}.` : `Hello, ${firstName}.`}
        </h1>
        <h2 className="mb-2 text-xl font-semibold tracking-tight">
          What would you like to explore today?
        </h2>
        <p className="mb-6 text-[13.5px] text-neutral-600">
          Turn your research ideas into impactful insights with ResearchFlow.
        </p>

        <div
          className="mb-5 flex flex-wrap justify-center gap-2.5"
          role="tablist"
          aria-label="Research tools"
        >
          {TABS.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={activeTab === id}
              onClick={() => setActiveTab(id)}
              className={cn(
                "inline-flex items-center gap-2 whitespace-nowrap rounded-full border border-neutral-300 bg-white px-[18px] py-2.5 text-[13.5px] font-medium transition-colors",
                activeTab === id
                  ? "border-neutral-950 bg-neutral-950 text-white"
                  : "hover:bg-neutral-100",
              )}
            >
              <Icon className="size-4 stroke-[1.75]" />
              {label}
            </button>
          ))}
        </div>
      </section>

      <form
        action={formAction}
        className="w-full rounded-[20px] border border-neutral-200 bg-white p-[18px] shadow-[0_1px_2px_rgba(0,0,0,0.02)]"
      >
        <textarea
          name="ask"
          value={ask}
          onChange={(e) => setAsk(e.target.value)}
          placeholder="Describe a research idea… (opens Idea Analyst)"
          rows={3}
          aria-label="Research idea"
          className="min-h-[72px] w-full resize-none bg-transparent text-[15px] leading-relaxed outline-none placeholder:text-neutral-400"
        />
        <div className="mt-2 flex items-center gap-2.5 pt-1">
          <button
            type="button"
            className="flex size-9 items-center justify-center rounded-full border border-neutral-200"
            aria-label="Attach file"
            disabled
          >
            <Paperclip className="size-4 stroke-[1.75]" />
          </button>
          <button
            type="button"
            className="flex size-9 items-center justify-center rounded-full border border-neutral-200"
            aria-label="Upload"
            disabled
          >
            <CloudUpload className="size-4 stroke-[1.75]" />
          </button>
          <button
            type="button"
            className="flex size-9 items-center justify-center rounded-full border border-neutral-200"
            aria-label="Enhance"
            disabled
            title="Use Idea Analyst from the project workspace"
          >
            <Sparkles className="size-4 stroke-[1.75]" />
          </button>
          <span className="mx-0.5 h-[22px] w-px bg-neutral-200" />
          <span className="inline-flex items-center gap-1.5 rounded-full border border-neutral-200 px-3.5 py-2 text-[13px] font-medium">
            Research Mode
            <ChevronDown className="size-3.5 stroke-2" />
          </span>
          <span className="flex-1" />
          <button
            type="submit"
            disabled={pending || !ask.trim()}
            className="flex size-10 items-center justify-center rounded-full bg-neutral-950 text-white disabled:opacity-40"
            aria-label="Save research idea as project"
          >
            <ArrowRight className="size-[18px] stroke-2" />
          </button>
        </div>
        {state.error ? (
          <p className="mt-3 text-sm text-red-600">{state.error}</p>
        ) : null}
      </form>

      <section className="mt-8 w-full">
        <div className="mb-5 flex items-center gap-4">
          <div className="h-px flex-1 bg-neutral-200" />
          <span className="whitespace-nowrap text-[13px] text-neutral-400">
            Or try these popular actions
          </span>
          <div className="h-px flex-1 bg-neutral-200" />
        </div>
        <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2">
          {ACTIONS.map(({ label, icon: Icon, ask: seed }) => (
            <button
              key={label}
              type="button"
              onClick={() => setAsk(seed)}
              className="flex items-start gap-3 rounded-xl border border-neutral-200 bg-white px-4 py-[18px] text-left text-[13.5px] font-medium leading-snug hover:border-neutral-300 hover:bg-neutral-50"
            >
              <Icon className="mt-0.5 size-[18px] shrink-0 stroke-[1.75]" />
              <span>{label}</span>
            </button>
          ))}
        </div>
      </section>

      <section className="mt-10 grid w-full gap-6 sm:grid-cols-2">
        <div>
          <div className="mb-3 flex items-center justify-between">
            <h3 className="text-sm font-semibold">Recent projects</h3>
            <Link href="/projects" className="text-xs font-medium text-neutral-600 hover:text-neutral-950">
              View all
            </Link>
          </div>
          <div className="space-y-2">
            {recentProjects.length === 0 ? (
              <p className="rounded-xl border border-dashed border-neutral-200 px-4 py-6 text-sm text-neutral-500">
                No projects yet. Use the Ask box above to save an idea.
              </p>
            ) : (
              recentProjects.map((p) => (
                <Link
                  key={p.id}
                  href={`/projects/${p.id}`}
                  className="block rounded-xl border border-neutral-200 bg-white px-4 py-3 hover:bg-neutral-50"
                >
                  <div className="text-sm font-medium">{p.title}</div>
                  <div className="mt-1 text-xs text-neutral-500 capitalize">
                    {p.status}
                    {p.domain ? ` · ${p.domain}` : ""}
                  </div>
                </Link>
              ))
            )}
          </div>
        </div>
        <div>
          <h3 className="mb-3 text-sm font-semibold">Recent activity</h3>
          <div className="space-y-2">
            {activity.length === 0 ? (
              <p className="rounded-xl border border-dashed border-neutral-200 px-4 py-6 text-sm text-neutral-500">
                Activity from project changes will show here.
              </p>
            ) : (
              activity.map((a) => (
                <div
                  key={a.id}
                  className="rounded-xl border border-neutral-200 bg-white px-4 py-3 text-sm"
                >
                  <div className="font-medium">{a.action.replaceAll(".", " ")}</div>
                  <div className="mt-1 text-xs text-neutral-500">
                    {new Date(a.created_at).toLocaleString()}
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      </section>

      <div className="mt-8">
        <Link
          href="/projects/new"
          className="inline-flex items-center gap-2 rounded-full bg-neutral-950 px-5 py-2.5 text-sm font-semibold text-white hover:bg-neutral-800"
        >
          Create research project
          <ArrowRight className="size-4" />
        </Link>
      </div>
    </div>
  );
}
