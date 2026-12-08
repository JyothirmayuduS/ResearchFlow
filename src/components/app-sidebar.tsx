"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  BookOpen,
  CircleHelp,
  FileText,
  Folder,
  Home,
  LayoutGrid,
  LogOut,
  Settings,
  Sparkles,
} from "lucide-react";
import { LogoMark } from "@/components/logo-mark";
import { signOut } from "@/lib/actions/auth";
import { cn } from "@/lib/utils";
import type { ResearchProject } from "@/lib/types";

const NAV = [
  { href: "/home", label: "Home", icon: Home },
  { href: "/projects", label: "My Projects", icon: Folder },
  { href: "/library", label: "Research Library", icon: BookOpen, locked: true },
  { href: "/templates", label: "Templates", icon: LayoutGrid, locked: true },
];

export function AppSidebar({
  recentProjects,
}: {
  recentProjects: Pick<ResearchProject, "id" | "title">[];
}) {
  const pathname = usePathname();

  return (
    <aside className="flex h-full w-[252px] min-w-[252px] flex-col border-r border-[var(--line-eee)] bg-[var(--bg-sidebar)] px-3.5 pb-4 pt-5">
      <Link href="/home" className="mb-5 flex items-center gap-2.5 px-2">
        <LogoMark size={28} />
        <span className="text-[16px] font-bold tracking-tight text-[var(--ink-primary)]">
          ResearchFlow
        </span>
      </Link>

      <nav className="flex flex-col gap-0.5" aria-label="Primary">
        {NAV.map(({ href, label, icon: Icon, locked }) => {
          const active =
            pathname === href || (href !== "/home" && pathname.startsWith(href));
          if (locked) {
            return (
              <span
                key={href}
                className="flex cursor-not-allowed items-center gap-3 rounded-[10px] px-3 py-2.5 text-sm font-medium text-neutral-400"
                title="Coming in a later stage"
              >
                <Icon className="size-[18px] stroke-[1.75]" />
                {label}
              </span>
            );
          }
          return (
            <Link
              key={href}
              href={href}
              className={cn(
                "flex items-center gap-3 rounded-[10px] px-3 py-2.5 text-sm font-medium text-neutral-950 transition-colors hover:bg-black/5",
                active && "bg-[var(--bg-f1f1f1)] font-semibold",
              )}
            >
              <Icon className="size-[18px] stroke-[1.75]" />
              {label}
            </Link>
          );
        })}
      </nav>

      <div className="mx-2 my-4 h-px bg-[var(--line-eee)]" />

      <div className="mb-2 flex items-center justify-between px-3 text-[13px] font-semibold text-neutral-950">
        <span>Recent Projects</span>
      </div>
      <div className="flex flex-col gap-0.5">
        {recentProjects.length === 0 ? (
          <p className="px-3 py-2 text-xs text-neutral-500">No projects yet</p>
        ) : (
          recentProjects.map((p) => (
            <Link
              key={p.id}
              href={`/projects/${p.id}`}
              className="flex items-center gap-2.5 rounded-lg px-3 py-2 text-[13px] text-neutral-950 hover:bg-black/5"
            >
              <span className="flex size-[18px] shrink-0 items-center justify-center rounded-[3px] border-[1.5px] border-neutral-950">
                <FileText className="size-[11px] stroke-2" />
              </span>
              <span className="truncate">{p.title}</span>
            </Link>
          ))
        )}
      </div>

      <div className="min-h-6 flex-1" />

      <div className="mx-0.5 mb-3 rounded-2xl bg-[var(--bg-f2f2f2)] p-3.5">
        <Sparkles className="mb-2 size-[18px] stroke-[1.75]" />
        <div className="mb-1 text-sm font-bold text-[var(--ink-primary)]">Upgrade to Pro</div>
        <p className="mb-3.5 text-xs leading-snug text-[var(--grey-666)]">
          Unlock advanced research features and AI insights.
        </p>
        <button
          type="button"
          disabled
          className="block w-full cursor-not-allowed rounded-full bg-[var(--ink-black)] px-4 py-2.5 text-center text-[13px] font-semibold text-white opacity-70"
        >
          Upgrade
        </button>
      </div>

      <div className="flex flex-col gap-0.5">
        <Link
          href="/settings/profile"
          className="flex items-center gap-3 rounded-[10px] px-3 py-2.5 text-[13.5px] font-medium text-[var(--ink-primary)] hover:bg-black/5"
        >
          <Settings className="size-[18px] stroke-[1.75]" />
          Settings
        </Link>
        <form action={signOut}>
          <button
            type="submit"
            className="flex w-full cursor-pointer items-center gap-3 rounded-[10px] bg-transparent px-3 py-2.5 text-left text-[13.5px] font-medium text-[var(--ink-primary)] hover:bg-black/5"
          >
            <LogOut className="size-[18px] stroke-[1.75]" />
            Logout
          </button>
        </form>
        <span className="flex cursor-not-allowed items-center gap-3 rounded-[10px] px-3 py-2.5 text-[13.5px] font-medium text-neutral-400">
          <CircleHelp className="size-[18px] stroke-[1.75]" />
          Help &amp; Support
        </span>
      </div>
    </aside>
  );
}
