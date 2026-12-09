"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useRef } from "react";
import { useJuiceWorkspace } from "@/components/juice-workspace/juice-workspace-context";
import { initials } from "@/lib/utils";

export function JuiceTopbar({
  fullName,
  email,
  onMobileMenu,
}: {
  fullName?: string | null;
  email?: string | null;
  onMobileMenu: () => void;
}) {
  const pathname = usePathname();
  const workspace = useJuiceWorkspace();
  const searchRef = useRef<HTMLInputElement>(null);
  const avatar = initials(fullName || email || "U");

  const projectMatch = pathname.match(/^\/projects\/([^/]+)(?:\/(.*))?$/);
  const projectId = projectMatch?.[1];
  const sub = projectMatch?.[2] || "";
  const isHome = pathname === "/home" || pathname === "/";
  const isProjectsIndex = pathname === "/projects";
  const subLabel =
    sub === "idea"
      ? "Idea Analyst"
      : sub === "brief"
        ? "Research brief"
        : sub === "questions"
          ? "Research questions"
          : sub === "history"
            ? "Version history"
            : sub === "edit"
              ? "Edit"
              : sub
                ? sub
                : "Overview";

  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        searchRef.current?.focus();
      }
    }
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, []);

  return (
    <header className="topbar">
      <div className="topbar-left">
        <button
          className="mobile-menu-btn"
          type="button"
          aria-label="Toggle navigation"
          onClick={onMobileMenu}
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round">
            <line x1="3" y1="6" x2="21" y2="6" />
            <line x1="3" y1="12" x2="21" y2="12" />
            <line x1="3" y1="18" x2="21" y2="18" />
          </svg>
        </button>
        <nav className="breadcrumb" aria-label="Breadcrumb">
          {isHome ? (
            <span className="breadcrumb-current">Home</span>
          ) : isProjectsIndex ? (
            <span className="breadcrumb-current">My Projects</span>
          ) : projectId ? (
            <>
              <Link href="/projects">My Projects</Link>
              <span className="breadcrumb-sep">/</span>
              <Link href={`/projects/${projectId}`}>
                {workspace?.projectTitle || "Project"}
              </Link>
              <span className="breadcrumb-sep">/</span>
              <span className="breadcrumb-current">{subLabel}</span>
            </>
          ) : (
            <span className="breadcrumb-current">Workspace</span>
          )}
        </nav>
      </div>

      <div className="topbar-right">
        <label className="search-box">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
            <circle cx="11" cy="11" r="8" />
            <line x1="21" y1="21" x2="16.65" y2="16.65" />
          </svg>
          <input
            ref={searchRef}
            type="text"
            name="q"
            placeholder="Search anything..."
            aria-label="Search workspace"
          />
          <span className="kbd-badge">⌘K</span>
        </label>
        <button className="icon-btn" type="button" aria-label="Notifications" disabled>
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
            <path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9" />
            <path d="M13.73 21a2 2 0 0 1-3.46 0" />
          </svg>
          <span className="notif-dot" />
        </button>
        <div className="avatar" title={fullName || email || "Account"}>
          {avatar}
        </div>
      </div>
    </header>
  );
}