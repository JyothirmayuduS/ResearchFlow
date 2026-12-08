"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { JuiceLogoIcon } from "@/components/juice-workspace/juice-icons";
import { signOut } from "@/lib/actions/auth";
import { initials } from "@/lib/utils";
import type { ResearchProject } from "@/lib/types";

const MAIN_NAV = [
  {
    href: "/home",
    label: "Home",
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
        <path d="m3 9 9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z" />
        <polyline points="9 22 9 12 15 12 15 22" />
      </svg>
    ),
  },
  {
    href: "/projects",
    label: "My Projects",
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
        <path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z" />
      </svg>
    ),
  },
  {
    href: "/library",
    label: "Research Library",
    locked: true,
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
        <path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1 0-5H20" />
      </svg>
    ),
  },
  {
    href: "/templates",
    label: "Templates",
    locked: true,
    icon: (
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
        <rect x="3" y="3" width="7" height="7" rx="1" />
        <rect x="14" y="3" width="7" height="7" rx="1" />
        <rect x="14" y="14" width="7" height="7" rx="1" />
        <rect x="3" y="14" width="7" height="7" rx="1" />
      </svg>
    ),
  },
];

export function JuiceSidebar({
  recentProjects,
  fullName,
  email,
  mobileOpen,
}: {
  recentProjects: Pick<ResearchProject, "id" | "title">[];
  fullName?: string | null;
  email?: string | null;
  mobileOpen?: boolean;
}) {
  const pathname = usePathname();
  const avatar = initials(fullName || email || "U");

  return (
    <aside
      className={`sidebar${mobileOpen ? " open" : ""}`}
      aria-label="Workspace navigation"
    >
      <div className="sidebar-top">
        <Link href="/home" className="brand-lockup">
          <JuiceLogoIcon />
          <span>ResearchFlow</span>
        </Link>

        <nav className="nav-section" aria-label="Main">
          {MAIN_NAV.map(({ href, label, icon, locked }) => {
            const active =
              pathname === href ||
              (href === "/projects" && pathname.startsWith("/projects"));
            if (locked) {
              return (
                <span key={href} className="nav-item" style={{ cursor: "not-allowed", opacity: 0.55 }}>
                  <span className="nav-item-left">
                    {icon}
                    <span>{label}</span>
                  </span>
                </span>
              );
            }
            return (
              <Link
                key={href}
                href={href}
                className={`nav-item${active ? " active" : ""}`}
                aria-current={active ? "page" : undefined}
              >
                <span className="nav-item-left">
                  {icon}
                  <span>{label}</span>
                </span>
              </Link>
            );
          })}
        </nav>

        <div className="sidebar-divider" />

        <div className="nav-section">
          <div className="nav-group-label">Recent Projects</div>
          {recentProjects.length === 0 ? (
            <span className="nav-item" style={{ cursor: "default" }}>
              <span className="nav-item-left">
                <span>No projects yet</span>
              </span>
            </span>
          ) : (
            recentProjects.map((p) => (
              <Link key={p.id} href={`/projects/${p.id}`} className="project-pill">
                <span className="nav-item-left">
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                    <polyline points="14 2 14 8 20 8" />
                  </svg>
                  <span>{p.title}</span>
                </span>
                <span className="project-stage-tag">Stage 2</span>
              </Link>
            ))
          )}
        </div>
      </div>

      <div className="sidebar-bottom">
        <div className="upgrade-card">
          <div className="upgrade-head">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
              <path d="m12 3-1.912 5.813a2 2 0 0 1-1.275 1.275L3 12l5.813 1.912a2 2 0 0 1 1.275 1.275L12 21l1.912-5.813a2 2 0 0 1 1.275-1.275L21 12l-5.813-1.912a2 2 0 0 1-1.275-1.275L12 3Z" />
            </svg>
            <span>Upgrade to Pro</span>
          </div>
          <p className="upgrade-copy">
            Unlock advanced evidence verification and unlimited literature mapping.
          </p>
          <button className="btn-pill btn-black" type="button" disabled>
            Upgrade
          </button>
        </div>

        <div className="sidebar-utility">
          <Link href="/settings/profile" className="nav-item">
            <span className="nav-item-left">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
                <circle cx="12" cy="12" r="3" />
                <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" />
              </svg>
              <span>Settings</span>
            </span>
          </Link>
          <span className="nav-item" style={{ cursor: "not-allowed", opacity: 0.55 }}>
            <span className="nav-item-left">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
                <circle cx="12" cy="12" r="10" />
                <path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3" />
                <line x1="12" y1="17" x2="12.01" y2="17" />
              </svg>
              <span>Help &amp; Support</span>
            </span>
          </span>
          <form action={signOut}>
            <button type="submit" className="nav-item" style={{ width: "100%", textAlign: "left" }}>
              <span className="nav-item-left">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4" />
                  <polyline points="16 17 21 12 16 7" />
                  <line x1="21" y1="12" x2="9" y2="12" />
                </svg>
                <span>Logout</span>
              </span>
            </button>
          </form>
        </div>

        <div className="sidebar-user">
          <div className="user-info">
            <div className="avatar">{avatar}</div>
            <div style={{ minWidth: 0 }}>
              <div className="user-name">{fullName?.trim() || "Researcher"}</div>
              <div className="user-email">{email || ""}</div>
            </div>
          </div>
        </div>
      </div>
    </aside>
  );
}