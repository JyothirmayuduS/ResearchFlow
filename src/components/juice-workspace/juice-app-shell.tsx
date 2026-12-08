"use client";

import { useState } from "react";
import { JuiceSidebar } from "@/components/juice-workspace/juice-sidebar";
import { JuiceTopbar } from "@/components/juice-workspace/juice-topbar";
import { JuiceWorkspaceProvider } from "@/components/juice-workspace/juice-workspace-context";
import type { ResearchProject } from "@/lib/types";

export function JuiceAppShell({
  recentProjects,
  fullName,
  email,
  children,
}: {
  recentProjects: Pick<ResearchProject, "id" | "title">[];
  fullName?: string | null;
  email?: string | null;
  children: React.ReactNode;
}) {
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <JuiceWorkspaceProvider>
    <div className="app-shell">
      <JuiceSidebar
        recentProjects={recentProjects}
        fullName={fullName}
        email={email}
        mobileOpen={mobileOpen}
      />
      <div className="main-area">
        <JuiceTopbar
          fullName={fullName}
          email={email}
          onMobileMenu={() => setMobileOpen((v) => !v)}
        />
        {children}
      </div>
    </div>
    </JuiceWorkspaceProvider>
  );
}