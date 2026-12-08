"use client";

import { usePathname } from "next/navigation";
import { JuiceSidebar } from "@/components/juice-workspace/juice-sidebar";
import { JuiceTopbar } from "@/components/juice-workspace/juice-topbar";
import {
  JuiceWorkspaceProvider,
  useJuiceWorkspace,
} from "@/components/juice-workspace/juice-workspace-context";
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
  const pathname = usePathname();
  const ideaChatRoute = /^\/projects\/[^/]+\/idea$/.test(pathname || "");

  return (
    <JuiceWorkspaceProvider>
      <JuiceAppShellInner
        recentProjects={recentProjects}
        fullName={fullName}
        email={email}
        ideaChatRoute={ideaChatRoute}
      >
        {children}
      </JuiceAppShellInner>
    </JuiceWorkspaceProvider>
  );
}

function JuiceAppShellInner({
  recentProjects,
  fullName,
  email,
  ideaChatRoute,
  children,
}: {
  recentProjects: Pick<ResearchProject, "id" | "title">[];
  fullName?: string | null;
  email?: string | null;
  ideaChatRoute: boolean;
  children: React.ReactNode;
}) {
  const workspace = useJuiceWorkspace();
  const mobileOpen = workspace?.mobileNavOpen ?? false;

  return (
    <div className="app-shell">
      <JuiceSidebar
        recentProjects={recentProjects}
        fullName={fullName}
        email={email}
        mobileOpen={mobileOpen}
      />
      <div className={`main-area${ideaChatRoute ? " main-area--idea-chat" : ""}`}>
        {!ideaChatRoute ? (
          <JuiceTopbar
            fullName={fullName}
            email={email}
            onMobileMenu={() => workspace?.setMobileNavOpen((v) => !v)}
          />
        ) : null}
        {children}
      </div>
    </div>
  );
}