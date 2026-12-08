"use client";

import { createContext, useContext, useEffect, useMemo, useState } from "react";

type JuiceWorkspaceContextValue = {
  projectTitle: string | null;
  setProjectTitle: (title: string | null) => void;
  mobileNavOpen: boolean;
  setMobileNavOpen: (open: boolean | ((prev: boolean) => boolean)) => void;
};

const JuiceWorkspaceContext = createContext<JuiceWorkspaceContextValue | null>(
  null,
);

export function JuiceWorkspaceProvider({ children }: { children: React.ReactNode }) {
  const [projectTitle, setProjectTitle] = useState<string | null>(null);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const value = useMemo(
    () => ({ projectTitle, setProjectTitle, mobileNavOpen, setMobileNavOpen }),
    [projectTitle, mobileNavOpen],
  );
  return (
    <JuiceWorkspaceContext.Provider value={value}>
      {children}
    </JuiceWorkspaceContext.Provider>
  );
}

export function useJuiceWorkspace() {
  return useContext(JuiceWorkspaceContext);
}

export function JuiceProjectTitleSync({ title }: { title: string }) {
  const ctx = useJuiceWorkspace();
  useEffect(() => {
    if (!ctx) return;
    ctx.setProjectTitle(title);
    return () => ctx.setProjectTitle(null);
  }, [ctx, title]);
  return null;
}