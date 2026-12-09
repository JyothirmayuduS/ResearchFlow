import { redirect } from "next/navigation";
import { JuiceAppShell } from "@/components/juice-workspace/juice-app-shell";
import { getProfile, listProjects, requireUser } from "@/lib/data";
import { getSupabaseEnv } from "@/lib/supabase/env";
import "@/components/juice-workspace/juice-idea-analyst-chat.css";
import "@/components/juice-workspace/juice-shell-dashboard.css";

export default async function AppLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  const env = getSupabaseEnv();
  if (!env.isConfigured) {
    redirect("/");
  }

  await requireUser();
  const [profile, projects] = await Promise.all([
    getProfile(),
    listProjects({ includeArchived: false }),
  ]);

  const recent = projects.slice(0, 5).map((p) => ({ id: p.id, title: p.title }));

  return (
    <div className="juice-workspace min-h-screen">
      <JuiceAppShell
        recentProjects={recent}
        fullName={profile?.full_name}
        email={profile?.email}
      >
        {children}
      </JuiceAppShell>
    </div>
  );
}