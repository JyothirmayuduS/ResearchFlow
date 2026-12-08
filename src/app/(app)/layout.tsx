import { redirect } from "next/navigation";
import { AppSidebar } from "@/components/app-sidebar";
import { Topbar } from "@/components/topbar";
import { getProfile, listProjects, requireUser } from "@/lib/data";
import { getSupabaseEnv } from "@/lib/supabase/env";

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
    <div className="flex min-h-screen bg-[var(--bg-page)]">
      <div className="sticky top-0 hidden h-screen md:block">
        <AppSidebar recentProjects={recent} />
      </div>
      <div className="flex min-w-0 flex-1 flex-col">
        <Topbar fullName={profile?.full_name} email={profile?.email} />
        <main className="flex-1 overflow-y-auto">{children}</main>
      </div>
    </div>
  );
}
