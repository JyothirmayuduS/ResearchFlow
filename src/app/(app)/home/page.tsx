import { HomeDashboard } from "@/components/home-dashboard";
import { getProfile, listActivity, listProjects } from "@/lib/data";

export default async function HomePage() {
  const [profile, projects, activity] = await Promise.all([
    getProfile(),
    listProjects(),
    listActivity(6),
  ]);

  const firstName =
    profile?.full_name?.trim().split(/\s+/)[0] ||
    profile?.email?.split("@")[0] ||
    "Researcher";

  return (
    <HomeDashboard
      firstName={firstName}
      recentProjects={projects.slice(0, 5)}
      activity={activity}
    />
  );
}
