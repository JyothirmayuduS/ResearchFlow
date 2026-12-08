import { HomeDashboard } from "@/components/home-dashboard";
import { getProfile, listActivity, listProjects, requireUser } from "@/lib/data";
import { displayFirstName } from "@/lib/utils";

export default async function HomePage() {
  const { user } = await requireUser();
  const [profile, projects, activity] = await Promise.all([
    getProfile(),
    listProjects(),
    listActivity(6),
  ]);

  const meta = user.user_metadata ?? {};
  const firstName = displayFirstName({
    fullName: profile?.full_name,
    email: profile?.email ?? user.email,
    metaFullName: typeof meta.full_name === "string" ? meta.full_name : null,
    metaName: typeof meta.name === "string" ? meta.name : null,
  });

  return (
    <HomeDashboard
      firstName={firstName}
      recentProjects={projects.slice(0, 5)}
      activity={activity}
    />
  );
}
