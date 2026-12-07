import { redirect } from "next/navigation";
import { ProfileForm } from "@/components/profile-form";
import { getProfile } from "@/lib/data";

export default async function ProfilePage() {
  const profile = await getProfile();
  if (!profile) {
    redirect("/login");
  }

  return (
    <div className="px-6 py-8">
      <div className="mx-auto mb-8 max-w-lg">
        <h1 className="text-2xl font-bold tracking-tight">Profile</h1>
        <p className="mt-1 text-sm text-neutral-600">
          Manage your ResearchFlow account.
        </p>
      </div>
      <ProfileForm profile={profile} />
    </div>
  );
}
