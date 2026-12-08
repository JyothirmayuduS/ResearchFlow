import { redirect } from "next/navigation";
import { createClient } from "@/lib/supabase/server";
import { getSupabaseEnv } from "@/lib/supabase/env";
import { LandingPage } from "@/components/landing/landing-page";

/**
 * Public entry: signed-in users go to /home; signed-out users see Juice marketing.
 * Never render the authenticated sidebar shell here.
 */
export default async function RootPage() {
  const env = getSupabaseEnv();

  if (env.isConfigured) {
    const supabase = await createClient();
    const {
      data: { user },
    } = await supabase.auth.getUser();

    if (user) {
      redirect("/home");
    }
  }

  return <LandingPage />;
}
