import { redirect } from "next/navigation";
import { createClient } from "@/lib/supabase/server";
import { getSupabaseEnv } from "@/lib/supabase/env";
import Link from "next/link";
import { LogoMark } from "@/components/logo-mark";

/**
 * Public entry: signed-in users go to /home; everyone else stays on marketing/login.
 * Never render the authenticated sidebar shell here.
 * (Juice marketing landing in PR #6 replaces this signed-out surface when merged.)
 */
export default async function RootPage() {
  const env = getSupabaseEnv();
  if (!env.isConfigured) {
    return (
      <main className="mx-auto flex min-h-screen max-w-lg flex-col items-center justify-center gap-4 px-6 text-center">
        <LogoMark size={40} />
        <h1 className="text-2xl font-bold">ResearchFlow</h1>
        <p className="text-sm text-neutral-600">
          Set <code className="rounded bg-neutral-100 px-1">NEXT_PUBLIC_SUPABASE_URL</code>{" "}
          and{" "}
          <code className="rounded bg-neutral-100 px-1">NEXT_PUBLIC_SUPABASE_ANON_KEY</code>{" "}
          in <code className="rounded bg-neutral-100 px-1">.env.local</code> to continue.
          Expected URL:{" "}
          <code className="rounded bg-neutral-100 px-1">{env.expectedUrl}</code>
        </p>
        <Link
          href="/login"
          className="rounded-full bg-neutral-950 px-5 py-2.5 text-sm font-semibold text-white"
        >
          Go to login
        </Link>
      </main>
    );
  }

  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();

  if (user) {
    redirect("/home");
  }

  // Signed-out: login only (no app chrome). Juice landing PR #6 can replace this redirect.
  redirect("/login");
}
