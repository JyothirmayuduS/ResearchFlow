"use client";

import { useState } from "react";
import { Button } from "@/components/ui/button";
import { createClient } from "@/lib/supabase/client";
import type { Provider } from "@supabase/supabase-js";

const PROVIDERS: {
  id: Provider;
  label: string;
  icon: React.ReactNode;
}[] = [
  {
    id: "google",
    label: "Continue with Google",
    icon: (
      <svg viewBox="0 0 24 24" className="h-4 w-4" aria-hidden="true">
        <path
          fill="currentColor"
          d="M21.35 11.1h-9.17v2.98h5.3c-.23 1.31-1.4 3.84-5.3 3.84-3.19 0-5.8-2.64-5.8-5.9s2.61-5.9 5.8-5.9c1.82 0 3.04.77 3.74 1.44l2.55-2.46C16.54 3.54 14.4 2.5 12.18 2.5 6.98 2.5 2.8 6.72 2.8 12s4.18 9.5 9.38 9.5c5.42 0 9-3.81 9-9.17 0-.62-.07-1.08-.17-1.53Z"
        />
      </svg>
    ),
  },
  {
    id: "apple",
    label: "Continue with Apple",
    icon: (
      <svg viewBox="0 0 24 24" className="h-4 w-4" aria-hidden="true">
        <path
          fill="currentColor"
          d="M16.37 12.63c.03 3.24 2.84 4.32 2.87 4.34-.02.08-.45 1.54-1.48 3.05-.89 1.3-1.81 2.6-3.26 2.63-1.43.02-1.89-.85-3.53-.85-1.63 0-2.14.82-3.49.87-1.4.05-2.47-1.41-3.37-2.7-1.84-2.66-3.24-7.52-1.36-10.8.94-1.63 2.62-2.66 4.44-2.69 1.39-.03 2.7.93 3.53.93.83 0 2.39-1.15 4.03-.98.69.03 2.62.28 3.86 2.1-.1.06-2.3 1.34-2.24 4.1ZM14.5 4.5c.75-.91 1.26-2.17 1.12-3.43-1.08.04-2.39.72-3.17 1.63-.7.8-1.31 2.09-1.15 3.31 1.21.09 2.45-.62 3.2-1.51Z"
        />
      </svg>
    ),
  },
  {
    id: "github",
    label: "Continue with GitHub",
    icon: (
      <svg viewBox="0 0 24 24" className="h-4 w-4" aria-hidden="true">
        <path
          fill="currentColor"
          d="M12 2C6.48 2 2 6.58 2 12.26c0 4.52 2.87 8.35 6.84 9.7.5.1.68-.22.68-.48 0-.24-.01-.87-.01-1.7-2.78.62-3.37-1.37-3.37-1.37-.45-1.18-1.11-1.5-1.11-1.5-.91-.64.07-.63.07-.63 1 .07 1.53 1.06 1.53 1.06.89 1.56 2.34 1.11 2.91.85.09-.66.35-1.11.63-1.37-2.22-.26-4.56-1.14-4.56-5.07 0-1.12.39-2.03 1.03-2.75-.1-.26-.45-1.31.1-2.73 0 0 .84-.27 2.75 1.05A9.3 9.3 0 0 1 12 6.84c.85 0 1.71.12 2.51.35 1.91-1.32 2.75-1.05 2.75-1.05.55 1.42.2 2.47.1 2.73.64.72 1.03 1.63 1.03 2.75 0 3.94-2.34 4.8-4.57 5.06.36.32.68.94.68 1.9 0 1.37-.01 2.47-.01 2.81 0 .26.18.59.69.48A10.03 10.03 0 0 0 22 12.26C22 6.58 17.52 2 12 2Z"
        />
      </svg>
    ),
  },
];

export function OAuthButtons({ next = "/home" }: { next?: string }) {
  const [pending, setPending] = useState<Provider | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function signInWith(provider: Provider) {
    setError(null);
    setPending(provider);

    try {
      const supabase = createClient();
      const origin = window.location.origin;
      const redirectTo = `${origin}/auth/callback?next=${encodeURIComponent(
        next.startsWith("/") ? next : "/home",
      )}`;

      const { error: oauthError } = await supabase.auth.signInWithOAuth({
        provider,
        options: {
          redirectTo,
          skipBrowserRedirect: false,
        },
      });

      if (oauthError) {
        setError(oauthError.message);
        setPending(null);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "OAuth sign-in failed.");
      setPending(null);
    }
  }

  return (
    <div className="space-y-3">
      <div className="relative py-1">
        <div className="absolute inset-0 flex items-center" aria-hidden="true">
          <div className="w-full border-t border-neutral-200" />
        </div>
        <div className="relative flex justify-center text-xs">
          <span className="bg-white px-3 font-medium uppercase tracking-wide text-neutral-500">
            Or continue with
          </span>
        </div>
      </div>

      <div className="grid gap-2">
        {PROVIDERS.map((provider) => (
          <Button
            key={provider.id}
            type="button"
            variant="outline"
            className="w-full justify-center"
            disabled={pending !== null}
            onClick={() => void signInWith(provider.id)}
          >
            {provider.icon}
            {pending === provider.id ? "Redirecting…" : provider.label}
          </Button>
        ))}
      </div>

      {error ? (
        <p className="rounded-xl bg-red-50 px-3 py-2 text-sm text-red-700">
          {error}
        </p>
      ) : null}
    </div>
  );
}
