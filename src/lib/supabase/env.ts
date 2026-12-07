export function getSupabaseEnv() {
  const url = process.env.NEXT_PUBLIC_SUPABASE_URL;
  const anonKey = process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY;

  return {
    url: url ?? "",
    anonKey: anonKey ?? "",
    isConfigured: Boolean(url && anonKey),
    projectRef: "guczobgfibksxgwjtwjn",
    expectedUrl: "https://guczobgfibksxgwjtwjn.supabase.co",
  };
}

export function assertSupabaseEnv() {
  const env = getSupabaseEnv();
  if (!env.isConfigured) {
    throw new Error(
      "Missing NEXT_PUBLIC_SUPABASE_URL or NEXT_PUBLIC_SUPABASE_ANON_KEY. " +
        "Set them in .env.local (URL is typically https://guczobgfibksxgwjtwjn.supabase.co).",
    );
  }
  return env as { url: string; anonKey: string; isConfigured: true; projectRef: string; expectedUrl: string };
}
