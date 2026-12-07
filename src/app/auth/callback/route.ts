import { NextResponse } from "next/server";
import { createClient } from "@/lib/supabase/server";

export async function GET(request: Request) {
  const { searchParams, origin } = new URL(request.url);
  const code = searchParams.get("code");
  const oauthError = searchParams.get("error");
  const oauthErrorDescription = searchParams.get("error_description");
  const nextParam = searchParams.get("next") ?? "/home";
  const next = nextParam.startsWith("/") ? nextParam : "/home";

  if (oauthError) {
    const login = new URL("/login", origin);
    login.searchParams.set("error", "auth_callback");
    if (oauthErrorDescription) {
      login.searchParams.set("error_description", oauthErrorDescription);
    }
    return NextResponse.redirect(login);
  }

  if (code) {
    const supabase = await createClient();
    // PKCE: browser client stores code_verifier; exchangeCodeForSession completes social + email links.
    const { error } = await supabase.auth.exchangeCodeForSession(code);
    if (!error) {
      return NextResponse.redirect(`${origin}${next}`);
    }
  }

  return NextResponse.redirect(`${origin}/login?error=auth_callback`);
}
