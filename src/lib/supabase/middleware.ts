import { createServerClient } from "@supabase/ssr";
import { NextResponse, type NextRequest } from "next/server";
import { getSupabaseEnv } from "./env";

/** Routes that never require a session (marketing + auth). */
function isPublicPath(path: string): boolean {
  if (path === "/") return true;
  return (
    path.startsWith("/login") ||
    path.startsWith("/signup") ||
    path.startsWith("/forgot-password") ||
    path.startsWith("/auth")
  );
}

/** Authenticated app chrome — must not render for anonymous visitors. */
function isProtectedAppPath(path: string): boolean {
  if (path === "/dashboard" || path.startsWith("/dashboard/")) return true;
  if (path === "/home" || path.startsWith("/home/")) return true;
  if (path === "/projects" || path.startsWith("/projects/")) return true;
  if (path === "/settings" || path.startsWith("/settings/")) return true;
  if (path === "/library" || path.startsWith("/library/")) return true;
  if (path === "/templates" || path.startsWith("/templates/")) return true;
  return false;
}

export async function updateSession(request: NextRequest) {
  let supabaseResponse = NextResponse.next({ request });
  const env = getSupabaseEnv();
  const path = request.nextUrl.pathname;

  // Without Supabase env, never serve app chrome — send visitors to marketing/root.
  if (!env.isConfigured) {
    if (isProtectedAppPath(path)) {
      const url = request.nextUrl.clone();
      url.pathname = "/";
      url.search = "";
      return NextResponse.redirect(url);
    }
    return supabaseResponse;
  }

  const supabase = createServerClient(env.url, env.anonKey, {
    cookies: {
      getAll() {
        return request.cookies.getAll();
      },
      setAll(cookiesToSet) {
        cookiesToSet.forEach(({ name, value }) => {
          request.cookies.set(name, value);
        });
        supabaseResponse = NextResponse.next({ request });
        cookiesToSet.forEach(({ name, value, options }) => {
          supabaseResponse.cookies.set(name, value, options);
        });
      },
    },
  });

  const {
    data: { user },
  } = await supabase.auth.getUser();

  // Canonical alias used in some docs / bookmarks.
  if (path === "/dashboard" || path.startsWith("/dashboard/")) {
    const url = request.nextUrl.clone();
    url.pathname = user ? "/home" : "/login";
    if (!user) {
      url.searchParams.set("next", "/home");
    } else {
      url.search = "";
    }
    return NextResponse.redirect(url);
  }

  if (!user && (isProtectedAppPath(path) || !isPublicPath(path))) {
    const url = request.nextUrl.clone();
    // Prefer login so `next` is preserved; `/` is marketing once Juice landing merges.
    url.pathname = "/login";
    url.searchParams.set("next", path);
    return NextResponse.redirect(url);
  }

  if (user && (path === "/login" || path === "/signup" || path === "/forgot-password")) {
    const url = request.nextUrl.clone();
    url.pathname = "/home";
    url.search = "";
    return NextResponse.redirect(url);
  }

  return supabaseResponse;
}
