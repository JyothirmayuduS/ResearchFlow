import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

/** Default timezone when the browser zone is unavailable (product audience). */
export const DEFAULT_APP_TIME_ZONE = "Asia/Calcutta";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

/**
 * Time-of-day greeting bands (local hour 0–23):
 * - Morning: 05–11
 * - Afternoon: 12–16
 * - Evening: 17–04
 */
export function greetingForHour(hour: number): string {
  const h = ((Math.floor(hour) % 24) + 24) % 24;
  if (h >= 5 && h < 12) return "Good Morning";
  if (h >= 12 && h < 17) return "Good Afternoon";
  return "Good Evening";
}

/** Local hour in a given IANA time zone (falls back to Asia/Calcutta). */
export function localHour(
  date: Date = new Date(),
  timeZone: string = DEFAULT_APP_TIME_ZONE,
): number {
  try {
    const parts = new Intl.DateTimeFormat("en-US", {
      hour: "numeric",
      hourCycle: "h23",
      timeZone,
    }).formatToParts(date);
    const hourPart = parts.find((p) => p.type === "hour")?.value;
    const hour = hourPart == null ? NaN : Number.parseInt(hourPart, 10);
    if (Number.isFinite(hour)) return hour;
  } catch {
    // Invalid timeZone — fall through.
  }
  return date.getHours();
}

/** Browser-local hour when available; otherwise Asia/Calcutta. */
export function clientLocalHour(date: Date = new Date()): number {
  if (typeof Intl !== "undefined") {
    try {
      const tz = Intl.DateTimeFormat().resolvedOptions().timeZone;
      if (tz) return localHour(date, tz);
    } catch {
      // ignore
    }
  }
  return localHour(date, DEFAULT_APP_TIME_ZONE);
}

/**
 * First name for greetings — never a hardcoded demo name.
 * Prefers profile full_name, then auth metadata (full_name / name), then email local-part.
 */
export function displayFirstName(opts: {
  fullName?: string | null;
  email?: string | null;
  metaFullName?: string | null;
  metaName?: string | null;
  fallback?: string;
}): string {
  const candidates = [
    opts.fullName,
    opts.metaFullName,
    opts.metaName,
    opts.email?.includes("@") ? opts.email.split("@")[0] : opts.email,
  ];
  for (const raw of candidates) {
    const trimmed = raw?.trim();
    if (!trimmed) continue;
    const first = trimmed.split(/\s+/)[0];
    if (first) return first;
  }
  return opts.fallback ?? "Researcher";
}

export function initials(name: string | null | undefined, email?: string | null) {
  const source = (name && name.trim()) || (email && email.split("@")[0]) || "?";
  const parts = source.split(/\s+/).filter(Boolean);
  if (parts.length >= 2) {
    return (parts[0][0] + parts[1][0]).toUpperCase();
  }
  return source.slice(0, 1).toUpperCase();
}
