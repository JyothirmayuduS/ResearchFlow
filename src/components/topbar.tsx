"use client";

import Link from "next/link";
import { Bell, Search } from "lucide-react";
import { initials } from "@/lib/utils";

export function Topbar({
  fullName,
  email,
  searchAction,
}: {
  fullName?: string | null;
  email?: string | null;
  searchAction?: (formData: FormData) => void | Promise<void>;
}) {
  return (
    <header className="flex shrink-0 items-center justify-end gap-3 px-7 pb-2 pt-4">
      <form
        action={searchAction}
        className="flex h-10 w-full max-w-[420px] items-center gap-2.5 rounded-full border border-[var(--line-eee)] bg-[var(--bg-page)] px-3.5"
      >
        <Search className="size-4 shrink-0 stroke-[1.75] text-[var(--grey-aaa)]" />
        <input
          name="q"
          type="search"
          placeholder="Search anything..."
          aria-label="Search projects"
          className="min-w-0 flex-1 bg-transparent text-[13.5px] outline-none placeholder:text-[var(--grey-aaa)]"
        />
        <span className="hidden shrink-0 rounded-md border border-[var(--line-eee)] bg-[var(--bg-f1f1f1)] px-1.5 py-0.5 text-xs font-medium text-[var(--grey-aaa)] sm:inline">
          ⌘ K
        </span>
      </form>
      <button
        type="button"
        className="flex size-10 items-center justify-center rounded-full border border-[var(--line-eee)] bg-[var(--bg-f5f5f5)]"
        aria-label="Notifications"
        disabled
      >
        <Bell className="size-[18px] stroke-[1.75]" />
      </button>
      <Link
        href="/settings/profile"
        className="flex size-10 items-center justify-center rounded-full bg-[var(--ink-black)] text-[15px] font-semibold text-white"
        aria-label="Profile"
      >
        {initials(fullName, email)}
      </Link>
    </header>
  );
}
