"use client";

import { useEffect, useId, useRef, useState } from "react";
import Link from "next/link";
import { LogOut, UserRound } from "lucide-react";
import { initials } from "@/lib/utils";
import { signOut } from "@/lib/actions/auth";

export function ProfileMenu({
  fullName,
  email,
}: {
  fullName?: string | null;
  email?: string | null;
}) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const menuId = useId();
  const label = fullName?.trim() || email || "Account";

  useEffect(() => {
    if (!open) return;

    function onPointerDown(event: MouseEvent) {
      if (!rootRef.current?.contains(event.target as Node)) {
        setOpen(false);
      }
    }

    function onKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") setOpen(false);
    }

    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  return (
    <div ref={rootRef} className="relative">
      <button
        type="button"
        className="flex size-10 items-center justify-center rounded-full bg-[var(--ink-black)] text-[15px] font-semibold text-white transition-opacity hover:opacity-90"
        aria-label="Open profile menu"
        aria-haspopup="menu"
        aria-expanded={open}
        aria-controls={menuId}
        onClick={() => setOpen((value) => !value)}
      >
        {initials(fullName, email)}
      </button>

      {open ? (
        <div
          id={menuId}
          role="menu"
          aria-label="Profile"
          className="absolute right-0 z-40 mt-2 w-56 overflow-hidden rounded-2xl border border-[var(--line-eee)] bg-[var(--bg-page)] py-1.5 shadow-[0_12px_32px_rgba(0,0,0,0.08)]"
        >
          <div className="border-b border-[var(--line-eee)] px-3.5 py-2.5">
            <p className="truncate text-[13px] font-semibold text-[var(--ink-primary)]">
              {label}
            </p>
            {email && fullName?.trim() ? (
              <p className="truncate text-xs text-[var(--grey-666)]">{email}</p>
            ) : null}
          </div>

          <Link
            href="/settings/profile"
            role="menuitem"
            className="flex items-center gap-2.5 px-3.5 py-2.5 text-[13.5px] font-medium text-[var(--ink-primary)] hover:bg-black/[0.04]"
            onClick={() => setOpen(false)}
          >
            <UserRound className="size-4 stroke-[1.75]" />
            Profile settings
          </Link>

          <form action={signOut}>
            <button
              type="submit"
              role="menuitem"
              className="flex w-full cursor-pointer items-center gap-2.5 bg-transparent px-3.5 py-2.5 text-left text-[13.5px] font-medium text-[var(--ink-primary)] hover:bg-black/[0.04]"
            >
              <LogOut className="size-4 stroke-[1.75]" />
              Logout
            </button>
          </form>
        </div>
      ) : null}
    </div>
  );
}
