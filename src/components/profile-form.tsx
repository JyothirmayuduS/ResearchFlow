"use client";

import { useActionState } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { updateProfile, type AuthState } from "@/lib/actions/auth";
import { signOut } from "@/lib/actions/auth";
import type { Profile } from "@/lib/types";

export function ProfileForm({ profile }: { profile: Profile }) {
  const [state, formAction, pending] = useActionState(
    updateProfile,
    {} as AuthState,
  );

  return (
    <div className="mx-auto max-w-lg space-y-8">
      <form action={formAction} className="space-y-5 rounded-2xl border border-neutral-200 bg-white p-6">
        <div className="space-y-2">
          <Label htmlFor="email">Email</Label>
          <Input id="email" value={profile.email || ""} disabled />
        </div>
        <div className="space-y-2">
          <Label htmlFor="full_name">Full name</Label>
          <Input
            id="full_name"
            name="full_name"
            defaultValue={profile.full_name || ""}
            required
          />
        </div>
        <div className="space-y-2">
          <Label htmlFor="role">Role</Label>
          <select
            id="role"
            name="role"
            defaultValue={profile.role}
            disabled
            className="flex h-11 w-full rounded-xl border border-neutral-200 bg-white px-3.5 text-sm"
          >
            <option value="student">Student</option>
            <option value="faculty">Faculty</option>
          </select>
          <p className="text-xs text-neutral-500">
            Role cannot be self-assigned. Faculty access to projects is
            membership-based only.
          </p>
        </div>

        {state.error ? (
          <p className="rounded-xl bg-red-50 px-3 py-2 text-sm text-red-700">
            {state.error}
          </p>
        ) : null}
        {state.success ? (
          <p className="rounded-xl bg-emerald-50 px-3 py-2 text-sm text-emerald-700">
            {state.success}
          </p>
        ) : null}

        <Button type="submit" disabled={pending}>
          {pending ? "Saving…" : "Save profile"}
        </Button>
      </form>

      <form action={signOut}>
        <Button type="submit" variant="outline">
          Logout
        </Button>
      </form>
    </div>
  );
}
