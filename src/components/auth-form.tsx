"use client";

import { useActionState } from "react";
import Link from "next/link";
import { LogoMark } from "@/components/logo-mark";
import { OAuthButtons } from "@/components/oauth-buttons";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import type { AuthState } from "@/lib/actions/auth";

type Field = {
  name: string;
  label: string;
  type?: string;
  placeholder?: string;
  required?: boolean;
  autoComplete?: string;
};

export function AuthForm({
  title,
  subtitle,
  action,
  fields,
  submitLabel,
  footer,
  hiddenFields,
  showOAuth = false,
  oauthNext = "/home",
}: {
  title: string;
  subtitle?: string;
  action: (prev: AuthState, formData: FormData) => Promise<AuthState>;
  fields: Field[];
  submitLabel: string;
  footer?: React.ReactNode;
  hiddenFields?: Record<string, string>;
  showOAuth?: boolean;
  oauthNext?: string;
}) {
  const [state, formAction, pending] = useActionState(action, {} as AuthState);

  return (
    <div className="mx-auto w-full max-w-md">
      <div className="mb-8 flex flex-col items-center text-center">
        <Link href="/" className="mb-4 flex items-center gap-2">
          <LogoMark size={32} />
          <span className="text-lg font-bold tracking-tight">ResearchFlow</span>
        </Link>
        <h1 className="text-2xl font-bold tracking-tight">{title}</h1>
        {subtitle ? (
          <p className="mt-2 text-sm text-neutral-600">{subtitle}</p>
        ) : null}
      </div>

      <div className="space-y-4 rounded-2xl border border-neutral-200 bg-white p-6 shadow-sm">
        <form action={formAction} className="space-y-4">
          {hiddenFields
            ? Object.entries(hiddenFields).map(([name, value]) => (
                <input key={name} type="hidden" name={name} value={value} />
              ))
            : null}

          {fields.map((field) => (
            <div key={field.name} className="space-y-2">
              <Label htmlFor={field.name}>{field.label}</Label>
              <Input
                id={field.name}
                name={field.name}
                type={field.type || "text"}
                placeholder={field.placeholder}
                required={field.required}
                autoComplete={field.autoComplete}
              />
            </div>
          ))}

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

          <Button type="submit" className="w-full" disabled={pending}>
            {pending ? "Please wait…" : submitLabel}
          </Button>
        </form>

        {showOAuth ? <OAuthButtons next={oauthNext} /> : null}
      </div>

      {footer ? (
        <div className="mt-6 text-center text-sm text-neutral-600">{footer}</div>
      ) : null}
    </div>
  );
}
