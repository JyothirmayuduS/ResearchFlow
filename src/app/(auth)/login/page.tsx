import Link from "next/link";
import { AuthForm } from "@/components/auth-form";
import { signIn } from "@/lib/actions/auth";

export default async function LoginPage({
  searchParams,
}: {
  searchParams: Promise<{ next?: string; error?: string }>;
}) {
  const params = await searchParams;

  return (
    <AuthForm
      title="Welcome back"
      subtitle="Sign in to continue your research."
      action={signIn}
      submitLabel="Log in"
      showOAuth
      oauthNext={params.next || "/home"}
      hiddenFields={{ next: params.next || "/home" }}
      fields={[
        {
          name: "email",
          label: "Email",
          type: "email",
          placeholder: "you@university.edu",
          required: true,
          autoComplete: "email",
        },
        {
          name: "password",
          label: "Password",
          type: "password",
          required: true,
          autoComplete: "current-password",
        },
      ]}
      footer={
        <>
          <Link href="/forgot-password" className="font-medium text-neutral-950 underline-offset-2 hover:underline">
            Forgot password?
          </Link>
          <span className="mx-2 text-neutral-300">·</span>
          <Link href="/signup" className="font-medium text-neutral-950 underline-offset-2 hover:underline">
            Create account
          </Link>
          {params.error ? (
            <p className="mt-3 text-red-600">Authentication failed. Try again.</p>
          ) : null}
        </>
      }
    />
  );
}
