import Link from "next/link";
import { AuthForm } from "@/components/auth-form";
import { signUp } from "@/lib/actions/auth";

export default function SignupPage() {
  return (
    <AuthForm
      title="Create your account"
      subtitle="Start as a student. Faculty is a role on your profile — no separate dashboard yet."
      action={signUp}
      submitLabel="Sign up"
      showOAuth
      fields={[
        {
          name: "full_name",
          label: "Full name",
          placeholder: "Your name",
          required: true,
          autoComplete: "name",
        },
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
          autoComplete: "new-password",
        },
      ]}
      footer={
        <>
          Already have an account?{" "}
          <Link href="/login" className="font-medium text-neutral-950 underline-offset-2 hover:underline">
            Log in
          </Link>
        </>
      }
    />
  );
}
