import Link from "next/link";
import { AuthForm } from "@/components/auth-form";
import { forgotPassword } from "@/lib/actions/auth";

export default function ForgotPasswordPage() {
  return (
    <AuthForm
      title="Reset password"
      subtitle="We’ll email you a link to choose a new password."
      action={forgotPassword}
      submitLabel="Send reset link"
      fields={[
        {
          name: "email",
          label: "Email",
          type: "email",
          placeholder: "you@university.edu",
          required: true,
          autoComplete: "email",
        },
      ]}
      footer={
        <Link href="/login" className="font-medium text-neutral-950 underline-offset-2 hover:underline">
          Back to login
        </Link>
      }
    />
  );
}
