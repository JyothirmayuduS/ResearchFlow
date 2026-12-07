import Link from "next/link";

export default function ProjectNotFound() {
  return (
    <div className="mx-auto max-w-lg px-6 py-20 text-center">
      <h1 className="text-xl font-bold">Project not found</h1>
      <p className="mt-2 text-sm text-neutral-600">
        It may have been deleted, or you do not have access (RLS).
      </p>
      <Link
        href="/projects"
        className="mt-6 inline-block rounded-full bg-neutral-950 px-5 py-2.5 text-sm font-semibold text-white"
      >
        Back to projects
      </Link>
    </div>
  );
}
