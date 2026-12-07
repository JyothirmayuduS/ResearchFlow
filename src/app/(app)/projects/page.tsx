import Link from "next/link";
import { Plus } from "lucide-react";
import { listProjects } from "@/lib/data";
import { Badge } from "@/components/ui/badge";

export default async function ProjectsPage({
  searchParams,
}: {
  searchParams: Promise<{ q?: string; archived?: string }>;
}) {
  const params = await searchParams;
  const includeArchived = params.archived === "1";
  const projects = await listProjects({
    q: params.q,
    includeArchived,
  });

  return (
    <div className="mx-auto w-full max-w-4xl px-6 py-8">
      <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">My Projects</h1>
          <p className="mt-1 text-sm text-neutral-600">
            Create, reopen, and manage your research workspaces.
          </p>
        </div>
        <Link
          href="/projects/new"
          className="inline-flex items-center gap-2 rounded-full bg-neutral-950 px-4 py-2.5 text-sm font-semibold text-white hover:bg-neutral-800"
        >
          <Plus className="size-4" />
          New project
        </Link>
      </div>

      <form className="mb-6 flex flex-wrap gap-3">
        <input
          name="q"
          defaultValue={params.q || ""}
          placeholder="Search projects…"
          className="h-10 min-w-[220px] flex-1 rounded-full border border-neutral-200 bg-white px-4 text-sm outline-none focus:ring-2 focus:ring-neutral-300"
        />
        <label className="flex items-center gap-2 text-sm text-neutral-600">
          <input
            type="checkbox"
            name="archived"
            value="1"
            defaultChecked={includeArchived}
            className="size-4 rounded border-neutral-300"
          />
          Include archived
        </label>
        <button
          type="submit"
          className="rounded-full border border-neutral-300 bg-white px-4 py-2 text-sm font-medium hover:bg-neutral-50"
        >
          Search
        </button>
      </form>

      {projects.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-neutral-300 px-6 py-16 text-center">
          <p className="text-sm text-neutral-600">No projects found.</p>
          <Link
            href="/projects/new"
            className="mt-4 inline-block text-sm font-semibold underline-offset-2 hover:underline"
          >
            Create your first project
          </Link>
        </div>
      ) : (
        <ul className="space-y-3">
          {projects.map((p) => (
            <li key={p.id}>
              <Link
                href={`/projects/${p.id}`}
                className="block rounded-2xl border border-neutral-200 bg-white px-5 py-4 transition-colors hover:border-neutral-300 hover:bg-neutral-50"
              >
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <h2 className="font-semibold tracking-tight">{p.title}</h2>
                    {p.description ? (
                      <p className="mt-1 line-clamp-2 text-sm text-neutral-600">
                        {p.description}
                      </p>
                    ) : null}
                    <div className="mt-2 flex flex-wrap gap-2 text-xs text-neutral-500">
                      {p.domain ? <span>{p.domain}</span> : null}
                      {p.project_type ? <span>· {p.project_type}</span> : null}
                      <span>
                        · Updated {new Date(p.updated_at).toLocaleDateString()}
                      </span>
                    </div>
                  </div>
                  <Badge className="capitalize">{p.status}</Badge>
                </div>
              </Link>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
