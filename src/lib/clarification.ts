import type { ClarificationItem } from "@/lib/types";

export function isClarificationAnswered(item: ClarificationItem): boolean {
  return Boolean(String(item.answer || "").trim());
}

/** Skipped items are marked answered with an empty answer. */
export function isClarificationSkipped(item: ClarificationItem): boolean {
  return Boolean(item.answered_at) && !isClarificationAnswered(item);
}

export function isClarificationPending(item: ClarificationItem): boolean {
  return !isClarificationAnswered(item) && !isClarificationSkipped(item);
}

/** Prefer the latest coaching round (by idea_run / created_at), not older history. */
export function getLatestClarificationRunId(
  items: ClarificationItem[],
): string | null {
  let latest: ClarificationItem | undefined;
  for (const item of items) {
    if (!latest) {
      latest = item;
      continue;
    }
    const a = item.created_at || "";
    const b = latest.created_at || "";
    if (a > b) latest = item;
  }
  return latest?.idea_run_id ?? null;
}

export function getActiveRoundItems(
  items: ClarificationItem[],
): ClarificationItem[] {
  const runId = getLatestClarificationRunId(items);
  if (!runId) {
    // Fallback: treat trailing pending cluster as active round
    return items.filter(isClarificationPending);
  }
  return items.filter((i) => i.idea_run_id === runId);
}

export function getActiveClarificationItem(
  items: ClarificationItem[],
): ClarificationItem | undefined {
  return getActiveRoundItems(items).find(isClarificationPending);
}

export function clarificationNeedsAttention(item: ClarificationItem): boolean {
  return item.required && isClarificationPending(item);
}

/** Progressive reveal for the active round; earlier rounds stay fully visible. */
export function getVisibleClarificationItems(
  items: ClarificationItem[],
): ClarificationItem[] {
  const active = getActiveClarificationItem(items);
  if (!active) return items;
  const activeIndex = items.findIndex((item) => item.id === active.id);
  if (activeIndex < 0) return items;
  return items.slice(0, activeIndex + 1);
}