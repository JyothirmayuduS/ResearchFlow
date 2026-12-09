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

export function getActiveClarificationItem(
  items: ClarificationItem[],
): ClarificationItem | undefined {
  return items.find(isClarificationPending);
}

export function clarificationNeedsAttention(item: ClarificationItem): boolean {
  return item.required && isClarificationPending(item);
}