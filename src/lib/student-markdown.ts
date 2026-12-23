/** Client-side repair so already-saved Idea Analyst replies render as tables. */

const PROMPT_LEAK =
  /\s*\((?:a\s+)?(?:real\s+)?multiline\s+(?:pipe|markdown)\s+tables?\)|\b(?:real|REAL)\s+multiline\s+(?:pipe|markdown)\s+tables?\b/gi;
const SEP_LINE = /^\s*(?:\|?\s*:?-{2,}:?\s*)+\|?\s*$/;
const WEEK_PLAN =
  /\bweek(?:s)?\s*\d+\b|\bweek-by-week\b|\b\d+\s*-?\s*week\b|\bweeks?\s*\d+\s*[–-]\s*\d+\b/i;

function pipeCells(line: string): string[] {
  let raw = line.trim();
  if (raw.startsWith("|")) raw = raw.slice(1);
  if (raw.endsWith("|")) raw = raw.slice(0, -1);
  return raw.split("|").map((cell) => cell.trim());
}

function looksLikeHeader(line: string): boolean {
  const stripped = line.trim();
  if ((stripped.match(/\|/g) || []).length < 2 || SEP_LINE.test(stripped)) {
    return false;
  }
  const cells = pipeCells(stripped);
  return cells.length >= 2 && cells.some(Boolean);
}

function formatRow(cells: string[], width: number): string {
  const padded = [...cells];
  while (padded.length < width) padded.push("");
  return `| ${padded.slice(0, width).map((cell) => cell.trim()).join(" | ")} |`;
}

function bodyCells(line: string): string[] | null {
  const stripped = line.trim();
  if (!stripped || /^#{1,6}\s/.test(stripped) || SEP_LINE.test(stripped)) {
    return null;
  }
  if (stripped.includes("|")) return pipeCells(stripped);
  if (stripped.includes("\t")) return stripped.split("\t").map((cell) => cell.trim());
  return [stripped];
}

function convertTsvTables(text: string): string {
  const lines = text.split("\n");
  const out: string[] = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if ((line.match(/\t/g) || []).length >= 2) {
      const block = [line];
      let j = i + 1;
      while (j < lines.length && (lines[j].match(/\t/g) || []).length >= 2) {
        block.push(lines[j]);
        j += 1;
      }
      if (block.length >= 2) {
        const rows = block.map((row) => row.split("\t"));
        const width = Math.max(...rows.map((row) => row.length));
        if (out.length && out[out.length - 1].trim()) out.push("");
        out.push(formatRow(rows[0], width));
        out.push(`| ${Array.from({ length: width }, () => "---").join(" | ")} |`);
        for (const row of rows.slice(1)) out.push(formatRow(row, width));
        i = j;
        continue;
      }
    }
    out.push(line);
    i += 1;
  }
  return out.join("\n");
}

function repairDetachedTables(text: string): string {
  const lines = text.split("\n");
  const out: string[] = [];
  let i = 0;
  let inFence = false;
  while (i < lines.length) {
    const line = lines[i];
    if (line.trimStart().startsWith("```") || line.trimStart().startsWith("~~~")) {
      inFence = !inFence;
      out.push(line);
      i += 1;
      continue;
    }
    if (inFence || !looksLikeHeader(line)) {
      out.push(line);
      i += 1;
      continue;
    }
    let j = i + 1;
    let blank = 0;
    while (j < lines.length && !lines[j].trim()) {
      blank += 1;
      j += 1;
    }
    if (j >= lines.length || !SEP_LINE.test(lines[j].trim())) {
      out.push(line);
      i += 1;
      continue;
    }
    const header = pipeCells(line);
    const width = Math.max(2, header.length);
    const sepStart = j;
    while (j < lines.length && SEP_LINE.test(lines[j].trim() || "")) j += 1;
    const sepCount = j - sepStart;
    const firstSep = lines[sepStart];
    const matchingSep =
      sepCount === 1 &&
      (firstSep.match(/\|/g) || []).length >= 2 &&
      pipeCells(firstSep).length === width;
    while (j < lines.length && !lines[j].trim()) j += 1;
    const body: string[][] = [];
    const bodyAt = j;
    while (j < lines.length && lines[j].trim()) {
      const raw = lines[j];
      if (raw.trim().startsWith("#")) break;
      let lookAhead = j + 1;
      while (lookAhead < lines.length && !lines[lookAhead].trim()) lookAhead += 1;
      if (
        looksLikeHeader(raw) &&
        lookAhead < lines.length &&
        SEP_LINE.test(lines[lookAhead].trim())
      ) {
        break;
      }
      const cells = bodyCells(raw);
      if (!cells) break;
      body.push(cells);
      j += 1;
    }
    const unpiped = body.some(
      (row, idx) => !row.length || !lines[bodyAt + idx].trim().startsWith("|"),
    );
    if (matchingSep && blank === 0 && !unpiped) {
      out.push(line);
      i += 1;
      continue;
    }
    if (out.length && out[out.length - 1].trim()) out.push("");
    out.push(formatRow(header, width));
    out.push(`| ${Array.from({ length: width }, () => "---").join(" | ")} |`);
    for (const row of body) out.push(formatRow(row, width));
    if (j < lines.length && lines[j].trim()) out.push("");
    i = j;
  }
  return out.join("\n");
}

function stripRedundantTimeline(text: string): string {
  if (!WEEK_PLAN.test(text) || !/## Requested timeline/i.test(text)) return text;
  return text.replace(
    /\n## Requested timeline\n[\s\S]*?(?=\n## |\s*$)/i,
    "\n",
  );
}

const LINK_MARK = /\u0000L(\d+)\u0000/g;

function linkifyUrlsAndDois(text: string): string {
  const saved: string[] = [];
  const stash = (chunk: string) => {
    saved.push(chunk);
    return `\u0000L${saved.length - 1}\u0000`;
  };
  let out = text.replace(/```[\s\S]*?```/g, stash);
  out = out.replace(/`[^`\n]+`/g, stash);
  out = out.replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g, (full) => stash(full));
  out = out.replace(/https?:\/\/[^\s<>[\]()|]+/gi, (url) => {
    const trimmed = url.replace(/[.,;:]+$/, "");
    return stash(`[${trimmed}](${trimmed})`) + url.slice(trimmed.length);
  });
  out = out.replace(/\b(10\.\d{4,9}\/[-._;()/:A-Z0-9]+)/gi, (doi) => {
    const clean = doi.replace(/[.,;)]+$/, "");
    return stash(`[${clean}](https://doi.org/${clean})`) + doi.slice(clean.length);
  });
  return out.replace(LINK_MARK, (_, idx) => saved[Number(idx)] || "");
}

export function formatStudentMarkdown(text: string): string {
  if (!text || !text.trim()) return text || "";
  let out = text.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  out = out.replace(PROMPT_LEAK, "");
  out = convertTsvTables(out);
  out = repairDetachedTables(out);
  out = stripRedundantTimeline(out);
  out = linkifyUrlsAndDois(out);
  out = out.replace(/\n{3,}/g, "\n\n");
  return out.trim() + (text.endsWith("\n") ? "\n" : "");
}
