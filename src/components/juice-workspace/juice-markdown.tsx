"use client";

import type { ReactNode } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { formatStudentMarkdown } from "@/lib/student-markdown";

export function JuiceMarkdown({ children }: { children: string }) {
  return (
    <div className="gpt-prose gpt-md">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          table: ({ children }: { children?: ReactNode }) => (
            <div className="gpt-md-table-wrap">
              <table>{children}</table>
            </div>
          ),
          a: ({
            href,
            children,
          }: {
            href?: string;
            children?: ReactNode;
          }) => {
            const safe = href && /^(https?:|mailto:)/i.test(href) ? href : "";
            if (!safe) return <span>{children}</span>;
            return (
              <a href={safe} target="_blank" rel="noreferrer noopener">
                {children}
              </a>
            );
          },
        }}
      >
        {formatStudentMarkdown(children)}
      </ReactMarkdown>
    </div>
  );
}
