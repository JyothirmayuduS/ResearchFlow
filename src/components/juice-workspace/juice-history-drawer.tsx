"use client";

import { useEffect } from "react";
import Link from "next/link";

export type JuiceHistoryItem = {
  id: string;
  title: string;
  time: string;
  description: string;
  active?: boolean;
};

export function JuiceHistoryDrawer({
  open,
  onClose,
  projectId,
  items,
}: {
  open: boolean;
  onClose: () => void;
  projectId: string;
  items: JuiceHistoryItem[];
}) {
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (e.key === "Escape") onClose();
    }
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <>
      <div
        className={`drawer-backdrop${open ? " open" : ""}`}
        onClick={onClose}
        aria-hidden={!open}
      />
      <aside
        className={`drawer${open ? " open" : ""}`}
        aria-label="Version history"
        aria-hidden={!open}
      >
        <div className="drawer-header">
          <h2 className="drawer-title">Version history</h2>
          <button className="icon-btn" type="button" aria-label="Close version history" onClick={onClose}>
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round">
              <line x1="18" y1="6" x2="6" y2="18" />
              <line x1="6" y1="6" x2="18" y2="18" />
            </svg>
          </button>
        </div>
        <div className="drawer-body">
          {items.length === 0 ? (
            <p className="version-desc">No versions yet.</p>
          ) : (
            items.map((item) => (
              <div key={item.id} className={`version-item${item.active ? " active" : ""}`}>
                <div className="version-top">
                  <span>{item.title}</span>
                  <span className="version-time">{item.time}</span>
                </div>
                <p className="version-desc">{item.description}</p>
              </div>
            ))
          )}
          <Link
            href={`/projects/${projectId}/history`}
            className="btn-pill btn-outline"
            style={{ marginTop: 8, display: "inline-flex" }}
            onClick={onClose}
          >
            Open full history
          </Link>
        </div>
      </aside>
    </>
  );
}