import { cn } from "@/lib/utils";

export function IntegrityCallout({
  children,
  className,
}: {
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <p
      className={cn(
        "border-l-[3px] border-[var(--accent-ai)] bg-[var(--bg-fcfcfc)] py-2.5 pl-4 pr-3 text-[13px] leading-relaxed text-[var(--grey-666)]",
        className,
      )}
    >
      {children}
    </p>
  );
}