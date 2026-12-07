type LogoMarkProps = {
  size?: number
  className?: string
  variant?: 'sidebar' | 'hero'
}

/**
 * ResearchFlow brand mark — SVG reconstruction of the mockup’s
 * four-segment geometric logo (diagonal negative-space gap).
 */
export function LogoMark({ size = 28, className }: LogoMarkProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 40 40"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden
    >
      {/* Top-left rounded block */}
      <path
        fill="currentColor"
        d="M3.5 10.2C3.5 6.02 6.9 2.6 11.1 2.6h9.2c1.05 0 1.9.85 1.9 1.9v2.6c0 1.05-.85 1.9-1.9 1.9h-6.6c-.72 0-1.3.58-1.3 1.3v10.4c0 1.05-.85 1.9-1.9 1.9H5.4c-1.05 0-1.9-.85-1.9-1.9V10.2z"
      />
      {/* Top-right petal */}
      <path
        fill="currentColor"
        d="M27.2 2.6h2.7c4.2 0 7.6 3.42 7.6 7.6v1.8c0 1.05-.85 1.9-1.9 1.9h-5.5c-1.05 0-1.9-.85-1.9-1.9V4.5c0-1.05.85-1.9 1.9-1.9z"
      />
      {/* Bottom-left petal */}
      <path
        fill="currentColor"
        d="M5.4 25.8h5.5c1.05 0 1.9.85 1.9 1.9v5.1c0 4.18-3.4 7.6-7.6 7.6H4.5c-1.05 0-1.9-.85-1.9-1.9v-8.9c0-1.05.85-1.9 1.9-1.9h.9z"
      />
      {/* Bottom-right rounded block */}
      <path
        fill="currentColor"
        d="M18.8 23.8h6.6c.72 0 1.3-.58 1.3-1.3V12.1c0-1.05.85-1.9 1.9-1.9h6.5c1.05 0 1.9.85 1.9 1.9v13.7c0 4.18-3.4 7.6-7.6 7.6h-9.2c-1.05 0-1.9-.85-1.9-1.9v-5.8c0-1.05.85-1.9 1.9-1.9z"
      />
    </svg>
  )
}
