export function JuiceLogoIcon({ size = 22 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden>
      <polygon points="3,3 17,3 21,7 21,21 7,21 3,17" fill="#080808" />
      <path
        d="M8 15h4v-3h4V9"
        fill="none"
        stroke="#ffffff"
        strokeWidth="2"
        strokeLinecap="square"
      />
    </svg>
  );
}