interface LogoProps {
  // Rendered height in px: 76 in the step-screen header, 150 on Start,
  // 100 on Credits (DESIGN.md SS6).
  height: number;
  className?: string;
}

/**
 * The PES University horizontal lockup, exactly as supplied. It is never
 * recoloured, cropped or redrawn; `mix-blend-mode: multiply` only drops the
 * JPG's white background into the paper colour. The one place blue is
 * allowed (DESIGN.md SS4). The older stacked logo.png stays in the repo,
 * unused.
 */
export function Logo({ height, className = "" }: LogoProps) {
  return (
    <img
      src="/assets/pes-logo-horizontal.jpg"
      alt="PES University"
      style={{ height, width: Math.round(height * 2), mixBlendMode: "multiply" }}
      className={`shrink-0 object-contain object-left ${className}`}
    />
  );
}
