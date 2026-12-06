import { useEffect, useState, type ReactNode } from "react";

export const STAGE_WIDTH = 1920;
export const STAGE_HEIGHT = 1080;

const fitScale = () => Math.min(window.innerWidth / STAGE_WIDTH, window.innerHeight / STAGE_HEIGHT);

/**
 * Every screen is laid out on a fixed 1920x1080 stage that is scaled to fit
 * the window and centred on paper (DESIGN.md SS1). `transform: scale` keeps
 * layout sizes at their design values, so Recharts' ResponsiveContainer
 * (which reads layout size) and its tooltips (which correct for the scale)
 * behave. The stage is never smaller than the window's aspect allows, so the
 * whole of it is always visible and the page never scrolls.
 */
export function Stage({ children }: { children: ReactNode }) {
  const [scale, setScale] = useState(fitScale);

  useEffect(() => {
    const onResize = () => setScale(fitScale());
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  return (
    <div className="fixed inset-0 overflow-hidden bg-ground">
      <div
        data-testid="stage"
        style={{
          width: STAGE_WIDTH,
          height: STAGE_HEIGHT,
          position: "absolute",
          left: "50%",
          top: "50%",
          transform: `translate(-50%, -50%) scale(${scale})`,
          transformOrigin: "center center",
        }}
      >
        {children}
      </div>
    </div>
  );
}
