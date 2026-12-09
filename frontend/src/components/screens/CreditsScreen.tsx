import { CREDITS, keepInitialsTogether } from "../../data/credits";
import { Logo } from "../Logo";

/** Credits page (mockups/01-credits.html): reached only from Start, with a
 * Back link in the header row. Not a step, so no step bar. */
export function CreditsScreen({ onBack }: { onBack: () => void }) {
  return (
    <div className="flex h-[1080px] w-[1920px] flex-col gap-9 bg-ground px-24 pt-16 pb-14 text-ink">
      <div className="flex items-end justify-between">
        <div>
          <button type="button" onClick={onBack} className="mb-3 text-[28px] text-ink">
            ← Back to Ensemble
          </button>
          <h1 className="m-0 font-serif text-[72px] leading-none font-semibold">Credits</h1>
          <p className="mt-3 font-serif text-[36px] text-muted">
            Ensemble was built with guidance from{" "}
            <span className="font-semibold text-ink">Dr. Gopal Krishna Sharma</span>, by:
          </p>
        </div>
        <div className="flex flex-col items-end gap-1.5">
          <Logo height={100} />
          <div className="font-mono text-[24px] text-muted">Machine Learning · UM25MB653CA2</div>
        </div>
      </div>

      <div className="grid flex-1 grid-cols-4 content-start gap-x-10 gap-y-4">
        {CREDITS.map((c) => (
          <div key={c.group} data-testid="credit-card" className="border-t-[3px] border-t-ink px-1 pt-3">
            <div className="font-mono text-[24px] text-accent">Group {c.group}</div>
            <div className="mt-0.5 font-serif text-[26px] leading-[1.15] font-medium">{c.built}</div>
            <div className="mt-1 text-[24px] leading-[1.25] text-muted">{c.members.map(keepInitialsTogether).join(", ")}</div>
          </div>
        ))}
      </div>
    </div>
  );
}
