import { UNREACHABLE_MESSAGE } from "../../api/unreachable";
import { Logo } from "../Logo";

interface StartScreenProps {
  onBegin: () => void;
  onCredits: () => void;
  /** /api could not be reached. */
  serverDown?: boolean;
}

const CONTENTS: [string, string, string][] = [
  ["S1", "Upload", "Load a CSV or a sample dataset"],
  ["S2", "Explore", "See every column's distribution"],
  ["S2b", "Reduce", "Optional: PCA for wide datasets"],
  ["S3", "Model", "Choose from 23 models"],
  ["S4", "Train", "Train them on the same split"],
  ["S5", "Results", "Metrics and charts per model"],
  ["S6", "Predict", "Score new rows"],
  ["S7", "Compare", "Put the models side by side"],
];

/** Title page (mockups/00-home.html): no step bar, no action bar. */
export function StartScreen({ onBegin, onCredits, serverDown = false }: StartScreenProps) {
  return (
    <section className="grid h-[1080px] w-[1920px] grid-cols-[minmax(0,1fr)_760px] gap-24 bg-ground px-24 pt-24 pb-20 text-ink">
      <div className="flex flex-col gap-7">
        <Logo height={150} />
        <div className="font-mono text-[24px] text-muted">Machine Learning Research Project (UM25MB653CA2)</div>
        <h1 className="mt-6 mb-0 font-serif text-[168px] leading-none font-semibold">Ensemble</h1>
        <p className="m-0 font-serif text-[48px] leading-[1.2]">Twelve student-built models, one workflow.</p>
        <p className="m-0 max-w-[820px] text-[30px] leading-[1.45] text-muted">
          Upload a dataset, explore it, train any compatible model, and compare the results side by side.
        </p>
        {serverDown && (
          <p role="alert" className="mt-auto mb-0 text-[28px] text-ink">
            {UNREACHABLE_MESSAGE}
          </p>
        )}
        <div className={`flex items-center gap-10 ${serverDown ? "" : "mt-auto"}`}>
          <button type="button" onClick={onBegin} className="btn-primary">
            Start →
          </button>
          <button type="button" onClick={onCredits} className="text-[28px] text-ink">
            Credits
          </button>
        </div>
      </div>

      <div className="flex flex-col justify-center border-l border-rule pl-14">
        <div className="mb-3 font-serif text-[36px] font-semibold">Contents</div>
        {CONTENTS.map(([n, name, line]) => (
          <div
            key={n}
            className="grid grid-cols-[80px_180px_minmax(0,1fr)] items-baseline gap-3 border-t border-rule py-3 text-[26px]"
          >
            <span className="font-mono text-[24px] text-accent">{n}</span>
            <span className="font-semibold">{name}</span>
            <span className="text-muted">{line}</span>
          </div>
        ))}
      </div>
    </section>
  );
}
