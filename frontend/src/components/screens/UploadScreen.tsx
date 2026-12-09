import { useState } from "react";
import { Dropzone } from "../Dropzone";
import { ScreenHeader } from "../ScreenHeader";
import { MarginFacts, MarginLabel, MarginNote, ScreenPanel } from "../ScreenPanel";
import { SplitSlider } from "../SplitSlider";
import { useDataset, type DataProfileResponse } from "../../hooks/useDataset";

const NO_TARGET = "__none__";

interface UploadScreenProps {
  profile: DataProfileResponse | null;
  onProfile: (profile: DataProfileResponse) => void;
  testSize: number;
  onTestSizeChange: (testSize: number) => void;
}

/**
 * Screen 1 -- two columns, no scroll (CLAUDE.md's layout rule): the
 * dropzone/loaded-dataset config on the left, sample datasets as a compact
 * list on the right. Neither column grows past the shell's one screen
 * height, so nothing here needs its own scroll region.
 */
export function UploadScreen({
  profile,
  onProfile,
  testSize,
  onTestSizeChange,
}: UploadScreenProps) {
  const {
    samples,
    samplesError,
    loading,
    error,
    upload,
    loadSample,
  } = useDataset();

  // Kept so changing the target column can re-ingest the same file.
  const [file, setFile] = useState<File | null>(null);

  const handleFile = async (nextFile: File) => {
    setFile(nextFile);

    const result = await upload(nextFile, null, true);

    if (result) {
      onProfile(result);
    }
  };

  const handleTargetChange = async (value: string) => {
    if (!file) return;

    const result =
      value === NO_TARGET
        ? await upload(file, null, false)
        : await upload(file, value, true);

    if (result) {
      onProfile(result);
    }
  };

  const handleSample = async (sampleId: string) => {
    setFile(null);

    const result = await loadSample(sampleId);

    if (result) {
      onProfile(result);
    }
  };

  return (
    <ScreenPanel
      margin={
        profile ? (
          <div>
            <MarginLabel>Dataset</MarginLabel>
            <MarginFacts
              stacked
              rows={[
                ["Rows", profile.n_rows.toLocaleString()],
                ["Columns", profile.n_columns.toString()],
                ["Type", profile.data_type],
              ]}
            />
          </div>
        ) : (
          <MarginNote>Load a CSV or pick a sample. The dataset's rows, columns and type appear here.</MarginNote>
        )
      }
    >
      <ScreenHeader title="Upload" />

      <div className="grid min-h-0 flex-1 grid-cols-2 gap-12">
        <div className="flex min-h-0 flex-col gap-5">
          <div className={profile ? "h-[230px] shrink-0" : "min-h-0 flex-1"}>
            <Dropzone onFile={handleFile} loading={loading} fileName={file?.name} fill />
          </div>

          {error && (
            <div role="alert" className="shrink-0 border border-rule border-l-4 border-l-accent bg-surface-alt px-5 py-3 text-[24px]">
              <p className="m-0 font-medium">Upload failed</p>
              <p className="m-0 text-muted">{error.message}</p>
            </div>
          )}

          {profile && (
            <div className="flex min-h-0 flex-col gap-4">
              {file && (
                <div>
                  <label className="text-[24px] text-muted" htmlFor="target-column">
                    Target column
                  </label>
                  <select
                    id="target-column"
                    className="mt-1 w-full cursor-pointer rounded-none border-2 border-ink bg-ground px-3 py-2 text-[28px]"
                    value={profile.target_column ?? NO_TARGET}
                    disabled={loading}
                    onChange={(e) => handleTargetChange(e.target.value)}
                  >
                    {profile.columns.map((column) => (
                      <option
                        key={column.name}
                        value={column.name}
                        // An ID or a date can't be predicted, so it can't be the target.
                        disabled={column.role === "id" || column.role === "date"}
                      >
                        {column.name}
                        {column.role === "id" ? " (ID, can't be the target)" : ""}
                        {column.role === "date" ? " (date, can't be the target)" : ""}
                      </option>
                    ))}
                    <option value={NO_TARGET}>No target (clustering)</option>
                  </select>
                </div>
              )}
              <SplitSlider testSize={testSize} onChange={onTestSizeChange} disabled={loading} />
            </div>
          )}
        </div>

        <div className="flex min-h-0 flex-col gap-2">
          <div className="font-mono text-[24px] text-muted">Sample datasets</div>
          {samplesError ? (
            <p role="alert" className="m-0 text-[28px] text-ink">
              {samplesError.message}
            </p>
          ) : (
          <div className="flex min-h-0 flex-1 flex-col overflow-y-auto border border-rule">
            {(samples ?? []).map((sample) => (
              <button
                key={sample.id}
                type="button"
                onClick={() => handleSample(sample.id)}
                disabled={loading}
                className="w-full shrink-0 border-b border-rule px-5 py-2 text-left last:border-b-0 hover:bg-surface-alt disabled:opacity-50"
              >
                <div className="flex items-baseline justify-between gap-4">
                  <span className="text-[28px] font-semibold">
                    {sample.name} <span className="font-mono text-[24px] font-normal text-muted">{sample.data_type}</span>
                  </span>
                  <span className="shrink-0 font-mono text-[24px] text-muted">
                    {sample.n_rows} × {sample.n_columns}
                  </span>
                </div>
                <p className="m-0 text-[24px] leading-snug text-muted">{sample.description}</p>
              </button>
            ))}
          </div>
          )}
        </div>
      </div>
    </ScreenPanel>
  );
}
