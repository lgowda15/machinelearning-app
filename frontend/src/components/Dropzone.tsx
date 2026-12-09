import { useState, type DragEvent } from "react";

interface DropzoneProps {
  onFile: (file: File) => void;
  loading: boolean;
  fileName?: string;
  // Stretch to the height of its flex parent instead of the default
  // min-h-56 -- Upload screen 1's left column, a full-height drop target.
  fill?: boolean;
}

/**
 * Shared CSV upload dropzone.
 *
 * States:
 * - Idle: ready for a file
 * - Dragging: highlighted drop target
 * - Loading: upload in progress
 * - Selected: file has been accepted
 */
export function Dropzone({
  onFile,
  loading,
  fileName,
  fill = false,
}: DropzoneProps) {
  const [isDragging, setIsDragging] = useState(false);
  const inputId = "csv-upload";

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();

    if (loading) return;

    setIsDragging(false);

    const droppedFile = e.dataTransfer.files[0];

    if (droppedFile) {
      onFile(droppedFile);
    }
  };

  const hasFile = !!fileName;

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();

        if (!loading) {
          setIsDragging(true);
        }
      }}
      onDragLeave={() => setIsDragging(false)}
      onDrop={handleDrop}
      className={`
        relative
        flex
        ${fill ? "h-full" : "min-h-56"}
        flex-col
        items-center
        justify-center
        gap-3
        rounded-none
        border-2
        border-dashed
        px-6
        py-8
        text-center
        ${
          loading
            ? "cursor-not-allowed border-rule bg-surface-alt opacity-70"
            : isDragging
              ? "border-accent bg-surface-alt"
              : hasFile
                ? "border-ink bg-surface-alt"
                : "border-ink bg-surface-alt hover:border-accent"
        }
      `}
    >
      <div className="font-serif text-[56px] leading-none text-ink">
        {loading ? "…" : hasFile ? "✓" : "↑"}
      </div>

      <div>
        <label
          htmlFor={inputId}
          className={`
            text-[28px]
            font-medium
            ${loading ? "cursor-not-allowed text-muted" : "cursor-pointer text-ink hover:text-accent"}
          `}
        >
          {loading
            ? "Uploading…"
            : isDragging
              ? "Drop your CSV here"
              : hasFile
                ? fileName
                : "Drop a CSV file or click to browse"}
        </label>

        {!loading && hasFile && <p className="mt-1 text-[24px] text-muted">File selected</p>}
      </div>

      <span className="font-mono text-[24px] text-muted">CSV · 50+ rows · ≤1000 columns</span>

      <input
        id={inputId}
        type="file"
        accept=".csv"
        className="sr-only"
        disabled={loading}
        onChange={(e) => {
          const selected = e.target.files?.[0];

          if (selected) {
            onFile(selected);
          }

          // Allows selecting the same file again.
          e.target.value = "";
        }}
      />
    </div>
  );
}
