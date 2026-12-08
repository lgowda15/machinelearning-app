import { createRoot } from "react-dom/client";
import { flushSync } from "react-dom";
import type { ReactElement } from "react";
import { resolveCssVars } from "./resolveCssVars";

export interface CapturedSvg {
  element: SVGSVGElement;
  width: number;
  height: number;
  /** Unmounts the chart and removes its container. Call once svg2pdf is done. */
  release: () => void;
}

/**
 * Renders a chart component off-screen at fixed pixel dimensions and
 * returns its rendered `<svg>` with every `var(--color-*)` already resolved
 * to a literal value. `flushSync` guarantees the DOM is fully painted
 * before the `<svg>` is read -- a plain `root.render()` doesn't.
 *
 * The container stays in the document until the caller calls `release()`.
 * svg2pdf.js reads computed styles and geometry from the live element; a
 * detached `<svg>` gives it nothing, and every chart came out blank in the PDF.
 */
export function captureChartSvg(element: ReactElement, width: number, height: number): CapturedSvg {
  const container = document.createElement("div");
  container.style.position = "fixed";
  container.style.left = "-10000px";
  container.style.top = "0";
  container.style.width = `${width}px`;
  container.style.height = `${height}px`;
  document.body.appendChild(container);

  const root = createRoot(container);

  const release = () => {
    root.unmount();
    container.remove();
  };

  try {
    flushSync(() => {
      root.render(element);
    });

    const svg = chartSurface(container);
    if (!svg) {
      throw new Error("captureChartSvg: the chart element did not render an <svg>");
    }
    if (!hasDrawing(svg)) {
      throw new Error("captureChartSvg: the chart rendered an empty <svg>");
    }

    resolveCssVars(svg);

    return {
      element: svg,
      width: Number(svg.getAttribute("width")) || width,
      height: Number(svg.getAttribute("height")) || height,
      release,
    };
  } catch (err) {
    release();
    throw err;
  }
}

/** The chart's own <svg>. A Recharts legend is HTML holding small icon <svg>s
 * that can come first in the document, so take the largest top-level one. */
function chartSurface(container: Element): SVGSVGElement | null {
  const area = (s: SVGSVGElement) => (Number(s.getAttribute("width")) || 0) * (Number(s.getAttribute("height")) || 0);
  const topLevel = Array.from(container.querySelectorAll("svg")).filter((s) => !s.parentElement?.closest("svg"));
  return topLevel.sort((a, b) => area(b) - area(a))[0] ?? null;
}

/** Marks and text a chart draws; an `<svg>` holding only `<defs>`/`<g>` is blank. */
const DRAWING = "path, rect, circle, line, polygon, polyline, ellipse, text";

export function hasDrawing(svg: Element): boolean {
  // A <clipPath><rect> is plumbing, not a mark: Recharts emits one even for a
  // chart with no data.
  return Array.from(svg.querySelectorAll(DRAWING)).some((el) => !el.closest("defs, clipPath"));
}
