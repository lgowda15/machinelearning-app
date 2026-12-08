import "@testing-library/jest-dom/vitest";

// jsdom has no SVG layout. svg2pdf.js asks every element for its bounding box
// once a chart is attached to the document, so give it a zero box.
if (!("getBBox" in SVGElement.prototype)) {
  Object.defineProperty(SVGElement.prototype, "getBBox", {
    value: () => ({ x: 0, y: 0, width: 0, height: 0 }),
  });
}
