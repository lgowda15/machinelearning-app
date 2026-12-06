import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./index.css";
import App from "./App";
import { Stage } from "./components/Stage";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <Stage>
      <App />
    </Stage>
  </StrictMode>,
);
