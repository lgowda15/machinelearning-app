import createClient from "openapi-fetch";
import type { paths } from "../types/api";
import { UNREACHABLE_MESSAGE } from "./unreachable";

// Dev: proxied through Vite (vite.config.ts) so "" resolves same-origin.
// Prod: backend URL is baked in at build time (ARCHITECTURE.md §11).
const baseUrl = import.meta.env.VITE_API_BASE_URL ?? "";

function unreachableResponse(): Response {
  return new Response(JSON.stringify({ code: "server_unreachable", message: UNREACHABLE_MESSAGE, details: null }), {
    status: 503,
    headers: { "Content-Type": "application/json" },
  });
}

/**
 * fetch that never throws on a dead backend. `openapi-fetch` rethrows network
 * failures (and aborted requests), which would reach the console as an
 * unhandled rejection from every call. Here they become an ordinary error
 * result, so each hook reports them through its own `error` state.
 *
 * The dev proxy answers 500 with an empty body when the backend refuses the
 * connection; a real backend error always carries its JSON body.
 */
export async function reachableFetch(request: Request): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(request);
  } catch {
    return unreachableResponse();
  }
  if ([502, 503, 504].includes(response.status)) return unreachableResponse();
  if (response.status === 500 && (await response.clone().text()).trim() === "") return unreachableResponse();
  return response;
}

export const apiClient = createClient<paths>({ baseUrl, fetch: reachableFetch });
