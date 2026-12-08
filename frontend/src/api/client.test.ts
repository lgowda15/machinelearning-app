import { afterEach, describe, expect, it, vi } from "vitest";
import { reachableFetch } from "./client";
import { UNREACHABLE_MESSAGE } from "./unreachable";

const request = () => new Request("http://localhost/api/data/samples");

afterEach(() => vi.unstubAllGlobals());

async function messageOf(response: Response) {
  return ((await response.json()) as { message: string }).message;
}

describe("reachableFetch", () => {
  it("turns a refused connection into a plain 'can't reach the server' result instead of throwing", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    const response = await reachableFetch(request());
    expect(response.status).toBe(503);
    expect(await messageOf(response)).toBe(UNREACHABLE_MESSAGE);
  });

  it("does not throw when a request is aborted", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new DOMException("signal is aborted without reason", "AbortError")));
    await expect(reachableFetch(request())).resolves.toBeInstanceOf(Response);
  });

  it("treats the dev proxy's empty 500 as the backend being down", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("", { status: 500 })));
    expect(await messageOf(await reachableFetch(request()))).toBe(UNREACHABLE_MESSAGE);
  });

  it("treats a gateway error as the backend being down", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("Bad Gateway", { status: 502 })));
    expect(await messageOf(await reachableFetch(request()))).toBe(UNREACHABLE_MESSAGE);
  });

  it("passes a real backend error through untouched", async () => {
    const body = JSON.stringify({ code: "not_found", message: "No such dataset.", details: null });
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(body, { status: 404 })));
    const response = await reachableFetch(request());
    expect(response.status).toBe(404);
    expect(await messageOf(response)).toBe("No such dataset.");
  });
});
