import { ResearchMathContractSchema, ResearchMathResultSchema, type ResearchMathContract, type ResearchMathResult } from "@/lib/research-math-contracts";

type MathRequestOptions = {
  base: string;
  token: string;
  timeoutMs: number;
  fetchImpl?: typeof fetch;
};

/** Server-side only: the dedicated route cannot fall back to chat or a model. */
export async function requestResearchMath(
  contract: ResearchMathContract,
  options: MathRequestOptions,
): Promise<ResearchMathResult> {
  const parsed = ResearchMathContractSchema.safeParse(contract);
  if (!parsed.success) throw new Error("Invalid calculation inputs.");
  if (!options.base.trim() || !options.token.trim()) throw new Error("The calculation service is not configured.");
  const body = JSON.stringify(parsed.data);
  if (new TextEncoder().encode(body).byteLength > 4096) throw new Error("Too many calculation inputs. Use fewer groups.");
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), options.timeoutMs);
  let response: Response;
  try {
    response = await (options.fetchImpl ?? fetch)(options.base.replace(/\/+$/, "") + "/v1/research-math", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: "Bearer " + options.token },
      cache: "no-store",
      redirect: "error",
      signal: controller.signal,
      body,
    });
    if (!response.ok) {
      if (response.status === 404) throw new Error("The verified calculator is not available on this backend yet.");
      if (response.status === 401 || response.status === 403) throw new Error("The calculation service could not authenticate the request.");
      throw new Error("The calculation service is unavailable. No calculation was verified.");
    }
    const json: unknown = await response.json();
    const result = ResearchMathResultSchema.safeParse(json);
    if (!result.success || result.data.operation !== parsed.data.operation) {
      throw new Error("The calculation service did not return a matching deterministic result.");
    }
    return result.data;
  } catch (err) {
    if (controller.signal.aborted) throw new Error("The calculation service timed out. No calculation was verified.");
    // Do not expose a fetch error, remote response body, token, or URL.
    if (err instanceof Error && [
      "The verified calculator is not available on this backend yet.",
      "The calculation service could not authenticate the request.",
      "The calculation service is unavailable. No calculation was verified.",
      "The calculation service did not return a matching deterministic result.",
    ].includes(err.message)) throw err;
    throw new Error("Could not reach or validate the calculation service. No calculation was verified.");
  } finally {
    clearTimeout(timeout);
  }
}
