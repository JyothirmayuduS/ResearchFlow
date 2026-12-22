import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { describe, it } from "node:test";

const source = readFileSync(new URL("./actions/idea.ts", import.meta.url), "utf8");
const start = source.indexOf("export async function sendIdeaChatMessage");
const end = source.indexOf("export async function beginIdeaAnalystChat");
const action = source.slice(start, end);

describe("idea chat persistence gate", () => {
  it("saves the assistant reply only after a normal chat completion", () => {
    const runAt = action.indexOf("await runChat(");
    const saveAt = action.indexOf('insertChatTurn(\n      supabase,\n      projectId,\n      user.id,\n      "assistant"');
    const catchAt = action.indexOf("} catch (err)");
    assert.ok(runAt > 0);
    assert.ok(saveAt > runAt);
    assert.ok(catchAt > saveAt);
  });

  it("does not save an assistant reply after client cancellation or timeout", () => {
    const catchAt = action.indexOf("} catch (err)");
    const catchBody = action.slice(catchAt);
    assert.match(catchBody, /idea_chat_failed/);
    assert.doesNotMatch(catchBody, /insertChatTurn/);
    assert.doesNotMatch(catchBody, /ai_runs/);
  });
});
