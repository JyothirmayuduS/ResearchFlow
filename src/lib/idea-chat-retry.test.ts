import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { planIdeaChatRetry } from "./idea-chat-retry.ts";

describe("planIdeaChatRetry", () => {
  it("inserts the first user turn and calls the model", () => {
    assert.deepEqual(planIdeaChatRetry([], "What should I measure?"), {
      insertUserTurn: true,
      callModel: true,
      skipReason: "",
    });
  });

  it("reuses an unanswered user turn instead of inserting a duplicate", () => {
    assert.deepEqual(
      planIdeaChatRetry(
        [{ role: "user", content: "What should I measure?" }],
        "What should I measure?",
      ),
      {
        insertUserTurn: false,
        callModel: true,
        skipReason: "",
      },
    );
  });

  it("does not create a second assistant reply when the same turn is retried", () => {
    assert.deepEqual(
      planIdeaChatRetry(
        [
          { role: "user", content: "What should I measure?" },
          { role: "assistant", content: "Measure turbidity and calibration drift." },
        ],
        "What should I measure?",
      ),
      {
        insertUserTurn: false,
        callModel: false,
        skipReason: "already_answered",
      },
    );
  });

  it("allows a new follow-up question after an assistant reply", () => {
    assert.deepEqual(
      planIdeaChatRetry(
        [
          { role: "user", content: "What should I measure?" },
          { role: "assistant", content: "Measure turbidity and calibration drift." },
        ],
        "Which papers should I read?",
      ),
      {
        insertUserTurn: true,
        callModel: true,
        skipReason: "",
      },
    );
  });
});
