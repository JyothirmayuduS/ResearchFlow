import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  DEFAULT_APP_TIME_ZONE,
  displayFirstName,
  greetingForHour,
  localHour,
} from "./utils.ts";

describe("greetingForHour", () => {
  it("returns Good Morning for 5–11", () => {
    assert.equal(greetingForHour(5), "Good Morning");
    assert.equal(greetingForHour(8), "Good Morning");
    assert.equal(greetingForHour(11), "Good Morning");
  });

  it("returns Good Afternoon for 12–16 (never Evening)", () => {
    assert.equal(greetingForHour(12), "Good Afternoon");
    assert.equal(greetingForHour(14), "Good Afternoon");
    assert.equal(greetingForHour(16), "Good Afternoon");
    assert.notEqual(greetingForHour(15), "Good Evening");
  });

  it("returns Good Evening for 17–4", () => {
    assert.equal(greetingForHour(17), "Good Evening");
    assert.equal(greetingForHour(20), "Good Evening");
    assert.equal(greetingForHour(0), "Good Evening");
    assert.equal(greetingForHour(4), "Good Evening");
  });
});

describe("localHour Asia/Calcutta", () => {
  it("maps a known UTC instant to IST afternoon", () => {
    // 2026-12-08T09:00:00Z = 14:30 Asia/Calcutta → afternoon band
    const utc = new Date("2026-12-08T09:00:00.000Z");
    const hour = localHour(utc, DEFAULT_APP_TIME_ZONE);
    assert.equal(hour, 14);
    assert.equal(greetingForHour(hour), "Good Afternoon");
  });

  it("maps early UTC to IST morning", () => {
    // 2026-12-08T02:30:00Z = 08:00 Asia/Calcutta
    const utc = new Date("2026-12-08T02:30:00.000Z");
    const hour = localHour(utc, DEFAULT_APP_TIME_ZONE);
    assert.equal(hour, 8);
    assert.equal(greetingForHour(hour), "Good Morning");
  });

  it("maps late UTC to IST evening", () => {
    // 2026-12-08T13:00:00Z = 18:30 Asia/Calcutta
    const utc = new Date("2026-12-08T13:00:00.000Z");
    const hour = localHour(utc, DEFAULT_APP_TIME_ZONE);
    assert.equal(hour, 18);
    assert.equal(greetingForHour(hour), "Good Evening");
  });
});

describe("displayFirstName", () => {
  it("prefers profile full name first token", () => {
    assert.equal(
      displayFirstName({ fullName: "Jyothirmayudu Srungarapati" }),
      "Jyothirmayudu",
    );
  });

  it("falls back to OAuth name metadata", () => {
    assert.equal(
      displayFirstName({
        fullName: "",
        metaName: "Suresh Kumar",
        email: "suresh@example.com",
      }),
      "Suresh",
    );
  });

  it("falls back to email local-part then Researcher", () => {
    assert.equal(
      displayFirstName({ email: "maya@researchflow.app" }),
      "maya",
    );
    assert.equal(displayFirstName({}), "Researcher");
  });
});
