import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { formatStudentMarkdown } from "./student-markdown.ts";

describe("formatStudentMarkdown", () => {
  it("repairs production tomato smashed separators without dropping cells", () => {
    const raw = [
      "| Dataset Name | Portal URL | What it is good for | What it lacks |",
      "|--- |",
      "| --- |",
      "| --- |",
      "| --- |",
      "| PlantVillage (Tomato subset) | https://www.kaggle.com/datasets | Lab baseline | Solid backgrounds |",
      "| PlantCity / Field Tomato Sets | https://www.kaggle.com/datasets | Farm clutter | Regional gaps |",
      "",
      "| Week | Milestone | Must finish first | What can slip |",
      "|--- |",
      "| --- |",
      "| Weeks 1–2 | Dataset acquisition | Download PlantVillage | Extra CLAHE |",
      "",
      "## Requested timeline",
      "Plan the work across 12 weeks.",
      "- First: lock the question.",
    ].join("\n");
    const repaired = formatStudentMarkdown(raw);
    assert.match(
      repaired,
      /\| PlantVillage \(Tomato subset\) \| \[https:\/\/www\.kaggle\.com\/datasets\]\(https:\/\/www\.kaggle\.com\/datasets\) \| Lab baseline \|/,
    );
    assert.match(
      repaired,
      /\| Weeks 1–2 \| Dataset acquisition \| Download PlantVillage \| Extra CLAHE \|/,
    );
    assert.equal(repaired.includes("## Requested timeline"), false);
    assert.equal(formatStudentMarkdown(repaired), repaired);
  });

  it("converts tab-separated comparison blocks into pipe tables", () => {
    const repaired = formatStudentMarkdown(
      "Method\tStrengths\tFit\nSimple CNN\tFast\tYes\nMobileNetV2\tPhone-ready\tBest\n",
    );
    assert.match(repaired, /\| Method \| Strengths \| Fit \|/);
    assert.match(repaired, /\| MobileNetV2 \| Phone-ready \| Best \|/);
  });

  it("turns bare URLs and DOIs into markdown links", () => {
    const repaired = formatStudentMarkdown(
      "See 10.1109/tbcas.2021.3122017 and https://www.kaggle.com/datasets\n",
    );
    assert.match(
      repaired,
      /\[10\.1109\/tbcas\.2021\.3122017\]\(https:\/\/doi\.org\/10\.1109\/tbcas\.2021\.3122017\)/,
    );
    assert.match(
      repaired,
      /\[https:\/\/www\.kaggle\.com\/datasets\]\(https:\/\/www\.kaggle\.com\/datasets\)/,
    );
    assert.equal(formatStudentMarkdown(repaired), repaired);
  });
});
