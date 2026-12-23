"use server";

import { revalidatePath } from "next/cache";
import { redirect } from "next/navigation";
import { createClient } from "@/lib/supabase/server";
import { BriefBodySchema } from "@/lib/idea-contracts";
import { isClarificationPending } from "@/lib/clarification";
import { planIdeaChatRetry } from "@/lib/idea-chat-retry";
import {
  ResearchAiError,
  runBrief,
  runChat,
  runClarify,
  runQuestions,
  wakeResearchAi,
} from "@/lib/research-ai";
import {
  loadProjectContext,
  persistReturnedContext,
  refreshProjectContext,
} from "@/lib/project-context";

export type IdeaActionState = {
  error?: string;
  success?: string;
};

/** Fire-and-forget warm-up for a cold research-ai host (Render free tier). */
export async function wakeIdeaAnalystService(): Promise<void> {
  await wakeResearchAi();
}

async function requireUser() {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) {
    redirect("/login");
  }
  return { supabase, user };
}

async function writeAudit(
  supabase: Awaited<ReturnType<typeof createClient>>,
  userId: string,
  projectId: string | null,
  action: string,
) {
  await supabase.from("audit_logs").insert({
    user_id: userId,
    project_id: projectId,
    action,
  });
}

function revalidateIdeaPaths(projectId: string) {
  revalidatePath("/home");
  revalidatePath("/projects");
  revalidatePath(`/projects/${projectId}`);
  revalidatePath(`/projects/${projectId}/idea`);
  revalidatePath(`/projects/${projectId}/brief`);
  revalidatePath(`/projects/${projectId}/questions`);
  revalidatePath(`/projects/${projectId}/history`);
}

export async function saveIdea(
  _prev: IdeaActionState,
  formData: FormData,
): Promise<IdeaActionState> {
  const projectId = String(formData.get("project_id") || "");
  const rawIdea = String(formData.get("raw_idea") || "").trim();
  const domainHint = String(formData.get("domain_hint") || "").trim();

  if (!projectId || !rawIdea) {
    return { error: "Research idea is required." };
  }

  const { supabase, user } = await requireUser();
  const { error: inputError } = await supabase.from("project_inputs").insert({
    project_id: projectId,
    source: "manual",
    raw_idea: rawIdea,
    domain_hint: domainHint || null,
    created_by: user.id,
  });

  if (inputError) {
    return { error: inputError.message };
  }

  const { error: projectError } = await supabase
    .from("research_projects")
    .update({
      description: rawIdea,
      workflow_status: "idea_draft",
      ...(domainHint ? { domain: domainHint } : {}),
    })
    .eq("id", projectId);

  if (projectError) {
    return { error: projectError.message };
  }

  await refreshProjectContext(supabase, projectId, {
    text: rawIdea,
    idea: rawIdea,
    domain: domainHint || null,
    changeNote: "Idea saved",
  });

  await writeAudit(supabase, user.id, projectId, "idea.input_saved");
  revalidateIdeaPaths(projectId);
  return { success: "Idea saved." };
}

export async function startClarification(
  _prev: IdeaActionState,
  formData: FormData,
): Promise<IdeaActionState> {
  const projectId = String(formData.get("project_id") || "");
  if (!projectId) return { error: "Missing project." };

  const { supabase, user } = await requireUser();

  const { data: project } = await supabase
    .from("research_projects")
    .select("*")
    .eq("id", projectId)
    .maybeSingle();
  if (!project) return { error: "Project not found." };

  const { data: latestInput } = await supabase
    .from("project_inputs")
    .select("*")
    .eq("project_id", projectId)
    .order("created_at", { ascending: false })
    .limit(1)
    .maybeSingle();

  const rawIdea =
    latestInput?.raw_idea ||
    project.description ||
    project.title ||
    "";
  if (!rawIdea.trim()) {
    return { error: "Save a research idea before running Idea Analyst." };
  }

  if (!latestInput) {
    await supabase.from("project_inputs").insert({
      project_id: projectId,
      source: "manual",
      raw_idea: rawIdea,
      domain_hint: project.domain,
      created_by: user.id,
    });
  }

  const requestId = `clarify-${Date.now()}`;
  const { data: ideaRun, error: runInsertError } = await supabase
    .from("idea_runs")
    .insert({
      project_id: projectId,
      phase: "clarify",
      status: "running",
      request_id: requestId,
      input_snapshot: { raw_idea: rawIdea, domain: project.domain },
      created_by: user.id,
    })
    .select("id")
    .single();

  if (runInsertError || !ideaRun) {
    return { error: runInsertError?.message || "Could not start Idea Analyst run." };
  }

  try {
    const priorContext = await loadProjectContext(supabase, projectId);
    const { result, provider, model, prompt_version, latency_ms, request_id } =
      await runClarify({
        raw_idea: rawIdea,
        domain: project.domain,
        project_title: project.title,
        prior_context: priorContext?.body ?? null,
      });
    await persistReturnedContext(supabase, projectId, result, "Clarification generated", {
      text: rawIdea,
      idea: rawIdea,
      domain: project.domain,
    });

    const { data: aiRun } = await supabase
      .from("ai_runs")
      .insert({
        project_id: projectId,
        module: "idea_analyst",
        provider,
        model,
        prompt_version,
        latency_ms,
        request_hash: request_id,
      })
      .select("id")
      .single();

    // Keep prior Q&A in the chat transcript — only close out unanswered
    // prompts from earlier turns, then append a new coaching round.
    const { data: priorPending } = await supabase
      .from("clarification_items")
      .select("id, answer, answered_at")
      .eq("project_id", projectId);
    const toClose = (priorPending || []).filter(
      (row) => !row.answered_at && !String(row.answer || "").trim(),
    );
    if (toClose.length) {
      const now = new Date().toISOString();
      await supabase
        .from("clarification_items")
        .update({ answered_at: now, answer: null })
        .in(
          "id",
          toClose.map((r) => r.id),
        );
    }

    const rows = result.output.questions.map((q) => ({
      project_id: projectId,
      idea_run_id: ideaRun.id,
      sort_order: q.sort_order,
      question: q.question,
      required: q.required,
    }));
    const { error: qError } = await supabase.from("clarification_items").insert(rows);
    if (qError) throw new Error(qError.message);

    await supabase
      .from("idea_runs")
      .update({
        status: "succeeded",
        output_snapshot: result,
        ai_run_id: aiRun?.id ?? null,
        finished_at: new Date().toISOString(),
      })
      .eq("id", ideaRun.id);

    await supabase
      .from("research_projects")
      .update({ workflow_status: "clarifying" })
      .eq("id", projectId);

    await writeAudit(supabase, user.id, projectId, "idea.clarify.generated");
    revalidateIdeaPaths(projectId);
    return { success: "Clarification questions ready." };
  } catch (err) {
    await supabase
      .from("idea_runs")
      .update({
        status: "failed",
        error: err instanceof Error ? err.message : "Clarify failed",
        finished_at: new Date().toISOString(),
      })
      .eq("id", ideaRun.id);
    return {
      error: err instanceof Error ? err.message : "Idea Analyst clarification failed.",
    };
  }
}

export async function submitClarificationAnswers(
  _prev: IdeaActionState,
  formData: FormData,
): Promise<IdeaActionState> {
  const projectId = String(formData.get("project_id") || "");
  if (!projectId) return { error: "Missing project." };

  const { supabase, user } = await requireUser();
  const { data: items } = await supabase
    .from("clarification_items")
    .select("*")
    .eq("project_id", projectId)
    .order("sort_order", { ascending: true });

  if (!items?.length) {
    return { error: "No clarification questions to answer." };
  }

  for (const item of items) {
    const answer = String(formData.get(`answer_${item.id}`) || "").trim();
    if (item.required && !answer && isClarificationPending(item)) {
      return { error: "Please answer all required clarification questions." };
    }
    const { error } = await supabase
      .from("clarification_items")
      .update({
        answer: answer || null,
        answered_at: answer ? new Date().toISOString() : null,
      })
      .eq("id", item.id);
    if (error) return { error: error.message };
  }

  const answered = items
    .map((item) => {
      const answer = String(formData.get(`answer_${item.id}`) || "").trim();
      return answer ? `${item.question}\n${answer}` : "";
    })
    .filter(Boolean)
    .join("\n");
  if (answered) {
    await refreshProjectContext(supabase, projectId, {
      text: answered,
      changeNote: "Clarification answers saved",
    });
  }

  await writeAudit(supabase, user.id, projectId, "idea.clarify.answered");
  revalidateIdeaPaths(projectId);
  return { success: "Answers saved. You can generate a research brief." };
}

async function insertChatTurn(
  supabase: Awaited<ReturnType<typeof createClient>>,
  projectId: string,
  userId: string,
  role: "user" | "assistant",
  content: string,
) {
  const requestId = `chat-${role}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
  const snapshot = { chat: true, role, content };
  await supabase.from("idea_runs").insert({
    project_id: projectId,
    phase: "clarify",
    status: "succeeded",
    request_id: requestId,
    input_snapshot: snapshot,
    output_snapshot: snapshot,
    created_by: userId,
    finished_at: new Date().toISOString(),
  });
}

/** ChatGPT-style free-form turn: show the user message, then a real assistant reply. */
export async function sendIdeaChatMessage(
  _prev: IdeaActionState,
  formData: FormData,
): Promise<IdeaActionState> {
  const projectId = String(formData.get("project_id") || "");
  const userMessage = String(
    formData.get("message") || formData.get("raw_idea") || "",
  ).trim();
  if (!projectId) return { error: "Missing project." };
  if (!userMessage) return { error: "Type a message first." };

  const { supabase, user } = await requireUser();
  const { data: project } = await supabase
    .from("research_projects")
    .select("*")
    .eq("id", projectId)
    .maybeSingle();
  if (!project) return { error: "Project not found." };

  const { data: latestInput } = await supabase
    .from("project_inputs")
    .select("*")
    .eq("project_id", projectId)
    .order("created_at", { ascending: false })
    .limit(1)
    .maybeSingle();

  const rawIdea =
    latestInput?.raw_idea ||
    project.description ||
    project.title ||
    userMessage;

  const { data: priorRuns } = await supabase
    .from("idea_runs")
    .select("input_snapshot, created_at")
    .eq("project_id", projectId)
    .eq("phase", "clarify")
    .eq("status", "succeeded")
    .order("created_at", { ascending: true });

  const history: { role: "user" | "assistant"; content: string }[] = [];
  for (const row of priorRuns || []) {
    const snap = row.input_snapshot as
      | { chat?: boolean; role?: string; content?: string }
      | null;
    if (!snap?.chat) continue;
    if (snap.role !== "user" && snap.role !== "assistant") continue;
    const content = String(snap.content || "").trim();
    if (!content) continue;
    history.push({ role: snap.role, content });
  }

  const retryPlan = planIdeaChatRetry(history, userMessage);
  if (!retryPlan.callModel) {
    revalidateIdeaPaths(projectId);
    return { success: "Reply ready." };
  }

  if (retryPlan.insertUserTurn) {
    await insertChatTurn(supabase, projectId, user.id, "user", userMessage);
  }

  try {
    const modelHistory = retryPlan.insertUserTurn
      ? history
      : history.filter(
          (turn, index) =>
            !(
              index === history.length - 1 &&
              turn.role === "user" &&
              turn.content === userMessage
            ),
        );
    const priorContext = await loadProjectContext(supabase, projectId);
    const { result, provider, model, prompt_version, latency_ms, request_id } =
      await runChat({
        raw_idea: rawIdea,
        domain: project.domain,
        project_title: project.title,
        messages: modelHistory,
        user_message: userMessage,
        prior_context: priorContext?.body ?? null,
      });
    await persistReturnedContext(supabase, projectId, result, "Chat context updated", {
      text: userMessage,
      idea: rawIdea,
      history: modelHistory.filter((turn) => turn.role === "user").map((turn) => turn.content),
      domain: project.domain,
    });

    await supabase.from("ai_runs").insert({
      project_id: projectId,
      module: "idea_analyst",
      provider,
      model,
      prompt_version,
      latency_ms,
      request_hash: request_id,
    });

    await insertChatTurn(
      supabase,
      projectId,
      user.id,
      "assistant",
      result.output.reply,
    );

    await supabase
      .from("research_projects")
      .update({ workflow_status: "clarifying" })
      .eq("id", projectId);

    await writeAudit(supabase, user.id, projectId, "idea.chat.replied");
    revalidateIdeaPaths(projectId);
    return { success: "Reply ready." };
  } catch (err) {
    const requestId = err instanceof ResearchAiError ? err.requestId : "";
    const category = err instanceof ResearchAiError ? err.category : "unknown";
    console.info(
      JSON.stringify({
        event: "idea_chat_failed",
        request_id: requestId,
        failure_category: category,
        project_id: projectId,
      }),
    );
    revalidateIdeaPaths(projectId);
    return {
      error:
        err instanceof Error
          ? err.message
          : "Idea Analyst chat failed. The reply was not saved. You can retry.",
    };
  }
}

export async function beginIdeaAnalystChat(
  prev: IdeaActionState,
  formData: FormData,
): Promise<IdeaActionState> {
  const saved = await saveIdea(prev, formData);
  if (saved.error) return saved;
  // ChatGPT mode: conversational reply (not a clarification quiz).
  return sendIdeaChatMessage(prev, formData);
}

export async function answerClarificationItem(
  _prev: IdeaActionState,
  formData: FormData,
): Promise<IdeaActionState> {
  const projectId = String(formData.get("project_id") || "");
  const itemId = String(formData.get("item_id") || "");
  const answer = String(formData.get("answer") || "").trim();
  if (!projectId || !itemId) return { error: "Missing project or question." };
  if (!answer) return { error: "Type an answer or skip this question." };

  const { supabase, user } = await requireUser();
  const { data: item } = await supabase
    .from("clarification_items")
    .select("*")
    .eq("id", itemId)
    .eq("project_id", projectId)
    .maybeSingle();
  if (!item) return { error: "Question not found." };

  const { error } = await supabase
    .from("clarification_items")
    .update({
      answer,
      answered_at: new Date().toISOString(),
    })
    .eq("id", itemId);
  if (error) return { error: error.message };

  await writeAudit(supabase, user.id, projectId, "idea.clarify.answered");
  revalidateIdeaPaths(projectId);
  return { success: "Answer saved." };
}

export async function skipClarificationItem(
  _prev: IdeaActionState,
  formData: FormData,
): Promise<IdeaActionState> {
  const projectId = String(formData.get("project_id") || "");
  const itemId = String(formData.get("item_id") || "");
  if (!projectId || !itemId) return { error: "Missing project or question." };

  const { supabase, user } = await requireUser();
  const { data: item } = await supabase
    .from("clarification_items")
    .select("*")
    .eq("id", itemId)
    .eq("project_id", projectId)
    .maybeSingle();
  if (!item) return { error: "Question not found." };

  const { error } = await supabase
    .from("clarification_items")
    .update({
      answer: null,
      answered_at: new Date().toISOString(),
    })
    .eq("id", itemId);
  if (error) return { error: error.message };

  await writeAudit(supabase, user.id, projectId, "idea.clarify.skipped");
  revalidateIdeaPaths(projectId);
  return { success: "Question skipped." };
}

export async function generateBrief(
  _prev: IdeaActionState,
  formData: FormData,
): Promise<IdeaActionState> {
  const projectId = String(formData.get("project_id") || "");
  if (!projectId) return { error: "Missing project." };

  const { supabase, user } = await requireUser();
  const { data: project } = await supabase
    .from("research_projects")
    .select("*")
    .eq("id", projectId)
    .maybeSingle();
  if (!project) return { error: "Project not found." };

  const { data: latestInput } = await supabase
    .from("project_inputs")
    .select("*")
    .eq("project_id", projectId)
    .order("created_at", { ascending: false })
    .limit(1)
    .maybeSingle();

  const { data: items } = await supabase
    .from("clarification_items")
    .select("*")
    .eq("project_id", projectId)
    .order("sort_order", { ascending: true });

  const allowPartial = formData.get("allow_partial") === "1";
  const missing = (items || []).filter(
    (i) => i.required && isClarificationPending(i),
  );
  if (!allowPartial && missing.length) {
    return {
      error:
        "Answer required clarification questions before generating a brief, or use Analyze now to continue with partial context.",
    };
  }

  const rawIdea =
    latestInput?.raw_idea || project.description || project.title || "";
  const answers = (items || []).map((i) => ({
    question: i.question as string,
    answer: String(i.answer || ""),
  }));

  const requestId = `brief-${Date.now()}`;
  const { data: ideaRun, error: runInsertError } = await supabase
    .from("idea_runs")
    .insert({
      project_id: projectId,
      phase: "brief",
      status: "running",
      request_id: requestId,
      input_snapshot: { raw_idea: rawIdea, answers },
      created_by: user.id,
    })
    .select("id")
    .single();

  if (runInsertError || !ideaRun) {
    return { error: runInsertError?.message || "Could not start brief run." };
  }

  try {
    const priorContext = await loadProjectContext(supabase, projectId);
    const { result, provider, model, prompt_version, latency_ms, request_id } =
      await runBrief({
        raw_idea: rawIdea,
        domain: project.domain,
        answers,
        prior_context: priorContext?.body ?? null,
      });
    await persistReturnedContext(supabase, projectId, result, "Brief context updated", {
      text: `${rawIdea}\n${answers.map((item) => `${item.question}\n${item.answer}`).join("\n")}`,
      idea: rawIdea,
      domain: project.domain,
    });

    const { data: aiRun } = await supabase
      .from("ai_runs")
      .insert({
        project_id: projectId,
        module: "idea_analyst",
        provider,
        model,
        prompt_version,
        latency_ms,
        request_hash: request_id,
      })
      .select("id")
      .single();

    // Supersede prior drafts
    await supabase
      .from("research_briefs")
      .update({ status: "superseded" })
      .eq("project_id", projectId)
      .in("status", ["draft", "pending_approval", "rejected"]);

    const { data: brief, error: briefError } = await supabase
      .from("research_briefs")
      .insert({
        project_id: projectId,
        status: "pending_approval",
        title: result.output.title,
        body: result.output.body,
        based_on_input_id: latestInput?.id ?? null,
        based_on_run_id: ideaRun.id,
      })
      .select("id")
      .single();

    if (briefError || !brief) throw new Error(briefError?.message || "Brief insert failed");

    const { error: versionError } = await supabase.from("research_brief_versions").insert({
      brief_id: brief.id,
      version: 1,
      body: result.output.body,
      title: result.output.title,
      status: "pending_approval",
      created_by: user.id,
      change_note: "Generated by Idea Analyst",
    });
    if (versionError) throw new Error(versionError.message);

    await supabase
      .from("idea_runs")
      .update({
        status: "succeeded",
        output_snapshot: result,
        ai_run_id: aiRun?.id ?? null,
        finished_at: new Date().toISOString(),
      })
      .eq("id", ideaRun.id);

    await supabase
      .from("research_projects")
      .update({ workflow_status: "brief_draft", status: "active" })
      .eq("id", projectId);

    await writeAudit(supabase, user.id, projectId, "brief.generated");
    revalidateIdeaPaths(projectId);
    // Stay in Idea Analyst chat (ChatGPT-style) — form pages remain secondary.
    redirect(`/projects/${projectId}/idea`);
  } catch (err) {
    await supabase
      .from("idea_runs")
      .update({
        status: "failed",
        error: err instanceof Error ? err.message : "Brief failed",
        finished_at: new Date().toISOString(),
      })
      .eq("id", ideaRun.id);
    if (
      err &&
      typeof err === "object" &&
      "digest" in err &&
      String((err as { digest?: string }).digest || "").startsWith("NEXT_REDIRECT")
    ) {
      throw err;
    }
    return {
      error: err instanceof Error ? err.message : "Brief generation failed.",
    };
  }
}

export async function updateBriefDraft(
  _prev: IdeaActionState,
  formData: FormData,
): Promise<IdeaActionState> {
  const projectId = String(formData.get("project_id") || "");
  const briefId = String(formData.get("brief_id") || "");
  const title = String(formData.get("title") || "").trim();
  if (!projectId || !briefId || !title) {
    return { error: "Brief title is required." };
  }

  const bodyRaw = {
    problem: String(formData.get("problem") || ""),
    motivation: String(formData.get("motivation") || ""),
    scope: String(formData.get("scope") || ""),
    assumptions: String(formData.get("assumptions") || "")
      .split("\n")
      .map((s) => s.trim())
      .filter(Boolean),
    constraints: String(formData.get("constraints") || "")
      .split("\n")
      .map((s) => s.trim())
      .filter(Boolean),
    candidate_directions: String(formData.get("candidate_directions") || "")
      .split("\n")
      .map((s) => s.trim())
      .filter(Boolean),
    risks: String(formData.get("risks") || "")
      .split("\n")
      .map((s) => s.trim())
      .filter(Boolean),
    open_questions: String(formData.get("open_questions") || "")
      .split("\n")
      .map((s) => s.trim())
      .filter(Boolean),
  };

  const parsed = BriefBodySchema.safeParse(bodyRaw);
  if (!parsed.success) {
    return { error: "Brief body is invalid." };
  }

  const { supabase, user } = await requireUser();
  const { data: brief } = await supabase
    .from("research_briefs")
    .select("*")
    .eq("id", briefId)
    .eq("project_id", projectId)
    .maybeSingle();

  if (!brief) return { error: "Brief not found." };
  if (brief.status === "approved") {
    return { error: "Approved briefs are immutable. Reject to create a new draft." };
  }

  const { data: versions } = await supabase
    .from("research_brief_versions")
    .select("version")
    .eq("brief_id", briefId)
    .order("version", { ascending: false })
    .limit(1);

  const nextVersion = (versions?.[0]?.version || 0) + 1;

  const { error: updateError } = await supabase
    .from("research_briefs")
    .update({
      title,
      body: parsed.data,
      status: "pending_approval",
    })
    .eq("id", briefId);
  if (updateError) return { error: updateError.message };

  const { error: versionError } = await supabase.from("research_brief_versions").insert({
    brief_id: briefId,
    version: nextVersion,
    body: parsed.data,
    title,
    status: "pending_approval",
    created_by: user.id,
    change_note: "Student edit",
  });
  if (versionError) return { error: versionError.message };

  await writeAudit(supabase, user.id, projectId, "brief.edited");
  revalidateIdeaPaths(projectId);
  return { success: "Brief draft updated (new version saved)." };
}

export async function approveBrief(
  _prev: IdeaActionState,
  formData: FormData,
): Promise<IdeaActionState> {
  const projectId = String(formData.get("project_id") || "");
  const briefId = String(formData.get("brief_id") || "");
  const comment = String(formData.get("comment") || "").trim();
  if (!projectId || !briefId) return { error: "Missing brief." };

  const { supabase, user } = await requireUser();
  const { data: brief } = await supabase
    .from("research_briefs")
    .select("*")
    .eq("id", briefId)
    .eq("project_id", projectId)
    .maybeSingle();
  if (!brief) return { error: "Brief not found." };
  if (brief.status === "approved") return { success: "Brief already approved." };

  const { data: latestVersion } = await supabase
    .from("research_brief_versions")
    .select("*")
    .eq("brief_id", briefId)
    .order("version", { ascending: false })
    .limit(1)
    .maybeSingle();

  await supabase
    .from("research_briefs")
    .update({
      status: "approved",
      approved_at: new Date().toISOString(),
      approved_by: user.id,
    })
    .eq("id", briefId);

  if (latestVersion) {
    await supabase
      .from("research_brief_versions")
      .update({ status: "approved" })
      .eq("id", latestVersion.id);
  }

  await supabase.from("approvals").insert({
    project_id: projectId,
    artifact_type: "brief",
    artifact_id: briefId,
    artifact_version_id: latestVersion?.id ?? null,
    decision: "approved",
    comment: comment || null,
    decided_by: user.id,
  });

  await supabase
    .from("research_projects")
    .update({ workflow_status: "brief_approved" })
    .eq("id", projectId);

  await writeAudit(supabase, user.id, projectId, "brief.approved");
  revalidateIdeaPaths(projectId);
  return { success: "Brief approved. You can generate research questions." };
}

export async function rejectBrief(
  _prev: IdeaActionState,
  formData: FormData,
): Promise<IdeaActionState> {
  const projectId = String(formData.get("project_id") || "");
  const briefId = String(formData.get("brief_id") || "");
  const comment = String(formData.get("comment") || "").trim();
  if (!projectId || !briefId) return { error: "Missing brief." };

  const { supabase, user } = await requireUser();
  const { data: brief } = await supabase
    .from("research_briefs")
    .select("*")
    .eq("id", briefId)
    .eq("project_id", projectId)
    .maybeSingle();
  if (!brief) return { error: "Brief not found." };

  const { data: latestVersion } = await supabase
    .from("research_brief_versions")
    .select("*")
    .eq("brief_id", briefId)
    .order("version", { ascending: false })
    .limit(1)
    .maybeSingle();

  // If previously approved, supersede and keep history; create editable draft copy
  if (brief.status === "approved") {
    await supabase.from("research_briefs").update({ status: "superseded" }).eq("id", briefId);
    const { data: newBrief, error } = await supabase
      .from("research_briefs")
      .insert({
        project_id: projectId,
        status: "draft",
        title: brief.title,
        body: brief.body,
        based_on_input_id: brief.based_on_input_id,
        based_on_run_id: brief.based_on_run_id,
      })
      .select("id")
      .single();
    if (error || !newBrief) return { error: error?.message || "Could not create revision draft." };
    await supabase.from("research_brief_versions").insert({
      brief_id: newBrief.id,
      version: 1,
      body: brief.body,
      title: brief.title,
      status: "draft",
      created_by: user.id,
      change_note: comment || "Revision after reject",
    });
  } else {
    await supabase.from("research_briefs").update({ status: "rejected" }).eq("id", briefId);
    if (latestVersion) {
      await supabase
        .from("research_brief_versions")
        .update({ status: "rejected" })
        .eq("id", latestVersion.id);
    }
  }

  await supabase.from("approvals").insert({
    project_id: projectId,
    artifact_type: "brief",
    artifact_id: briefId,
    artifact_version_id: latestVersion?.id ?? null,
    decision: "rejected",
    comment: comment || null,
    decided_by: user.id,
  });

  await supabase
    .from("research_projects")
    .update({ workflow_status: "brief_draft" })
    .eq("id", projectId);

  await writeAudit(supabase, user.id, projectId, "brief.rejected");
  revalidateIdeaPaths(projectId);
  return { success: "Brief rejected. Edit or regenerate a draft." };
}

export async function generateQuestions(
  _prev: IdeaActionState,
  formData: FormData,
): Promise<IdeaActionState> {
  const projectId = String(formData.get("project_id") || "");
  if (!projectId) return { error: "Missing project." };

  const { supabase, user } = await requireUser();
  const { data: brief } = await supabase
    .from("research_briefs")
    .select("*")
    .eq("project_id", projectId)
    .eq("status", "approved")
    .order("approved_at", { ascending: false })
    .limit(1)
    .maybeSingle();

  if (!brief) {
    return { error: "Approve a research brief before generating questions." };
  }

  const { data: briefVersion } = await supabase
    .from("research_brief_versions")
    .select("*")
    .eq("brief_id", brief.id)
    .eq("status", "approved")
    .order("version", { ascending: false })
    .limit(1)
    .maybeSingle();

  const body = BriefBodySchema.parse(brief.body);
  const requestId = `questions-${Date.now()}`;
  const { data: ideaRun, error: runInsertError } = await supabase
    .from("idea_runs")
    .insert({
      project_id: projectId,
      phase: "questions",
      status: "running",
      request_id: requestId,
      input_snapshot: { brief_id: brief.id, brief_version_id: briefVersion?.id },
      created_by: user.id,
    })
    .select("id")
    .single();

  if (runInsertError || !ideaRun) {
    return { error: runInsertError?.message || "Could not start questions run." };
  }

  try {
    const priorContext = await loadProjectContext(supabase, projectId);
    const { data: latestInput } = await supabase
      .from("project_inputs")
      .select("raw_idea")
      .eq("project_id", projectId)
      .order("created_at", { ascending: false })
      .limit(1)
      .maybeSingle();
    const { result, provider, model, prompt_version, latency_ms, request_id } =
      await runQuestions({
        brief_title: brief.title || "Research brief",
        brief_body: body,
        prior_context: priorContext?.body ?? null,
        raw_idea: latestInput?.raw_idea || null,
      });
    await persistReturnedContext(
      supabase,
      projectId,
      result,
      "Questions context updated from approved brief",
      {
        text: latestInput?.raw_idea || brief.title || "Research brief",
        idea: latestInput?.raw_idea || "",
        artifact_text: `${brief.title || ""}\n${JSON.stringify(body)}`,
      },
    );

    const { data: aiRun } = await supabase
      .from("ai_runs")
      .insert({
        project_id: projectId,
        module: "idea_analyst",
        provider,
        model,
        prompt_version,
        latency_ms,
        request_hash: request_id,
      })
      .select("id")
      .single();

    await supabase
      .from("research_question_sets")
      .update({ status: "superseded" })
      .eq("project_id", projectId)
      .in("status", ["draft", "pending_approval", "rejected"]);

    const { data: qset, error: setError } = await supabase
      .from("research_question_sets")
      .insert({
        project_id: projectId,
        brief_version_id: briefVersion?.id ?? null,
        status: "pending_approval",
        based_on_run_id: ideaRun.id,
      })
      .select("id")
      .single();
    if (setError || !qset) throw new Error(setError?.message || "Question set insert failed");

    const { data: setVersion, error: setVersionError } = await supabase
      .from("research_question_set_versions")
      .insert({
        question_set_id: qset.id,
        version: 1,
        status: "pending_approval",
        created_by: user.id,
        change_note: "Generated by Idea Analyst",
      })
      .select("id")
      .single();
    if (setVersionError || !setVersion) {
      throw new Error(setVersionError?.message || "Question set version insert failed");
    }

    const rows = result.output.questions.map((q) => ({
      project_id: projectId,
      set_version_id: setVersion.id,
      sort_order: q.sort_order,
      question: q.question,
      rationale: q.rationale,
      status: "draft",
    }));
    const { error: qError } = await supabase.from("research_questions").insert(rows);
    if (qError) throw new Error(qError.message);

    await supabase
      .from("idea_runs")
      .update({
        status: "succeeded",
        output_snapshot: result,
        ai_run_id: aiRun?.id ?? null,
        finished_at: new Date().toISOString(),
      })
      .eq("id", ideaRun.id);

    await supabase
      .from("research_projects")
      .update({ workflow_status: "questions_draft" })
      .eq("id", projectId);

    await writeAudit(supabase, user.id, projectId, "questions.generated");
    revalidateIdeaPaths(projectId);
    redirect(`/projects/${projectId}/idea`);
  } catch (err) {
    await supabase
      .from("idea_runs")
      .update({
        status: "failed",
        error: err instanceof Error ? err.message : "Questions failed",
        finished_at: new Date().toISOString(),
      })
      .eq("id", ideaRun.id);
    if (
      err &&
      typeof err === "object" &&
      "digest" in err &&
      String((err as { digest?: string }).digest || "").startsWith("NEXT_REDIRECT")
    ) {
      throw err;
    }
    return {
      error: err instanceof Error ? err.message : "Question generation failed.",
    };
  }
}

export async function updateQuestionsDraft(
  _prev: IdeaActionState,
  formData: FormData,
): Promise<IdeaActionState> {
  const projectId = String(formData.get("project_id") || "");
  const setId = String(formData.get("question_set_id") || "");
  if (!projectId || !setId) return { error: "Missing question set." };

  const { supabase, user } = await requireUser();
  const { data: qset } = await supabase
    .from("research_question_sets")
    .select("*")
    .eq("id", setId)
    .eq("project_id", projectId)
    .maybeSingle();
  if (!qset) return { error: "Question set not found." };
  if (qset.status === "approved") {
    return { error: "Approved question sets are immutable. Reject to revise." };
  }

  const count = Number(formData.get("question_count") || 0);
  const items: { sort_order: number; question: string; rationale: string }[] = [];
  for (let i = 0; i < count; i++) {
    const question = String(formData.get(`question_${i}`) || "").trim();
    if (!question) continue;
    items.push({
      sort_order: i,
      question,
      rationale: String(formData.get(`rationale_${i}`) || "").trim(),
    });
  }
  if (!items.length) return { error: "At least one research question is required." };

  const { data: versions } = await supabase
    .from("research_question_set_versions")
    .select("version")
    .eq("question_set_id", setId)
    .order("version", { ascending: false })
    .limit(1);
  const nextVersion = (versions?.[0]?.version || 0) + 1;

  const { data: setVersion, error: versionError } = await supabase
    .from("research_question_set_versions")
    .insert({
      question_set_id: setId,
      version: nextVersion,
      status: "pending_approval",
      created_by: user.id,
      change_note: "Student edit",
    })
    .select("id")
    .single();
  if (versionError || !setVersion) {
    return { error: versionError?.message || "Could not save question version." };
  }

  const { error: insertError } = await supabase.from("research_questions").insert(
    items.map((item) => ({
      project_id: projectId,
      set_version_id: setVersion.id,
      sort_order: item.sort_order,
      question: item.question,
      rationale: item.rationale,
      status: "draft",
    })),
  );
  if (insertError) return { error: insertError.message };

  await supabase
    .from("research_question_sets")
    .update({ status: "pending_approval" })
    .eq("id", setId);

  await writeAudit(supabase, user.id, projectId, "questions.edited");
  revalidateIdeaPaths(projectId);
  return { success: "Questions updated (new version saved)." };
}

export async function approveQuestions(
  _prev: IdeaActionState,
  formData: FormData,
): Promise<IdeaActionState> {
  const projectId = String(formData.get("project_id") || "");
  const setId = String(formData.get("question_set_id") || "");
  const comment = String(formData.get("comment") || "").trim();
  if (!projectId || !setId) return { error: "Missing question set." };

  const { supabase, user } = await requireUser();
  const { data: qset } = await supabase
    .from("research_question_sets")
    .select("*")
    .eq("id", setId)
    .eq("project_id", projectId)
    .maybeSingle();
  if (!qset) return { error: "Question set not found." };

  const { data: latestVersion } = await supabase
    .from("research_question_set_versions")
    .select("*")
    .eq("question_set_id", setId)
    .order("version", { ascending: false })
    .limit(1)
    .maybeSingle();

  await supabase
    .from("research_question_sets")
    .update({
      status: "approved",
      approved_at: new Date().toISOString(),
      approved_by: user.id,
    })
    .eq("id", setId);

  if (latestVersion) {
    await supabase
      .from("research_question_set_versions")
      .update({ status: "approved" })
      .eq("id", latestVersion.id);
    await supabase
      .from("research_questions")
      .update({ status: "approved" })
      .eq("set_version_id", latestVersion.id);
  }

  await supabase.from("approvals").insert({
    project_id: projectId,
    artifact_type: "question_set",
    artifact_id: setId,
    artifact_version_id: latestVersion?.id ?? null,
    decision: "approved",
    comment: comment || null,
    decided_by: user.id,
  });

  await supabase
    .from("research_projects")
    .update({ workflow_status: "questions_approved" })
    .eq("id", projectId);

  await writeAudit(supabase, user.id, projectId, "questions.approved");
  revalidateIdeaPaths(projectId);
  return {
    success: "Research questions approved. Literature tools unlock in a later stage.",
  };
}

export async function rejectQuestions(
  _prev: IdeaActionState,
  formData: FormData,
): Promise<IdeaActionState> {
  const projectId = String(formData.get("project_id") || "");
  const setId = String(formData.get("question_set_id") || "");
  const comment = String(formData.get("comment") || "").trim();
  if (!projectId || !setId) return { error: "Missing question set." };

  const { supabase, user } = await requireUser();
  const { data: qset } = await supabase
    .from("research_question_sets")
    .select("*")
    .eq("id", setId)
    .eq("project_id", projectId)
    .maybeSingle();
  if (!qset) return { error: "Question set not found." };

  const { data: latestVersion } = await supabase
    .from("research_question_set_versions")
    .select("*")
    .eq("question_set_id", setId)
    .order("version", { ascending: false })
    .limit(1)
    .maybeSingle();

  if (qset.status === "approved") {
    await supabase
      .from("research_question_sets")
      .update({ status: "superseded" })
      .eq("id", setId);
    const { data: newSet, error } = await supabase
      .from("research_question_sets")
      .insert({
        project_id: projectId,
        brief_version_id: qset.brief_version_id,
        status: "draft",
        based_on_run_id: qset.based_on_run_id,
      })
      .select("id")
      .single();
    if (error || !newSet) return { error: error?.message || "Could not create revision set." };

    const { data: newVersion, error: vErr } = await supabase
      .from("research_question_set_versions")
      .insert({
        question_set_id: newSet.id,
        version: 1,
        status: "draft",
        created_by: user.id,
        change_note: comment || "Revision after reject",
      })
      .select("id")
      .single();
    if (vErr || !newVersion) return { error: vErr?.message || "Version failed." };

    if (latestVersion) {
      const { data: qs } = await supabase
        .from("research_questions")
        .select("*")
        .eq("set_version_id", latestVersion.id)
        .order("sort_order", { ascending: true });
      if (qs?.length) {
        await supabase.from("research_questions").insert(
          qs.map((q) => ({
            project_id: projectId,
            set_version_id: newVersion.id,
            sort_order: q.sort_order,
            question: q.question,
            rationale: q.rationale,
            status: "draft",
          })),
        );
      }
    }
  } else {
    await supabase
      .from("research_question_sets")
      .update({ status: "rejected" })
      .eq("id", setId);
    if (latestVersion) {
      await supabase
        .from("research_question_set_versions")
        .update({ status: "rejected" })
        .eq("id", latestVersion.id);
    }
  }

  await supabase.from("approvals").insert({
    project_id: projectId,
    artifact_type: "question_set",
    artifact_id: setId,
    artifact_version_id: latestVersion?.id ?? null,
    decision: "rejected",
    comment: comment || null,
    decided_by: user.id,
  });

  await supabase
    .from("research_projects")
    .update({ workflow_status: "questions_draft" })
    .eq("id", projectId);

  await writeAudit(supabase, user.id, projectId, "questions.rejected");
  revalidateIdeaPaths(projectId);
  return { success: "Questions rejected. Edit or regenerate." };
}
