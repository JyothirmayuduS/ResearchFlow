from __future__ import annotations

from .schemas import (
    AnswerItem,
    BriefBody,
    BriefOutput,
    BriefRequest,
    ClarifyOutput,
    ClarifyRequest,
    QuestionsOutput,
    QuestionsRequest,
)


def clarify(req: ClarifyRequest) -> ClarifyOutput:
    topic = (req.raw_idea or "").strip()[:160] or "this research idea"
    domain = f" in {req.domain}" if req.domain else ""
    return ClarifyOutput(
        status="needs_input",
        evidence_refs=[],
        warnings=[
            "Idea Analyst (fixture/provider) — provisional framing only; not evidence-backed.",
            "No academic sources were consulted in Stage 2.",
        ],
        confidence=0.45,
        output={
            "summary": (
                f"I hear you wanting to explore “{topic}”{domain}. That is a real research seed — "
                "you do not need a perfect plan yet. We can shape it together the same way you would "
                "with a coach in chat: start from what you care about, then tighten scope.\n\n"
                "A promising first cut is often: pick one setting, one measurable outcome, and one "
                "constraint (time, data, or hardware). Reply with whatever you know — even rough "
                "guesses are fine — or skip and we will draft a provisional brief from the idea alone."
            ),
            "questions": [
                {
                    "sort_order": 0,
                    "question": (
                        "If you had to pick one person or group this should help first, who feels closest?"
                    ),
                    "required": False,
                },
                {
                    "sort_order": 1,
                    "question": (
                        "What would a small win look like for a first study (even if imperfect)?"
                    ),
                    "required": False,
                },
                {
                    "sort_order": 2,
                    "question": (
                        "Any hard limits I should respect (weeks available, no GPU, ethics, classroom data)?"
                    ),
                    "required": False,
                },
            ],
        },
    )


def brief(req: BriefRequest) -> BriefOutput:
    answers = req.answers or []
    motivation = next(
        (
            a.answer
            for a in answers
            if a.answer.strip()
            and any(k in a.question.lower() for k in ("stakeholder", "beneficiary", "problem", "failure"))
        ),
        "Student-stated motivation captured during clarification; pending literature grounding.",
    )
    constraints = [
        a.answer.strip()
        for a in answers
        if "constraint" in a.question.lower() and a.answer.strip()
    ]
    open_qs = [a.question for a in answers if not a.answer.strip()]
    return BriefOutput(
        status="ok",
        evidence_refs=[],
        warnings=[
            "Candidate research brief only — not a claim of novelty or publication readiness.",
            "Literature discovery is deferred to a later stage.",
        ],
        confidence=0.5,
        output={
            "title": (req.raw_idea or "").strip()[:80] or "Research brief draft",
            "body": BriefBody(
                problem=(req.raw_idea or "").strip(),
                motivation=motivation,
                scope=(
                    f"Initial scope focused on {req.domain}. Boundaries will tighten after literature review."
                    if req.domain
                    else "Scope is provisional pending literature review and faculty feedback."
                ),
                assumptions=[
                    "Accessible data/code mentioned by the student can be used under applicable licenses.",
                    "Stage 2 outputs are hypotheses, not verified research results.",
                ],
                constraints=constraints,
                candidate_directions=[
                    "Clarify measurable research questions before searching literature.",
                    "Map existing methods after academic discovery (later stage).",
                ],
                risks=[
                    "Without literature, overlap with prior work is unknown.",
                    "Success criteria may be underspecified until experiments are designed.",
                ],
                open_questions=open_qs
                or (
                    []
                    if any(a.answer.strip() for a in answers)
                    else ["Clarification answers were sparse — brief may need another revision cycle."]
                ),
            ).model_dump(),
        },
    )


def questions(req: QuestionsRequest) -> QuestionsOutput:
    base = req.brief_title or "the proposed study"
    constraint = req.brief_body.constraints[0] if req.brief_body.constraints else None
    return QuestionsOutput(
        status="ok",
        evidence_refs=[],
        warnings=[
            "Research questions are student-editable drafts — not validated against literature yet."
        ],
        confidence=0.48,
        output={
            "questions": [
                {
                    "sort_order": 0,
                    "question": f'How can we precisely define and measure the core problem addressed by “{base}”?',
                    "rationale": "Forces operationalization before method selection.",
                },
                {
                    "sort_order": 1,
                    "question": "Which existing approaches attempt this problem, and where do they fail under the stated constraints?",
                    "rationale": "Sets up later literature comparison (Stage 3+).",
                },
                {
                    "sort_order": 2,
                    "question": "What candidate method or system design is most suitable given available data/code and constraints?",
                    "rationale": (
                        f"Respects stated constraint: {constraint}"
                        if constraint
                        else "Links direction choice to student constraints."
                    ),
                },
                {
                    "sort_order": 3,
                    "question": "How will we evaluate success using evidence that can later be traced (metrics, artifacts, baselines)?",
                    "rationale": "Aligns with evidence-traceability principles.",
                },
            ]
        },
    )
