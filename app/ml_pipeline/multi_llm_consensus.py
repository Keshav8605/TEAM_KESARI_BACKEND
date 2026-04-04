"""
Multi-LLM consensus after MedlinePlus RAG output.

Gemini Flash handles primary reasoning and final merge; OpenAI is limited to two
short calls (gpt-4o-mini, low max_tokens) to minimize token usage.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import google.generativeai as genai
from openai import OpenAI

from app.config import settings


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str)


def _truncate(s: str, max_len: int) -> str:
    if not s or len(s) <= max_len:
        return s or ""
    return s[: max_len - 3] + "..."


def clip_final_consensus(text: str, max_chars: int = 480, max_lines: int = 7) -> str:
    """Keep API `final_consensus` short for clients that show it inline."""
    text = (text or "").strip()
    if not text:
        return ""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    # Drop long markdown stacks; keep first substantive lines
    lines = lines[:max_lines]
    out = "\n".join(lines)
    if len(out) > max_chars:
        out = out[: max_chars - 1].rstrip()
        if " " in out:
            out = out[: out.rfind(" ")].rstrip()
        out += "…"
    return out


def build_consensus_payload(analysis: Dict[str, Any]) -> Dict[str, Any]:
    """Subset of analysis for external LLMs (summary, diagnoses, tests, gaps)."""
    diagnoses_in = analysis.get("diagnoses") or []
    diagnoses_out: List[Dict[str, Any]] = []
    for d in diagnoses_in:
        ev_out = []
        for ev in d.get("evidence") or []:
            if isinstance(ev, dict):
                ev_out.append(
                    {
                        "text": ev.get("evidence_text", ""),
                        "url": ev.get("source_url", ""),
                        "source": ev.get("source_name", "MedlinePlus"),
                    }
                )
        diagnoses_out.append(
            {
                "diagnosis_name": d.get("diagnosis_name"),
                "confidence": d.get("confidence"),
                "confidence_level": d.get("confidence_level"),
                "triggering_symptoms": d.get("triggering_symptoms") or [],
                "confidence_rationale": d.get("confidence_rationale") or [],
                "evidence": ev_out,
            }
        )

    summary = analysis.get("summary") or {}
    if isinstance(summary, dict):
        summary_out = dict(summary)
    else:
        summary_out = {"formatted_summary": str(summary)}

    tests = analysis.get("diagnostic_tests") or []
    tests_out = []
    for t in tests:
        if isinstance(t, dict):
            tests_out.append(
                {"test_name": t.get("test_name"), "rationale": t.get("rationale", "")}
            )

    return {
        "analysis_id": analysis.get("analysis_id"),
        "summary": summary_out,
        "diagnoses": diagnoses_out,
        "diagnostic_tests": tests_out,
        "missing_info": analysis.get("missing_info") or [],
    }


def compact_payload_for_openai(payload: Dict[str, Any]) -> str:
    """Smaller JSON for OpenAI to reduce input tokens."""
    p = json.loads(_json_dumps(payload))
    s = p.get("summary") or {}
    if isinstance(s, dict) and s.get("formatted_summary"):
        s["formatted_summary"] = _truncate(s["formatted_summary"], 900)
        p["summary"] = s
    for d in p.get("diagnoses") or []:
        for ev in d.get("evidence") or []:
            if isinstance(ev, dict) and ev.get("text"):
                ev["text"] = _truncate(ev["text"], 180)
    return _json_dumps(p)


@dataclass
class ConsensusResult:
    model_output_json: str
    openai_initial: str
    gemini_initial: str
    gemini_on_openai: str
    openai_on_gemini: str
    final_combined: str


def _openai_chat(system: str, user: str, max_tokens: int) -> str:
    client = OpenAI(api_key=settings.OPENAI_API_KEY)
    r = client.chat.completions.create(
        model=settings.OPENAI_CONSENSUS_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.2,
        max_tokens=max_tokens,
    )
    msg = r.choices[0].message.content
    return (msg or "").strip()


def _gemini_generate(system_instruction: str, user_text: str, max_output_tokens: int) -> str:
    if not settings.GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is not set")
    genai.configure(api_key=settings.GEMINI_API_KEY)
    model = genai.GenerativeModel(
        settings.GEMINI_MODEL,
        system_instruction=system_instruction,
    )
    response = model.generate_content(
        user_text,
        generation_config={
            "max_output_tokens": max_output_tokens,
            "temperature": 0.2,
        },
    )
    if not response.candidates:
        return ""
    try:
        return (response.text or "").strip()
    except ValueError:
        parts = []
        for c in response.candidates:
            for p in c.content.parts:
                if hasattr(p, "text") and p.text:
                    parts.append(p.text)
        return "\n".join(parts).strip()


SYS_OPENAI_INITIAL = (
    "You support clinicians. Input is JSON from a MedlinePlus retrieval tool—not a final diagnosis. "
    "In at most 100 words: note plausible differentials, key gaps, and what to verify next. "
    "No treatment orders or dosing."
)

SYS_OPENAI_CRITIQUE = (
    "You compare two assistive summaries. In at most 80 words: strengths/weaknesses of the "
    "'OTHER' text vs rigorous differential thinking. No treatment instructions."
)

SYS_GEMINI_INITIAL = """Clinical decision support only (not treating). Input: JSON with case summary, ranked differentials with MedlinePlus evidence, tests, gaps.

The differential list is authoritative for the UI—do NOT rewrite it here.

In at most 90 words: one paragraph on retrieval limits + one sentence on the main gap or alternative angle + red flag only if warranted.
No prescriptions or dosing. No markdown ## headings."""

SYS_GEMINI_ON_OPENAI = """Compact RAG JSON plus another model's short comment. In at most 70 words: one agreement, one caveat, one verification step.
No prescriptions. No ## headings."""

SYS_GEMINI_FINAL = """You merge internal notes about ONE case. The JSON already includes ranked differential diagnoses for the clinician—do NOT repeat, list, or re-rank them.

Output for a short aide-memoire only:
• At most 85 words total.
• Plain text or lines starting with "• " only (no ## headings).
• Must briefly state: (1) limits of literature retrieval (2) main tension between the two model takes, if any (3) one focused next step to narrow the differential (4) urgent escalation only if clearly warranted—else omit.
• No certainty language, no definitive diagnosis, no prescriptions or dosing."""


async def run_multi_llm_consensus(analysis: Dict[str, Any]) -> ConsensusResult:
    payload = build_consensus_payload(analysis)
    model_json = _json_dumps(payload)
    compact_json = compact_payload_for_openai(payload)

    async def openai_initial():
        return await asyncio.to_thread(
            _openai_chat,
            SYS_OPENAI_INITIAL,
            compact_json,
            220,
        )

    async def gemini_initial():
        return await asyncio.to_thread(
            _gemini_generate,
            SYS_GEMINI_INITIAL,
            f"RAG_MODEL_JSON:\n{model_json}",
            512,
        )

    openai_1, gemini_1 = await asyncio.gather(openai_initial(), gemini_initial())

    o1_short = _truncate(openai_1, 3500)
    g1_short = _truncate(gemini_1, 6000)

    async def gemini_on_openai():
        user = (
            f"RAG_JSON_COMPACT:\n{compact_json}\n\n"
            f"OPENAI_COMMENTARY:\n{o1_short}"
        )
        return await asyncio.to_thread(
            _gemini_generate,
            SYS_GEMINI_ON_OPENAI,
            user,
            384,
        )

    async def openai_on_gemini():
        user = (
            "OTHER_MODEL_TEXT:\n"
            f"{g1_short}\n\n"
            "Critique briefly."
        )
        return await asyncio.to_thread(
            _openai_chat,
            SYS_OPENAI_CRITIQUE,
            user,
            180,
        )

    gemini_2, openai_2 = await asyncio.gather(gemini_on_openai(), openai_on_gemini())

    final_user = (
        "=== RAG JSON ===\n"
        f"{model_json}\n\n"
        "=== OPENAI_INITIAL ===\n"
        f"{openai_1}\n\n"
        "=== GEMINI_INITIAL ===\n"
        f"{gemini_1}\n\n"
        "=== GEMINI_ON_OPENAI ===\n"
        f"{gemini_2}\n\n"
        "=== OPENAI_ON_GEMINI ===\n"
        f"{openai_2}\n"
    )

    final_raw = await asyncio.to_thread(
        _gemini_generate,
        SYS_GEMINI_FINAL,
        final_user,
        512,
    )
    final = clip_final_consensus(final_raw)

    return ConsensusResult(
        model_output_json=model_json,
        openai_initial=openai_1,
        gemini_initial=gemini_1,
        gemini_on_openai=gemini_2,
        openai_on_gemini=openai_2,
        final_combined=final,
    )


def print_consensus_outputs(result: ConsensusResult) -> None:
    sep = "=" * 72
    print(f"\n{sep}\n1. MY MODEL OUTPUT (RAG + diagnoses JSON)\n{sep}\n")
    print(result.model_output_json)
    print(f"\n{sep}\n2. OPENAI OUTPUT (short initial)\n{sep}\n")
    print(result.openai_initial)
    print(f"\n{sep}\n3. GEMINI OUTPUT (initial)\n{sep}\n")
    print(result.gemini_initial)
    print(f"\n{sep}\n4. FINAL COMBINED OUTPUT\n{sep}\n")
    print(result.final_combined)
    print(f"\n{sep}\n")
