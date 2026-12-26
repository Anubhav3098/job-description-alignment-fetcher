"""Pure, deterministic tools used by the agent.

These tools do not call external services. They return compact strings so the
LLM can reason over the results and compose the final response.
"""

from __future__ import annotations

import re

from langchain_core.tools import tool

# A small, explicit stack vocabulary keeps scoring transparent and easy to test.
STACK_KEYWORDS: dict[str, tuple[str, ...]] = {
    "java": ("java",),
    "spring boot": ("spring boot", "springboot"),
    "react": ("react", "reactjs", "react.js"),
    "node.js": ("node.js", "nodejs", "node js"),
    "sql": ("sql", "postgres", "mysql"),
    "aws": ("aws", "amazon web services"),
    "docker": ("docker",),
    "python": ("python",),
    "mcp": ("mcp", "model context protocol"),
    "agentforce": ("agentforce",),
    "llm/genai": ("llm", "genai", "generative ai", "large language model"),
    "rag": ("rag", "retrieval augmented generation"),
    "ml pipelines": ("ml pipeline", "machine learning pipeline", "mlops", "deployment pipeline"),
    "git": ("git",),
    "linux": ("linux",),
}


def _normalize(text: str) -> str:
    """Lowercase and collapse whitespace for simple keyword matching."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def _has_keyword(haystack: str, keywords: tuple[str, ...]) -> bool:
    """Return True if any keyword appears as a whitespace/alphanumeric-bounded token."""
    return any(
        re.search(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])", haystack)
        for k in keywords
    )


@tool
def score_stack_overlap(
    jd_text: str,
    profile_text: str,
    min_yoe_required: int,
    candidate_yoe: float,
) -> str:
    """Score how well a candidate profile matches a job description's stack.

    Args:
        jd_text: Raw job description text.
        profile_text: Candidate profile/resume summary text.
        min_yoe_required: Minimum years of experience required by the JD.
        candidate_yoe: Candidate's years of experience.

    Returns:
        A concise, human-readable summary with matched/missing skills and a
        simple percentage score plus a YOE gap note.
    """

    jd = _normalize(jd_text)
    profile = _normalize(profile_text)

    matched: list[str] = []
    missing: list[str] = []
    for label, keywords in STACK_KEYWORDS.items():
        in_jd = _has_keyword(jd, keywords)
        in_profile = _has_keyword(profile, keywords)
        if in_jd and in_profile:
            matched.append(label)
        elif in_jd and not in_profile:
            missing.append(label)

    considered = len(matched) + len(missing)
    score_pct = int(round((len(matched) / considered) * 100)) if considered else 0

    yoe_gap = candidate_yoe - float(min_yoe_required)
    if yoe_gap >= 0:
        yoe_note = f"YOE: meets requirement ({candidate_yoe:g} >= {min_yoe_required})."
    else:
        yoe_note = (
            f"YOE: below requirement by {abs(yoe_gap):g} year(s) "
            f"({candidate_yoe:g} < {min_yoe_required})."
        )

    matched_str = ", ".join(matched) if matched else "none"
    missing_str = ", ".join(missing) if missing else "none"
    return (
        f"Stack overlap: {score_pct}% ({len(matched)}/{considered} JD-mentioned skills). "
        f"Matched: {matched_str}. Missing from profile: {missing_str}. {yoe_note}"
    )


@tool
def check_sponsorship_and_mode(jd_text: str) -> str:
    """Detect work mode and visa/sponsorship signals from a job description.

    Args:
        jd_text: Raw job description text.

    Returns:
        A summary of detected work mode, EOR/contractor cues, and visa/sponsorship
        signals. Signals are evidence-based; absence is reported explicitly.
    """

    jd = _normalize(jd_text)

    modes: list[str] = []
    if "remote" in jd or "work from home" in jd or "wfh" in jd:
        modes.append("remote")
    if "hybrid" in jd:
        modes.append("hybrid")
    if "on-site" in jd or "onsite" in jd or "in-office" in jd:
        modes.append("onsite")
    mode_str = ", ".join(modes) if modes else "not specified"

    eor_cues: list[str] = []
    for label, keywords in {
        "EOR": ("employer of record", "eor"),
        "contractor": ("contractor", "contract", "c2c", "corp-to-corp"),
        "freelance": ("freelance",),
    }.items():
        if _has_keyword(jd, keywords):
            eor_cues.append(label)
    eor_str = ", ".join(eor_cues) if eor_cues else "none detected"

    # Mask restrictive phrases before looking for positive signals so that
    # "No sponsorship available" is never misread as "sponsorship available".
    negative_map = {
        "no sponsorship stated": (
            "no sponsorship",
            "not provide sponsorship",
            "do not offer sponsorship",
            "does not offer sponsorship",
            "cannot sponsor",
            "will not sponsor",
            "not open to sponsorship",
        ),
        "local authorization required": (
            "must have work authorization",
            "must be authorized to work",
            "authorized to work",
            "right to work",
        ),
    }
    sponsorship_negative: list[str] = []
    jd_without_negations = jd
    for label, phrases in negative_map.items():
        for phrase in phrases:
            if phrase in jd_without_negations:
                if label not in sponsorship_negative:
                    sponsorship_negative.append(label)
                jd_without_negations = jd_without_negations.replace(phrase, " ")

    sponsorship_positive: list[str] = []
    positive_map = {
        "visa sponsorship": (
            "visa sponsorship",
            "sponsorship available",
            "sponsorship provided",
            "sponsorship offered",
            "will sponsor",
            "sponsor visa",
        ),
        "relocation support": ("relocation", "relocation support", "relocation assistance"),
        "work permit support": ("work permit", "work authorization support"),
    }
    for label, keywords in positive_map.items():
        if _has_keyword(jd_without_negations, keywords):
            sponsorship_positive.append(label)

    if sponsorship_positive:
        sponsor_str = "positive signals: " + ", ".join(sponsorship_positive)
        if sponsorship_negative:
            sponsor_str += " (also: " + ", ".join(sponsorship_negative) + ")"
    elif sponsorship_negative:
        sponsor_str = "restrictive signals: " + ", ".join(sponsorship_negative)
    else:
        sponsor_str = "no explicit visa/sponsorship signal found (confirm with recruiter)"

    # Lightweight location cue to help the user; not a legal determination.
    location_cues: list[str] = []
    for name in ("india", "netherlands", "singapore", "uae", "dubai", "gcc", "europe", "us", "usa", "united states"):
        if _has_keyword(jd, (name,)):
            location_cues.append(name)
    location_str = ", ".join(dict.fromkeys(location_cues)) if location_cues else "not specified"

    return (
        f"Work mode: {mode_str}. Location cues: {location_str}. "
        f"EOR/contract cues: {eor_str}. Visa/sponsorship: {sponsor_str}."
    )
