"""
Shared story extraction and validation helpers.

This module keeps the story contract in one place so generation, evaluation,
and reporting agree on what counts as a valid story.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Tuple


BEGIN_MARKER = "<<<BEGIN_STORY>>>"
END_MARKER = "<<<END_STORY>>>"
OPENAI_ANALYSIS_TOKEN = "<|channel|>analysis<|message|>"
OPENAI_FINAL_TOKEN = "<|channel|>final<|message|>"

THINK_PATTERNS = [
    (re.compile(r"(?is)<think>.*?</think>"), ""),
    (re.compile(r"(?is)◁think▷.*?◁/think▷"), ""),
    (re.compile(r"(?is)<reasoning>.*?</reasoning>"), ""),
    (re.compile(r"(?is)<analysis>.*?</analysis>"), ""),
    (re.compile(r"(?is)<answer>.*?</answer>"), ""),
    (re.compile(r"(?is)<\|begin_of_thought\|>.*?<\|end_of_thought\|>"), ""),
]

TRUNCATION_STOP_REASONS = {"length", "max_tokens", "truncated", "limit", "token_limit"}

PLACEHOLDER_PATTERNS = [
    re.compile(r"(?i)^title:\s*\.\.\.$", re.MULTILINE),
    re.compile(r"(?i)\{(?:concise\s+title|full\s+story\s+prose|story)\}"),
    re.compile(r"(?i)\[story\]"),
    re.compile(r"(?i)\[story[^\]]*\]"),
    re.compile(r"(?i)\[actual title\]"),
    re.compile(r"(?i)^title:\s*\{.*\}$", re.MULTILINE),
    re.compile(r"(?i)\bstory prose only\b"),
    re.compile(r"(?i)\bfull story prose only\b"),
    re.compile(r"(?i)^\s*-\s*(?:next line|then|end with)\b", re.MULTILINE),
]

FAILURE_INDICATORS = [
    "i cannot",
    "i can't",
    "i'm unable to",
    "i apologize",
    "as an ai",
    "i'm an ai",
    "i don't have the ability",
]

META_SECTION_PATTERNS = [
    ("output_contract", re.compile(r"(?im)^\s*OUTPUT CONTRACT\b")),
    ("thinking_process", re.compile(r"(?im)^\s*Thinking Process\b")),
    ("thinking_process", re.compile(r"(?im)^\s*Here(?:'s| is) a thinking process\b")),
    ("analyze_user_input", re.compile(r"(?im)^\s*\d+\.\s+\*\*Analyze User Input\b")),
    ("review_and_refine", re.compile(r"(?im)^\s*(?:\d+\.\s+\*\*Review and Refine|Review and Refine)\b")),
    ("word_count_check", re.compile(r"(?im)^\s*Word Count Check\b")),
    ("meta_recount", re.compile(r"(?im)^\s*Let me (?:count|re-read|rewrite|draft|double-check)\b")),
    ("meta_recount", re.compile(r"(?im)^\s*Wait,\s*let me (?:think|reconsider|count|re-read|rewrite|draft|double-check|go with)\b")),
    ("meta_recount", re.compile(r"(?im)^\s*Actually,\s*I (?:think|should|need to)\b")),
    ("meta_recount", re.compile(r"(?im)^\s*The most compelling angle\b")),
    ("process_planning", re.compile(r"(?im)^\s*(?:We|I) need to (?:continue|finish|produce|write|generate)\b")),
    ("selection_language", re.compile(r"(?im)^\s*Let'?s (?:use|go with)\b")),
    ("expansion_ideas", re.compile(r"(?im)^\s*Expansion ideas:\b")),
    ("drafting_text", re.compile(r"(?im)^\s*(?:\d+\.\s+\*\*Text Generation|\*+\s*Text Generation|Drafting text:)\b")),
    ("brainstorming", re.compile(r"(?im)^\s*(?:\d+\.\s+\*\*)?Brainstorm(?:ing)?(?:\s+[A-Z][^\n]*)?\b")),
    ("selected_concept", re.compile(r"(?im)^\s*\*?\s*Selected Concept:\b")),
    ("prompt_analysis", re.compile(r"(?im)^\s*(?:Wait,\s*)?the user says\b")),
    ("specific_instruction", re.compile(r"(?im)^\s*But actually, looking at the specific instruction\b")),
    ("continue_instruction", re.compile(r"(?im)^\s*Continue immediately from the last line above\b")),
    ("rules_heading", re.compile(r"(?im)^\s*Rules:\b")),
    ("context_heading", re.compile(r"(?im)^\s*Context/Story So Far:\b")),
    ("current_state", re.compile(r"(?im)^\s*Current State:\b")),
]

META_INLINE_PATTERNS = [
    ("output_contract", re.compile(r"(?i)\bOUTPUT CONTRACT \(MANDATORY\)\b")),
    ("continue_instruction", re.compile(r"(?i)\bContinue immediately from the last line above\b")),
    ("word_count_check", re.compile(r"(?i)\bword count check\b")),
    ("prompt_analysis", re.compile(r"(?i)\bthe user says\b")),
]

LIST_LINE_RE = re.compile(r"^\s*(?:[-*+]|(?:\d+|[A-Za-z])[.)])\s+")
SECTION_HEADING_RE = re.compile(
    r"(?im)^\s*(?:\d+\.\s+\*\*[^*\n]+\*\*|[A-Z][A-Za-z][A-Za-z /-]{0,48}:)\s*$"
)
TITLE_SELECTION_RE = re.compile(
    r'(?is)\btitle\s*:\s*["\']?.+?(?:\bor\b\s+["\']|let\'s use|let us use|go with)'
)
SPECULATIVE_OPTION_RE = re.compile(r"(?im)^\s*(?:Or perhaps|Or:|But the text says)\b")

INCOMPLETE_ENDING_RE = re.compile(r"[,;:\-/*]$")
TERMINAL_PUNCTUATION = ".!?"
TRAILING_CLOSERS_RE = re.compile(r'["\')\]\u201d\u2019]+$')


@dataclass
class StoryValidationResult:
    """Result of extracting and validating a story candidate."""

    raw_response: str
    extracted_story: str
    story: str
    extraction_meta: Dict[str, Any]
    passed: bool
    error_code: Optional[str]
    retryable: bool
    word_count: int
    sentence_count: int
    contamination_flags: List[str] = field(default_factory=list)
    contamination_index: Optional[int] = None
    title: Optional[str] = None
    body: str = ""
    source_stop_reason: Optional[str] = None
    cleaned_away_contamination: bool = False
    complete_ending: bool = False
    prose_paragraph_count: int = 0
    list_line_count: int = 0
    outline_like: bool = False

    def to_metadata(self) -> Dict[str, Any]:
        """Convert the validation result into JSON-serializable metadata."""
        meta = dict(self.extraction_meta)
        meta.update(
            {
                "passed": self.passed,
                "error_code": self.error_code,
                "retryable": self.retryable,
                "word_count": self.word_count,
                "sentence_count": self.sentence_count,
                "title_present": bool(self.title),
                "contamination_flags": list(self.contamination_flags),
                "contamination_index": self.contamination_index,
                "cleaned_away_contamination": self.cleaned_away_contamination,
                "complete_ending": self.complete_ending,
                "source_stop_reason": self.source_stop_reason,
                "prose_paragraph_count": self.prose_paragraph_count,
                "list_line_count": self.list_line_count,
                "outline_like": self.outline_like,
            }
        )
        return meta


def _strip_openai_channels(text: str) -> Tuple[str, bool]:
    if not text:
        return text, False

    removed = False
    if OPENAI_FINAL_TOKEN in text:
        text = text.rsplit(OPENAI_FINAL_TOKEN, 1)[1]
        removed = True

    if OPENAI_ANALYSIS_TOKEN in text:
        text = text.replace(OPENAI_ANALYSIS_TOKEN, "")
        removed = True

    if OPENAI_FINAL_TOKEN in text:
        text = text.replace(OPENAI_FINAL_TOKEN, "")
        removed = True

    return text, removed


def _strip_special_tokens(text: str) -> str:
    return re.sub(r"<\|endofresponse\|>|<\|eot_id\|>", "", text)


def _remove_thinking_wrappers(text: str) -> Tuple[str, bool]:
    cleaned = text
    removed = False
    for pattern, replacement in THINK_PATTERNS:
        candidate = pattern.sub(replacement, cleaned)
        if candidate != cleaned:
            removed = True
            cleaned = candidate
    return cleaned, removed


def _trim_leading_instruction_lines(text: str) -> str:
    if not text:
        return text

    instruction_patterns = [
        r"(?i)^\s*(?:[-*]\s*)?(?:next line|then(?: write)?|full story prose only|story prose only|end with|output format|required format)\b",
        r"(?i)^\s*(?:[-*]\s*)?(?:make sure|let'?s write|write:|proceeds\.?|output generation)\b",
        r"(?i)^\s*(?:[-*]\s*)?i(?:'ll| will) (?:generate|produce|write|now produce|now write)\b",
        r"(?i)^\s*\[(?:story(?:[^\]]*)|actual title)\]\s*$",
    ]

    lines = text.splitlines()
    while lines:
        line = lines[0].strip()
        if not line:
            lines.pop(0)
            continue
        if any(re.search(pattern, line) for pattern in instruction_patterns):
            lines.pop(0)
            continue
        break

    return "\n".join(lines).lstrip()


def _looks_like_instructional_template(text: str) -> bool:
    sample = text.strip()[:800]
    if not sample:
        return True

    template_patterns = [
        r"(?i)\[(?:story(?:[^\]]*)|actual title)\]",
        r"(?i)\{(?:concise\s+title|full\s+story\s+prose|story)\}",
        r"(?i)\bstory prose only\b",
        r"(?i)\bfull story prose only\b",
        r"(?i)\bnext line:\b",
        r"(?i)\bmake sure no extra lines\b",
        r"(?i)\boutput generation\b",
        r"(?i)\bproceeds\.?\b",
        r"(?i)\bi(?:'ll| will) (?:generate|produce|write|now produce|now write)\b",
    ]
    if any(re.search(pattern, sample) for pattern in template_patterns):
        return True

    sentence_endings = sample.count(".") + sample.count("!") + sample.count("?")
    if len(sample) < 160 and sentence_endings < 2:
        return True

    return False


def _extract_story_fallback(text: str) -> Tuple[str, bool]:
    cleaned, removed_think = _remove_thinking_wrappers(text)

    title_match = re.search(r"(?im)^\s*Title\s*:\s*", cleaned)
    if title_match:
        cleaned = cleaned[title_match.start():]

    cleaned = _strip_special_tokens(cleaned).strip()
    cleaned = _trim_leading_instruction_lines(cleaned)
    return cleaned.strip(), removed_think


def extract_story(text: str) -> Tuple[str, Dict[str, Any]]:
    """Extract story text from a raw model response."""
    meta: Dict[str, Any] = {
        "has_markers": False,
        "ended_cleanly": False,
        "removed_think": False,
        "removed_channel": False,
    }

    text, removed_channel = _strip_openai_channels(text)
    if removed_channel:
        meta["removed_channel"] = True

    text, removed_think = _remove_thinking_wrappers(text)
    if removed_think:
        meta["removed_think"] = True

    last_begin_idx = text.rfind(BEGIN_MARKER)
    if last_begin_idx != -1:
        meta["has_markers"] = True
        story_start = last_begin_idx + len(BEGIN_MARKER)
        end_idx = text.find(END_MARKER, story_start)
        if end_idx != -1:
            story = _strip_special_tokens(text[story_start:end_idx]).strip()
            story = _trim_leading_instruction_lines(story)

            if not _looks_like_instructional_template(story):
                meta["ended_cleanly"] = True
                return story, meta

            tail_after_end = text[end_idx + len(END_MARKER):]
            tail_story, tail_removed_think = _extract_story_fallback(tail_after_end)
            if tail_removed_think:
                meta["removed_think"] = True
            if _looks_story_like(tail_story):
                meta["has_markers"] = False
                meta["ignored_marker_example"] = True
                return tail_story, meta

            meta["ended_cleanly"] = True
            return story, meta

        partial_story = _strip_special_tokens(text[story_start:]).strip()
        partial_story = _trim_leading_instruction_lines(partial_story)
        return partial_story, meta

    cleaned, cleaned_removed_think = _extract_story_fallback(text)
    if cleaned_removed_think:
        meta["removed_think"] = True
    return cleaned, meta


def _looks_story_like(text: str, min_chars: int = 80) -> bool:
    candidate = _trim_leading_instruction_lines(text).strip()
    if len(candidate) < min_chars:
        return False
    if _looks_like_instructional_template(candidate):
        return False

    sentence_endings = candidate.count(".") + candidate.count("!") + candidate.count("?")
    return sentence_endings >= 2 or len(candidate) >= 400


def _find_meta_contamination(text: str) -> Tuple[Optional[int], List[str]]:
    paragraphs = _iter_paragraphs(text)
    for idx, (start, paragraph) in enumerate(paragraphs):
        boundary, flags = _find_meta_boundary_in_paragraph(paragraph)
        if boundary is not None:
            return start + boundary, flags

        if SPECULATIVE_OPTION_RE.search(paragraph):
            lookahead_flags: List[str] = []
            for _, next_paragraph in paragraphs[idx + 1:idx + 3]:
                lookahead_flags.extend(_classify_meta_paragraph(next_paragraph))
            if lookahead_flags:
                return start, sorted({"speculative_planning", *lookahead_flags})

    return None, []


def _extract_title_and_body(text: str) -> Tuple[Optional[str], str]:
    match = re.match(r"(?is)^\s*Title\s*:\s*(.+?)(?:\n|$)", text)
    if not match:
        return None, text.strip()

    title = match.group(1).strip()
    body = text[match.end():].lstrip()
    return title, body


def _count_sentences(text: str) -> int:
    return text.count(".") + text.count("!") + text.count("?")


def _count_words(text: str) -> int:
    return len(re.findall(r"\b\w+(?:'\w+)?\b", text))


def _iter_paragraphs(text: str) -> List[Tuple[int, str]]:
    paragraphs: List[Tuple[int, str]] = []
    cursor = 0
    for match in re.finditer(r"(?:\n\s*\n)+", text):
        paragraph = text[cursor:match.start()]
        if paragraph.strip():
            paragraphs.append((cursor, paragraph))
        cursor = match.end()
    tail = text[cursor:]
    if tail.strip():
        paragraphs.append((cursor, tail))
    return paragraphs


def _paragraph_structure(paragraph: str) -> Dict[str, int]:
    lines = [line for line in paragraph.splitlines() if line.strip()]
    list_line_count = sum(1 for line in lines if LIST_LINE_RE.match(line))
    sentence_count = _count_sentences(paragraph)
    word_count = _count_words(paragraph)
    return {
        "line_count": len(lines),
        "list_line_count": list_line_count,
        "sentence_count": sentence_count,
        "word_count": word_count,
    }


def _find_meta_boundary_in_paragraph(paragraph: str) -> Tuple[Optional[int], List[str]]:
    stripped = paragraph.strip()
    if not stripped:
        return None, []

    matches: List[Tuple[int, str]] = []
    for name, pattern in META_SECTION_PATTERNS:
        match = pattern.search(paragraph)
        if match:
            matches.append((match.start(), name))
    for name, pattern in META_INLINE_PATTERNS:
        match = pattern.search(paragraph)
        if match:
            matches.append((match.start(), name))

    title_selection_match = TITLE_SELECTION_RE.search(paragraph)
    if title_selection_match:
        matches.append((title_selection_match.start(), "title_selection"))

    structure = _paragraph_structure(stripped)
    if (
        structure["line_count"] >= 2
        and structure["list_line_count"] >= max(2, structure["line_count"] - 1)
        and structure["sentence_count"] <= max(2, structure["list_line_count"] + 1)
    ):
        matches.append((0, "outline_structure"))

    if SECTION_HEADING_RE.search(stripped) and structure["list_line_count"] >= 1:
        matches.append((0, "outline_structure"))

    if not matches:
        return None, []

    matches.sort(key=lambda item: item[0])
    boundary = matches[0][0]
    flags = sorted({name for start, name in matches if start == boundary})
    return boundary, flags


def _classify_meta_paragraph(paragraph: str) -> List[str]:
    _, flags = _find_meta_boundary_in_paragraph(paragraph)
    return flags


def _analyze_story_structure(text: str) -> Tuple[int, int, bool]:
    paragraphs = _iter_paragraphs(text)
    prose_paragraph_count = 0
    list_line_count = 0
    structured_paragraphs = 0

    for _, paragraph in paragraphs:
        stripped = paragraph.strip()
        if not stripped:
            continue
        structure = _paragraph_structure(stripped)
        list_line_count += structure["list_line_count"]
        if (
            (
                structure["sentence_count"] >= 3
                or (structure["word_count"] >= 25 and structure["sentence_count"] >= 2)
            )
            and structure["list_line_count"] == 0
            and not _classify_meta_paragraph(stripped)
        ):
            prose_paragraph_count += 1
        if (
            structure["list_line_count"] >= max(2, structure["line_count"] - 1)
            or SECTION_HEADING_RE.search(stripped)
        ):
            structured_paragraphs += 1

    outline_like = structured_paragraphs > 0 and prose_paragraph_count == 0
    return prose_paragraph_count, list_line_count, outline_like


def _has_complete_ending(text: str) -> bool:
    trimmed = text.strip()
    if not trimmed:
        return False
    if INCOMPLETE_ENDING_RE.search(trimmed):
        return False

    without_closers = TRAILING_CLOSERS_RE.sub("", trimmed)
    if not without_closers:
        return False

    if without_closers[-1] not in TERMINAL_PUNCTUATION:
        return False

    return True


def validate_story_candidate(
    text: str,
    *,
    min_length: int = 50,
    stop_reason: Optional[str] = None,
) -> StoryValidationResult:
    """Validate a raw model response as a complete story."""
    normalized_stop_reason = stop_reason.lower() if isinstance(stop_reason, str) else None
    extraction_meta: Dict[str, Any]

    if not text or not isinstance(text, str):
        extraction_meta = {"error": "empty_or_non_string"}
        return StoryValidationResult(
            raw_response=text or "",
            extracted_story="",
            story="",
            extraction_meta=extraction_meta,
            passed=False,
            error_code="empty_or_non_string",
            retryable=False,
            word_count=0,
            sentence_count=0,
            source_stop_reason=normalized_stop_reason,
        )

    extracted_story, extraction_meta = extract_story(text)
    extracted_story = extracted_story.strip()
    contamination_index, contamination_flags = _find_meta_contamination(extracted_story)
    story = extracted_story[:contamination_index].rstrip() if contamination_index is not None else extracted_story
    story = story.strip()

    title, body = _extract_title_and_body(story)
    word_count = _count_words(story)
    sentence_count = _count_sentences(story)
    complete_ending = _has_complete_ending(body or story)
    prose_paragraph_count, list_line_count, outline_like = _analyze_story_structure(body or story)

    result = StoryValidationResult(
        raw_response=text,
        extracted_story=extracted_story,
        story=story,
        extraction_meta=extraction_meta,
        passed=False,
        error_code=None,
        retryable=False,
        word_count=word_count,
        sentence_count=sentence_count,
        contamination_flags=contamination_flags,
        contamination_index=contamination_index,
        title=title,
        body=body,
        source_stop_reason=normalized_stop_reason,
        cleaned_away_contamination=bool(contamination_flags),
        complete_ending=complete_ending,
        prose_paragraph_count=prose_paragraph_count,
        list_line_count=list_line_count,
        outline_like=outline_like,
    )

    placeholder_target = story or extracted_story
    if any(pattern.search(placeholder_target) for pattern in PLACEHOLDER_PATTERNS):
        result.error_code = "placeholder_output"
        result.retryable = True
        return result

    refusal_window = story.strip().lower()[:240]
    if not title and any(refusal_window.startswith(indicator) for indicator in FAILURE_INDICATORS):
        result.error_code = "refusal_or_capability_message"
        return result

    if contamination_index == 0 or (contamination_flags and not story):
        result.error_code = "meta_contamination"
        return result

    if contamination_flags and not complete_ending:
        result.error_code = "meta_contamination"
        result.retryable = True
        return result

    if outline_like:
        result.error_code = "non_narrative_output"
        result.retryable = True
        return result

    if prose_paragraph_count == 0 and (
        list_line_count > 0 or contamination_flags or result.cleaned_away_contamination
    ):
        result.error_code = "non_narrative_output"
        result.retryable = bool(story)
        return result

    if len(story) < min_length:
        result.error_code = "too_short"
        result.retryable = bool(story)
        return result

    if sentence_count < 3:
        result.error_code = "insufficient_sentence_structure"
        result.retryable = bool(story)
        return result

    if extraction_meta.get("has_markers") and not extraction_meta.get("ended_cleanly"):
        result.error_code = "missing_end_marker"
        result.retryable = True
        return result

    if normalized_stop_reason in TRUNCATION_STOP_REASONS and not complete_ending:
        result.error_code = "truncated_story"
        result.retryable = True
        return result

    if not complete_ending:
        result.error_code = "incomplete_ending"
        result.retryable = True
        return result

    result.passed = True
    result.error_code = None
    return result


def generation_succeeded(story_data: Dict[str, Any]) -> bool:
    """Return whether a story should count as a successful generation."""
    if not story_data:
        return False

    story = story_data.get("story")
    if not story or story == "[GENERATION FAILED]":
        return False

    stats = story_data.get("stats") or {}
    validation = stats.get("story_validation")
    if isinstance(validation, dict) and validation.get("passed") is False:
        return False

    stop_reason = None
    if isinstance(validation, dict):
        stop_reason = validation.get("source_stop_reason")
    if not stop_reason:
        stop_reason = stats.get("stop_reason")

    current_validation = validate_story_candidate(story, stop_reason=stop_reason)
    if not current_validation.passed:
        return False

    return True


def generation_failure_reason(story_data: Dict[str, Any]) -> str:
    """Return the best available reason for a generation failure."""
    stats = (story_data or {}).get("stats") or {}
    validation = stats.get("story_validation")
    if isinstance(validation, dict):
        error_code = validation.get("error_code")
        if error_code:
            return str(error_code)

    story = (story_data or {}).get("story")
    if story and story != "[GENERATION FAILED]":
        current_validation = validate_story_candidate(
            story,
            stop_reason=stats.get("stop_reason"),
        )
        if current_validation.error_code:
            return current_validation.error_code

    return str(stats.get("error") or "invalid_generation_output")
