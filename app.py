"""AI Meeting Summarizer powered by the Groq API.

Supports transcript uploads (.txt, .md, .vtt, .srt), pasted text,
optional audio transcription via Groq Whisper, chunked summarization for
long transcripts, editable action items, and Markdown/JSON export.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import pandas as pd
import streamlit as st
from groq import Groq
from pydantic import BaseModel, Field, ValidationError

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------

DEFAULT_LLM_MODEL = "llama-3.3-70b-versatile"
DEFAULT_WHISPER_MODEL = "whisper-large-v3-turbo"
MAX_CHUNK_CHARS = 18_000
CHUNK_OVERLAP_CHARS = 600
MAX_AUDIO_BYTES = 25 * 1024 * 1024  # 25 MB Groq Whisper upload limit

SYSTEM_PROMPT = """You are an expert executive meeting analyst.
Your task is to analyze the provided meeting transcript and produce a strictly accurate, structured summary in JSON format.

CRITICAL RULES:
1. Return ONLY a valid JSON object matching the exact schema below—no markdown fences, no commentary.
2. NEVER fabricate owners, due dates, decisions, or quotes.
   - If an action item has no explicit owner, set "owner" to "Unassigned".
   - If an action item has no explicit due date/deadline, set "due_date" to "Not specified".
   - Set "priority" to one of: "High", "Medium", "Low".
   - Include a brief verbatim "source_quote" from the transcript supporting each action item (or "Not specified" if unavailable).
3. Keep "executive_summary" to 3-5 concise bullet strings.
4. Use empty lists [] when no topics, decisions, action items, or open questions are present.

Required JSON Schema:
{
  "meeting_title": "string",
  "executive_summary": ["string"],
  "topics": [{"topic": "string", "summary": "string"}],
  "decisions": [{"decision": "string", "context": "string"}],
  "action_items": [
    {
      "task": "string",
      "owner": "string",
      "due_date": "string",
      "priority": "High | Medium | Low",
      "source_quote": "string"
    }
  ],
  "open_questions": ["string"]
}
"""

SYNTHESIS_SYSTEM_PROMPT = """You are an expert executive meeting analyst.
You will receive partial JSON summaries extracted from sequential chunks of a single long meeting transcript.
Merge and deduplicate them into ONE cohesive, strictly accurate JSON object matching the required schema.

CRITICAL RULES:
1. Return ONLY a valid JSON object matching the schema below—no markdown fences, no commentary.
2. Deduplicate repeated topics, decisions, action items, and open questions.
3. NEVER fabricate owners or due dates; keep "Unassigned" and "Not specified" if absent.
4. Keep "executive_summary" to 3-5 concise bullet strings covering the whole meeting.

Required JSON Schema:
{
  "meeting_title": "string",
  "executive_summary": ["string"],
  "topics": [{"topic": "string", "summary": "string"}],
  "decisions": [{"decision": "string", "context": "string"}],
  "action_items": [
    {
      "task": "string",
      "owner": "string",
      "due_date": "string",
      "priority": "High | Medium | Low",
      "source_quote": "string"
    }
  ],
  "open_questions": ["string"]
}
"""

# ---------------------------------------------------------------------------
# Pydantic Data Models
# ---------------------------------------------------------------------------


class TopicItem(BaseModel):
    topic: str = Field(..., description="Short topic title")
    summary: str = Field(..., description="Concise summary of the discussion")


class DecisionItem(BaseModel):
    decision: str = Field(..., description="The decision made")
    context: str = Field(..., description="Brief rationale or context")


class ActionItem(BaseModel):
    task: str = Field(..., description="Actionable task description")
    owner: str = Field(default="Unassigned")
    due_date: str = Field(default="Not specified")
    priority: str = Field(default="Medium")
    source_quote: str = Field(default="Not specified")


class MeetingSummary(BaseModel):
    meeting_title: str = Field(default="Untitled Meeting")
    executive_summary: list[str] = Field(default_factory=list)
    topics: list[TopicItem] = Field(default_factory=list)
    decisions: list[DecisionItem] = Field(default_factory=list)
    action_items: list[ActionItem] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# API Key & Client Utilities
# ---------------------------------------------------------------------------


def get_groq_api_key() -> str | None:
    """Retrieve GROQ_API_KEY from st.secrets with os.getenv fallback."""
    try:
        secret_key = st.secrets.get("GROQ_API_KEY")
        if secret_key and str(secret_key).strip():
            return str(secret_key).strip()
    except Exception:
        # st.secrets may raise if no secrets.toml exists locally
        pass

    env_key = os.getenv("GROQ_API_KEY")
    if env_key and env_key.strip():
        return env_key.strip()
    return None


def get_groq_client() -> Groq | None:
    """Initialize and return a Groq client if an API key is configured."""
    api_key = get_groq_api_key()
    if not api_key:
        st.error(
            "**Missing `GROQ_API_KEY`.** "
            "Add it to `.streamlit/secrets.toml` as `GROQ_API_KEY = \"gsk_...\"` "
            "or set the `GROQ_API_KEY` environment variable."
        )
        return None
    return Groq(api_key=api_key)


# ---------------------------------------------------------------------------
# Transcript Parsing & Chunking
# ---------------------------------------------------------------------------


def clean_subtitle_transcript(raw_text: str, ext: str) -> str:
    """Strip VTT/SRT timestamps, headers, and index lines into clean text."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    if ext not in {".vtt", ".srt"}:
        return text.strip()

    lines: list[str] = []
    timestamp_re = re.compile(
        r"^\d{2}:\d{2}(?::\d{2})?[.,]\d{3}\s*-->\s*\d{2}:\d{2}(?::\d{2})?[.,]\d{3}"
    )
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.upper().startswith("WEBVTT") or stripped.startswith("NOTE"):
            continue
        if stripped.isdigit():
            continue
        if timestamp_re.match(stripped):
            continue
        # Remove basic HTML/VTT cue tags like <v Speaker>
        cleaned = re.sub(r"<[^>]+>", "", stripped).strip()
        if cleaned:
            lines.append(cleaned)
    return "\n".join(lines)


def chunk_transcript(
    text: str,
    max_chars: int = MAX_CHUNK_CHARS,
    overlap: int = CHUNK_OVERLAP_CHARS,
) -> list[str]:
    """Split a long transcript into overlapping chunks respecting line boundaries."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(start + max_chars, length)
        if end < length:
            # Prefer splitting on a newline or sentence boundary
            newline_pos = cleaned.rfind("\n", start + max_chars // 2, end)
            if newline_pos != -1:
                end = newline_pos
            else:
                space_pos = cleaned.rfind(" ", start + max_chars // 2, end)
                if space_pos != -1:
                    end = space_pos

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= length:
            break
        start = max(end - overlap, start + 1)

    return chunks


# ---------------------------------------------------------------------------
# Groq API Calls (Whisper STT & Chat Completions)
# ---------------------------------------------------------------------------


def transcribe_audio_groq(
    client: Groq,
    file_bytes: bytes,
    filename: str,
    model: str = DEFAULT_WHISPER_MODEL,
) -> str:
    """Transcribe an uploaded audio file using Groq's Whisper API."""
    if len(file_bytes) > MAX_AUDIO_BYTES:
        raise ValueError(
            f"Audio file exceeds Groq's 25 MB limit ({len(file_bytes) / (1024 * 1024):.1f} MB)."
        )

    transcription = client.audio.transcriptions.create(
        file=(filename, file_bytes),
        model=model,
        response_format="verbose_json",
    )

    # Prefer timestamped/segmented text if available, otherwise plain text
    segments = getattr(transcription, "segments", None)
    if segments:
        formatted_lines = []
        for seg in segments:
            seg_text = seg.get("text", "").strip() if isinstance(seg, dict) else getattr(seg, "text", "").strip()
            if seg_text:
                formatted_lines.append(seg_text)
        if formatted_lines:
            return "\n".join(formatted_lines)

    return getattr(transcription, "text", "").strip()


def parse_json_fallback(raw_content: str) -> dict[str, Any]:
    """Parse JSON strictly, with a fallback that extracts the outermost JSON object."""
    text = raw_content.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strip markdown code fences if present
    fenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        return json.loads(fenced)
    except json.JSONDecodeError:
        pass

    # Extract substring between first '{' and last '}'
    first_brace = fenced.find("{")
    last_brace = fenced.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        return json.loads(fenced[first_brace : last_brace + 1])

    raise ValueError("Model response did not contain valid JSON.")


def normalize_summary_payload(data: dict[str, Any]) -> MeetingSummary:
    """Validate and normalize parsed JSON into a MeetingSummary model."""
    for item in data.get("action_items", []) or []:
        if not isinstance(item, dict):
            continue
        owner = str(item.get("owner") or "").strip()
        due_date = str(item.get("due_date") or "").strip()
        priority = str(item.get("priority") or "Medium").strip().capitalize()
        source_quote = str(item.get("source_quote") or "").strip()

        item["owner"] = owner if owner else "Unassigned"
        item["due_date"] = due_date if due_date else "Not specified"
        item["priority"] = priority if priority in {"High", "Medium", "Low"} else "Medium"
        item["source_quote"] = source_quote if source_quote else "Not specified"

    try:
        return MeetingSummary.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"Summary JSON failed schema validation: {exc}") from exc


def call_groq_json(
    client: Groq,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
) -> MeetingSummary:
    """Call Groq chat completions with JSON object mode and fallback parsing."""
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    content = response.choices[0].message.content or ""
    parsed = parse_json_fallback(content)
    return normalize_summary_payload(parsed)


def summarize_transcript(
    client: Groq,
    transcript: str,
    model: str,
    temperature: float = 0.2,
) -> tuple[MeetingSummary, int]:
    """Summarize a transcript, automatically chunking and synthesizing if long.

    Returns:
        A tuple of (MeetingSummary, num_chunks_processed).
    """
    chunks = chunk_transcript(transcript)
    if len(chunks) == 1:
        summary = call_groq_json(
            client=client,
            model=model,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=f"Analyze this meeting transcript:\n\n{chunks[0]}",
            temperature=temperature,
        )
        return summary, 1

    partial_summaries: list[dict[str, Any]] = []
    progress_bar = st.progress(0, text=f"Processing {len(chunks)} transcript chunks...")
    for idx, chunk in enumerate(chunks, start=1):
        progress_bar.progress(
            (idx - 1) / (len(chunks) + 1),
            text=f"Summarizing chunk {idx} of {len(chunks)}...",
        )
        partial = call_groq_json(
            client=client,
            model=model,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=(
                f"This is chunk {idx} of {len(chunks)} from a single meeting transcript. "
                f"Extract all relevant details from this chunk:\n\n{chunk}"
            ),
            temperature=temperature,
        )
        partial_summaries.append(partial.model_dump())

    progress_bar.progress(
        len(chunks) / (len(chunks) + 1),
        text="Synthesizing final meeting summary...",
    )
    merged = call_groq_json(
        client=client,
        model=model,
        system_prompt=SYNTHESIS_SYSTEM_PROMPT,
        user_prompt=(
            "Merge these partial JSON summaries into one final summary:\n\n"
            + json.dumps(partial_summaries, indent=2)
        ),
        temperature=temperature,
    )
    progress_bar.empty()
    return merged, len(chunks)


# ---------------------------------------------------------------------------
# Export Formatters
# ---------------------------------------------------------------------------


def build_summary_dict_with_edits(
    summary: MeetingSummary,
    action_items_df: pd.DataFrame,
) -> dict[str, Any]:
    """Combine the MeetingSummary object with any user edits in the action items table."""
    data = summary.model_dump()
    if action_items_df is not None and not action_items_df.empty:
        records = action_items_df.fillna("").to_dict(orient="records")
        cleaned_records = []
        for row in records:
            if not str(row.get("task", "")).strip():
                continue
            cleaned_records.append(
                {
                    "task": str(row.get("task", "")).strip(),
                    "owner": str(row.get("owner", "")).strip() or "Unassigned",
                    "due_date": str(row.get("due_date", "")).strip() or "Not specified",
                    "priority": str(row.get("priority", "Medium")).strip() or "Medium",
                    "source_quote": str(row.get("source_quote", "")).strip() or "Not specified",
                }
            )
        data["action_items"] = cleaned_records
    else:
        data["action_items"] = []
    return data


def render_markdown_export(data: dict[str, Any]) -> str:
    """Format the structured summary dictionary as clean Markdown."""
    lines: list[str] = [f"# {data.get('meeting_title', 'Untitled Meeting')}", ""]

    lines.append("## Executive Summary")
    exec_summary = data.get("executive_summary", [])
    if exec_summary:
        for bullet in exec_summary:
            lines.append(f"- {bullet}")
    else:
        lines.append("- Not specified")
    lines.append("")

    lines.append("## Key Topics")
    topics = data.get("topics", [])
    if topics:
        for item in topics:
            lines.append(f"### {item.get('topic', 'Topic')}")
            lines.append(item.get("summary", ""))
            lines.append("")
    else:
        lines.append("_No distinct topics extracted._\n")

    lines.append("## Decisions")
    decisions = data.get("decisions", [])
    if decisions:
        for item in decisions:
            lines.append(f"- **{item.get('decision', '')}** — {item.get('context', '')}")
    else:
        lines.append("_No formal decisions recorded._")
    lines.append("")

    lines.append("## Action Items")
    actions = data.get("action_items", [])
    if actions:
        lines.append("| Task | Owner | Due Date | Priority | Source Quote |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for item in actions:
            task = str(item.get("task", "")).replace("|", "\\|")
            owner = str(item.get("owner", "Unassigned")).replace("|", "\\|")
            due = str(item.get("due_date", "Not specified")).replace("|", "\\|")
            priority = str(item.get("priority", "Medium")).replace("|", "\\|")
            quote = str(item.get("source_quote", "Not specified")).replace("|", "\\|")
            lines.append(f"| {task} | {owner} | {due} | {priority} | {quote} |")
    else:
        lines.append("_No action items assigned._")
    lines.append("")

    lines.append("## Open Questions")
    questions = data.get("open_questions", [])
    if questions:
        for q in questions:
            lines.append(f"- {q}")
    else:
        lines.append("_No open questions recorded._")
    lines.append("")

    return "\n".join(lines)


def slugify_filename(title: str) -> str:
    """Create a filesystem-safe filename stem from the meeting title."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", title.lower()).strip("_")
    return slug[:60] or "meeting_summary"


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------


def init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    if "transcript" not in st.session_state:
        st.session_state.transcript = ""
    if "summary" not in st.session_state:
        st.session_state.summary = None
    if "action_items_df" not in st.session_state:
        st.session_state.action_items_df = pd.DataFrame(
            columns=["task", "owner", "due_date", "priority", "source_quote"]
        )
    if "chunks_processed" not in st.session_state:
        st.session_state.chunks_processed = 0


# ---------------------------------------------------------------------------
# Main Streamlit UI
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="AI Meeting Summarizer (Groq)",
        page_icon="📝",
        layout="wide",
    )
    init_session_state()

    # Sidebar Configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        model_name = st.text_input(
            "Groq LLM Model",
            value=DEFAULT_LLM_MODEL,
            help="Any Groq chat completion model supporting JSON output.",
        ).strip() or DEFAULT_LLM_MODEL

        whisper_model = st.text_input(
            "Groq Whisper Model",
            value=DEFAULT_WHISPER_MODEL,
            help="Used only for optional audio transcription.",
        ).strip() or DEFAULT_WHISPER_MODEL

        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=0.2,
            step=0.05,
            help="Lower values produce more deterministic, faithful summaries.",
        )

        st.divider()
        api_key_present = bool(get_groq_api_key())
        if api_key_present:
            st.success("`GROQ_API_KEY` detected.")
        else:
            st.error("`GROQ_API_KEY` missing.")

        if st.button("Clear Workspace", use_container_width=True):
            st.session_state.transcript = ""
            st.session_state.summary = None
            st.session_state.action_items_df = pd.DataFrame(
                columns=["task", "owner", "due_date", "priority", "source_quote"]
            )
            st.session_state.chunks_processed = 0
            st.rerun()

    st.title("📝 AI Meeting Summarizer")
    st.caption(
        "Upload a transcript, paste notes, or transcribe meeting audio via Groq to generate "
        "structured summaries, editable action items, and automation-ready exports."
    )

    # Input Tabs
    tab_upload, tab_paste, tab_audio = st.tabs(
        ["📄 Upload Transcript", "✍️ Paste Text", "🎙️ Upload Audio"]
    )

    with tab_upload:
        uploaded_transcript = st.file_uploader(
            "Upload a transcript file (.txt, .md, .vtt, .srt)",
            type=["txt", "md", "vtt", "srt"],
        )
        if uploaded_transcript is not None:
            if st.button("Load Uploaded Transcript", type="secondary"):
                try:
                    raw = uploaded_transcript.read().decode("utf-8", errors="replace")
                    ext = os.path.splitext(uploaded_transcript.name)[1].lower()
                    st.session_state.transcript = clean_subtitle_transcript(raw, ext)
                    st.success(
                        f"Loaded `{uploaded_transcript.name}` "
                        f"({len(st.session_state.transcript):,} characters)."
                    )
                except Exception as exc:
                    st.error(f"Failed to read uploaded file: {exc}")

    with tab_paste:
        pasted_text = st.text_area(
            "Paste raw meeting transcript or notes",
            height=200,
            placeholder="[00:00] Alex: Welcome everyone. Today we need to finalize the Q3 launch date...",
        )
        if st.button("Use Pasted Text", type="secondary"):
            if pasted_text.strip():
                st.session_state.transcript = pasted_text.strip()
                st.success(f"Loaded pasted transcript ({len(st.session_state.transcript):,} characters).")
            else:
                st.warning("Please paste some text before clicking 'Use Pasted Text'.")

    with tab_audio:
        uploaded_audio = st.file_uploader(
            "Upload meeting audio (.mp3, .wav, .m4a, .webm — max 25 MB)",
            type=["mp3", "wav", "m4a", "webm"],
        )
        if uploaded_audio is not None:
            st.audio(uploaded_audio)
            if st.button("Transcribe Audio with Groq Whisper", type="secondary"):
                client = get_groq_client()
                if client:
                    try:
                        with st.spinner("Transcribing audio via Groq Whisper..."):
                            transcript_text = transcribe_audio_groq(
                                client=client,
                                file_bytes=uploaded_audio.getvalue(),
                                filename=uploaded_audio.name,
                                model=whisper_model,
                            )
                        st.session_state.transcript = transcript_text
                        st.success(
                            f"Transcription complete ({len(transcript_text):,} characters). "
                            "You can review or edit it below before summarizing."
                        )
                    except Exception as exc:
                        st.error(f"Audio transcription failed: {exc}")

    # Active Transcript Preview / Editor & Summarize Action
    st.divider()
    with st.expander("📋 Active Transcript (Review / Edit)", expanded=bool(st.session_state.transcript)):
        st.session_state.transcript = st.text_area(
            "Transcript content used for summarization",
            value=st.session_state.transcript,
            height=220,
            label_visibility="collapsed",
        )
        char_count = len(st.session_state.transcript)
        est_chunks = max(1, (char_count // MAX_CHUNK_CHARS) + (1 if char_count % MAX_CHUNK_CHARS else 0)) if char_count else 0
        st.caption(f"Characters: {char_count:,} | Estimated chunks: {est_chunks}")

    summarize_clicked = st.button(
        "✨ Generate Structured Summary",
        type="primary",
        use_container_width=True,
        disabled=not bool(st.session_state.transcript.strip()),
    )

    if summarize_clicked:
        client = get_groq_client()
        if client:
            try:
                with st.spinner(f"Analyzing transcript with `{model_name}`..."):
                    summary, num_chunks = summarize_transcript(
                        client=client,
                        transcript=st.session_state.transcript,
                        model=model_name,
                        temperature=temperature,
                    )
                st.session_state.summary = summary
                st.session_state.chunks_processed = num_chunks
                st.session_state.action_items_df = pd.DataFrame(
                    [item.model_dump() for item in summary.action_items]
                    if summary.action_items
                    else [],
                    columns=["task", "owner", "due_date", "priority", "source_quote"],
                )
                st.success(
                    f"Summary generated successfully ({num_chunks} "
                    f"{'chunk' if num_chunks == 1 else 'chunks'} processed)."
                )
            except Exception as exc:
                st.error(f"Summarization failed: {exc}")

    # Structured Results Display
    if st.session_state.summary is not None:
        summary: MeetingSummary = st.session_state.summary
        st.divider()
        st.subheader(summary.meeting_title)

        col_summary, col_decisions = st.columns([1.1, 0.9])

        with col_summary:
            st.markdown("### Executive Summary")
            if summary.executive_summary:
                for bullet in summary.executive_summary:
                    st.markdown(f"- {bullet}")
            else:
                st.info("No executive summary bullets returned.")

            st.markdown("### Topics Discussed")
            if summary.topics:
                for item in summary.topics:
                    with st.container(border=True):
                        st.markdown(f"**{item.topic}**")
                        st.write(item.summary)
            else:
                st.caption("No distinct topics extracted.")

        with col_decisions:
            st.markdown("### Decisions")
            if summary.decisions:
                for item in summary.decisions:
                    with st.container(border=True):
                        st.markdown(f"**{item.decision}**")
                        st.caption(item.context)
            else:
                st.caption("No formal decisions recorded.")

            st.markdown("### Open Questions")
            if summary.open_questions:
                for q in summary.open_questions:
                    st.markdown(f"- {q}")
            else:
                st.caption("No open questions recorded.")

        st.markdown("### Action Items (Editable)")
        edited_df = st.data_editor(
            st.session_state.action_items_df,
            num_rows="dynamic",
            use_container_width=True,
            column_config={
                "task": st.column_config.TextColumn("Task", width="large", required=True),
                "owner": st.column_config.TextColumn("Owner", width="small", default="Unassigned"),
                "due_date": st.column_config.TextColumn("Due Date", width="small", default="Not specified"),
                "priority": st.column_config.SelectboxColumn(
                    "Priority",
                    options=["High", "Medium", "Low"],
                    default="Medium",
                    width="small",
                ),
                "source_quote": st.column_config.TextColumn("Source Quote", width="large"),
            },
            key="action_items_editor",
        )
        st.session_state.action_items_df = edited_df

        # Export Buttons
        export_payload = build_summary_dict_with_edits(summary, edited_df)
        md_content = render_markdown_export(export_payload)
        json_content = json.dumps(export_payload, indent=2, ensure_ascii=False)
        file_stem = slugify_filename(summary.meeting_title)

        st.divider()
        st.markdown("### Export for Automation")
        dl_col1, dl_col2, _ = st.columns([1, 1, 2])
        with dl_col1:
            st.download_button(
                label="⬇️ Download Markdown (.md)",
                data=md_content.encode("utf-8"),
                file_name=f"{file_stem}.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with dl_col2:
            st.download_button(
                label="⬇️ Download JSON (.json)",
                data=json_content.encode("utf-8"),
                file_name=f"{file_stem}.json",
                mime="application/json",
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
