#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PATH_RE = re.compile(r"/(?:Users|tmp|var/folders)[^\s`\"'<>]+")
PATCH_FILE_RE = re.compile(r"^\*\*\* (?:Add File|Update File|Delete File|Move to): (.+)$", re.MULTILINE)
COMMIT_RE = re.compile(r"\b[0-9a-f]{7,40}\b")
CD_TARGET_RE = re.compile(r"(?:^|&&|;|\|\|)\s*cd\s+(?:'([^']+)'|\"([^\"]+)\"|([^;&|\n]+))")
MEANINGFUL_USER_PREFIXES = (
    "<subagent_notification>",
    "<environment_context>",
    "# AGENTS.md instructions",
)
STATE_SHORTLIST_MIN = 60
STATE_SHORTLIST_MULTIPLIER = 12
SUBAGENT_HANDOFF_PREFIX = (
    "You are the newly spawned agent. The prior conversation history was forked "
    "from your parent agent."
)


@dataclass
class ToolCall:
    name: str
    call_id: str | None
    arguments: Any
    raw_arguments: str


@dataclass
class LogEvent:
    kind: str
    role: str | None = None
    phase: str | None = None
    text: str | None = None
    tool_call: ToolCall | None = None
    call_id: str | None = None
    output: str | None = None
    session_id: str | None = None
    forked_from_id: str | None = None
    cwd: str | None = None
    agent_nickname: str | None = None
    agent_role: str | None = None


@dataclass
class ParsedLog:
    path: Path
    session_id: str | None
    forked_from_id: str | None
    timestamp: str | None
    cwd: str | None
    agent_nickname: str | None
    agent_role: str | None
    user_messages: list[dict[str, Any]]
    assistant_messages: list[dict[str, Any]]
    tool_calls: list[ToolCall]
    call_outputs: dict[str, str]
    raw_text: str
    full_user_messages: list[dict[str, Any]]
    full_assistant_messages: list[dict[str, Any]]
    full_tool_calls: list[ToolCall]
    full_call_outputs: dict[str, str]
    owned_segment_detected: bool


@dataclass
class ScanResult:
    path: Path
    session_id: str | None
    forked_from_id: str | None
    timestamp: str | None
    cwd: str | None
    agent_nickname: str | None
    agent_role: str | None
    raw_text: str
    full_events: list[LogEvent]
    owned_events: list[LogEvent]
    owned_segment_detected: bool


@dataclass
class LocationInference:
    primary_repo: str | None
    primary_workspace: str | None
    repo_candidates: list[dict[str, Any]]
    workspace_candidates: list[dict[str, Any]]


@dataclass
class IndexedThread:
    rollout_path: str
    cwd: str
    title: str
    first_user_message: str
    updated_at: int
    archived: int


def detect_default_state_db() -> str:
    codex_home = Path.home() / ".codex"
    numbered = sorted(codex_home.glob("state_*.sqlite"))
    if numbered:
        return str(numbered[-1])
    return str(codex_home / "state.sqlite")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Find and extract evidence from Codex rollout/session logs."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--sessions-root",
        default=str(Path.home() / ".codex" / "sessions"),
        help="Root directory containing Codex session JSONL logs.",
    )
    shared.add_argument(
        "--repo",
        help="Absolute repo path or repo hint to score candidate logs.",
    )
    shared.add_argument(
        "--ends-with",
        help="Prefer logs whose final assistant message ends with this text.",
    )
    shared.add_argument(
        "--contains",
        help="Prefer logs whose raw content contains this text.",
    )
    shared.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Maximum number of candidates or rows to print.",
    )
    shared.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON instead of human-readable text.",
    )
    shared.add_argument(
        "--state-db",
        default=detect_default_state_db(),
        help="Optional Codex state SQLite DB used as a shortlist index before JSONL parsing.",
    )
    shared.add_argument(
        "--no-state-index",
        action="store_true",
        help="Disable the SQLite shortlist index and scan JSONL logs directly.",
    )

    find_parser = subparsers.add_parser(
        "find", parents=[shared], help="Find likely rollout logs."
    )
    find_parser.add_argument(
        "--all",
        action="store_true",
        help="Show the best matches even when they score 0.",
    )

    extract_parser = subparsers.add_parser(
        "extract", help="Extract structured evidence from a known rollout log."
    )
    extract_parser.add_argument("--log", required=True, help="Path to a JSONL rollout log.")
    extract_parser.add_argument(
        "--sessions-root",
        default=str(Path.home() / ".codex" / "sessions"),
        help="Root directory containing Codex session JSONL logs for child-rollout resolution.",
    )
    extract_parser.add_argument(
        "--state-db",
        default=detect_default_state_db(),
        help="Optional Codex state SQLite DB used to resolve child rollout paths by thread id.",
    )
    extract_parser.add_argument(
        "--max-commands",
        type=int,
        default=12,
        help="How many recent exec commands to include.",
    )
    extract_parser.add_argument(
        "--max-messages",
        type=int,
        default=6,
        help="How many recent user messages to include.",
    )
    extract_parser.add_argument(
        "--max-paths",
        type=int,
        default=16,
        help="How many referenced file paths to include.",
    )
    extract_parser.add_argument(
        "--max-subagents",
        type=int,
        default=8,
        help="How many descendant subagent summaries to include.",
    )
    extract_parser.add_argument(
        "--subagent-depth",
        type=int,
        default=2,
        help="How many rollout-tree levels of subagents to traverse.",
    )
    extract_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON instead of human-readable text.",
    )

    prepare_parser = subparsers.add_parser(
        "prepare",
        parents=[shared],
        help="Find the best candidate and extract a continuation packet.",
    )
    prepare_parser.add_argument(
        "--max-commands",
        type=int,
        default=12,
        help="How many recent exec commands to include.",
    )
    prepare_parser.add_argument(
        "--max-messages",
        type=int,
        default=6,
        help="How many recent user messages to include.",
    )
    prepare_parser.add_argument(
        "--max-paths",
        type=int,
        default=16,
        help="How many referenced file paths to include.",
    )
    prepare_parser.add_argument(
        "--max-subagents",
        type=int,
        default=8,
        help="How many descendant subagent summaries to include.",
    )
    prepare_parser.add_argument(
        "--subagent-depth",
        type=int,
        default=2,
        help="How many rollout-tree levels of subagents to traverse.",
    )

    return parser.parse_args()


def flatten_content(content: Any) -> str:
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        if isinstance(text, str) and text.strip():
            parts.append(text.strip())
    return "\n".join(parts)


def json_maybe(raw: Any) -> Any:
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def unique_nonempty(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        stripped = value.strip()
        if not stripped or stripped in seen:
            continue
        seen.add(stripped)
        result.append(stripped)
    return result


def is_subagent_handoff_output(value: str) -> bool:
    return value.strip().startswith(SUBAGENT_HANDOFF_PREFIX)


def build_views_from_events(
    events: list[LogEvent],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[ToolCall], dict[str, str]]:
    user_messages: list[dict[str, Any]] = []
    assistant_messages: list[dict[str, Any]] = []
    tool_calls: list[ToolCall] = []
    call_outputs: dict[str, str] = {}

    for event in events:
        if event.kind == "message":
            item = {"text": event.text or "", "phase": event.phase}
            if event.role == "user" and event.text:
                user_messages.append(item)
            elif event.role == "assistant" and event.text:
                assistant_messages.append(item)
        elif event.kind == "tool_call" and event.tool_call is not None:
            tool_calls.append(event.tool_call)
        elif event.kind == "tool_output" and event.call_id:
            call_outputs[event.call_id] = event.output or ""

    return user_messages, assistant_messages, tool_calls, call_outputs


def common_prefix_length(left: list[LogEvent], right: list[LogEvent]) -> int:
    matched = 0
    for left_event, right_event in zip(left, right, strict=False):
        if left_event != right_event:
            break
        matched += 1
    return matched


def infer_owned_event_start_from_parent(
    child_events: list[LogEvent],
    parent_events: list[LogEvent],
) -> int | None:
    if not child_events or not parent_events:
        return None

    best_prefix = 0
    best_start: int | None = None
    max_offset = min(8, len(child_events))
    for offset in range(max_offset):
        prefix = common_prefix_length(child_events[offset:], parent_events)
        if prefix > best_prefix:
            best_prefix = prefix
            best_start = offset + prefix

    if best_prefix < 2 or best_start is None:
        return None
    return best_start


def scan_log(path: Path) -> ScanResult:
    full_events: list[LogEvent] = []
    owned_events: list[LogEvent] = []
    session_id: str | None = None
    forked_from_id: str | None = None
    timestamp: str | None = None
    cwd: str | None = None
    agent_nickname: str | None = None
    agent_role: str | None = None
    raw_lines: list[str] = []
    owned_segment_open = True
    owned_segment_detected = False

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            raw_lines.append(line)
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            record_type = record.get("type")
            payload = record.get("payload", {})

            if record_type == "session_meta":
                event = LogEvent(
                    kind="session_meta",
                    session_id=payload.get("id"),
                    forked_from_id=payload.get("forked_from_id"),
                    cwd=payload.get("cwd"),
                    agent_nickname=payload.get("agent_nickname"),
                    agent_role=payload.get("agent_role"),
                )
                full_events.append(event)
                if session_id is None:
                    session_id = payload.get("id")
                    forked_from_id = payload.get("forked_from_id")
                    timestamp = payload.get("timestamp") or record.get("timestamp")
                    cwd = payload.get("cwd")
                    agent_nickname = payload.get("agent_nickname")
                    agent_role = payload.get("agent_role")
                    owned_segment_open = not bool(forked_from_id)
                if owned_segment_open:
                    owned_events.append(event)
                continue

            if record_type == "response_item":
                payload_type = payload.get("type")
                if payload_type == "message":
                    text = flatten_content(payload.get("content"))
                    role = payload.get("role")
                    event = LogEvent(
                        kind="message",
                        role=role if isinstance(role, str) else None,
                        phase=payload.get("phase"),
                        text=text,
                    )
                    if role == "user" and text:
                        full_events.append(event)
                        if owned_segment_open:
                            owned_events.append(event)
                    elif role == "assistant" and text:
                        full_events.append(event)
                        if owned_segment_open:
                            owned_events.append(event)
                elif payload_type == "function_call":
                    raw_arguments = payload.get("arguments", "")
                    call = ToolCall(
                        name=payload.get("name", ""),
                        call_id=payload.get("call_id"),
                        arguments=json_maybe(raw_arguments),
                        raw_arguments=raw_arguments if isinstance(raw_arguments, str) else "",
                    )
                    event = LogEvent(kind="tool_call", tool_call=call)
                    full_events.append(event)
                    if owned_segment_open:
                        owned_events.append(event)
                elif payload_type == "function_call_output":
                    call_id = payload.get("call_id")
                    output = str(payload.get("output", ""))
                    event = LogEvent(
                        kind="tool_output",
                        call_id=call_id if isinstance(call_id, str) else None,
                        output=output,
                    )
                    full_events.append(event)
                    if owned_segment_open:
                        owned_events.append(event)
                    if not owned_segment_open and is_subagent_handoff_output(output):
                        owned_segment_open = True
                        owned_segment_detected = True
                continue

            if record_type == "event_msg":
                event_type = payload.get("type")
                if event_type == "agent_message":
                    message = str(payload.get("message", "")).strip()
                    if message:
                        event = LogEvent(
                            kind="message",
                            role="assistant",
                            phase=payload.get("phase"),
                            text=message,
                        )
                        full_events.append(event)
                        if owned_segment_open:
                            owned_events.append(event)
                elif event_type == "user_message":
                    message = str(payload.get("message", "")).strip()
                    if message:
                        event = LogEvent(kind="message", role="user", phase=None, text=message)
                        full_events.append(event)
                        if owned_segment_open:
                            owned_events.append(event)

    return ScanResult(
        path=path,
        session_id=session_id,
        forked_from_id=forked_from_id,
        timestamp=timestamp,
        cwd=cwd,
        agent_nickname=agent_nickname,
        agent_role=agent_role,
        raw_text="".join(raw_lines),
        full_events=full_events,
        owned_events=owned_events,
        owned_segment_detected=owned_segment_detected,
    )


def parse_log(
    path: Path,
    *,
    sessions_root: Path | None = None,
    state_db: Path | None = None,
    parent_cache: dict[str, Path | None] | None = None,
) -> ParsedLog:
    scanned = scan_log(path)
    effective_events = scanned.full_events
    owned_segment_detected = scanned.owned_segment_detected

    if scanned.forked_from_id and scanned.owned_segment_detected:
        effective_events = scanned.owned_events
    elif scanned.forked_from_id and sessions_root is not None and state_db is not None:
        cache = parent_cache if parent_cache is not None else {}
        parent_path = resolve_rollout_path_for_thread(
            scanned.forked_from_id,
            sessions_root=sessions_root,
            state_db=state_db,
            cache=cache,
        )
        if parent_path is not None and parent_path.resolve(strict=False) != path.resolve(strict=False):
            parent_scanned = scan_log(parent_path)
            fallback_start = infer_owned_event_start_from_parent(
                scanned.full_events,
                parent_scanned.full_events,
            )
            if fallback_start is not None:
                effective_events = scanned.full_events[fallback_start:]
                owned_segment_detected = True

    user_messages, assistant_messages, tool_calls, call_outputs = build_views_from_events(
        effective_events
    )
    full_user_messages, full_assistant_messages, full_tool_calls, full_call_outputs = (
        build_views_from_events(scanned.full_events)
    )

    return ParsedLog(
        path=path,
        session_id=scanned.session_id,
        forked_from_id=scanned.forked_from_id,
        timestamp=scanned.timestamp,
        cwd=scanned.cwd,
        agent_nickname=scanned.agent_nickname,
        agent_role=scanned.agent_role,
        user_messages=user_messages,
        assistant_messages=assistant_messages,
        tool_calls=tool_calls,
        call_outputs=call_outputs,
        raw_text=scanned.raw_text,
        full_user_messages=full_user_messages,
        full_assistant_messages=full_assistant_messages,
        full_tool_calls=full_tool_calls,
        full_call_outputs=full_call_outputs,
        owned_segment_detected=owned_segment_detected,
    )


def parse_subagent_notification(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if not (
        stripped.startswith("<subagent_notification>")
        and stripped.endswith("</subagent_notification>")
    ):
        return None
    inner = stripped[len("<subagent_notification>") : -len("</subagent_notification>")].strip()
    parsed = json_maybe(inner)
    return parsed if isinstance(parsed, dict) else None


def extract_subagent_status(notification: dict[str, Any]) -> tuple[str | None, str | None]:
    status = notification.get("status")
    if not isinstance(status, dict) or not status:
        return None, None
    key, value = next(iter(status.items()))
    summary = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
    return str(key), summary


def discover_subagents(parsed: ParsedLog) -> list[dict[str, Any]]:
    entries: dict[str, dict[str, Any]] = {}

    for call in parsed.tool_calls:
        if call.name != "spawn_agent" or not isinstance(call.arguments, dict):
            continue
        output = json_maybe(parsed.call_outputs.get(call.call_id or "", ""))
        if not isinstance(output, dict):
            continue
        agent_id = output.get("agent_id")
        if not isinstance(agent_id, str) or not agent_id.strip():
            continue
        entry = entries.setdefault(agent_id, {"agent_id": agent_id})
        nickname = output.get("nickname")
        agent_type = call.arguments.get("agent_type")
        task = call.arguments.get("message")
        if isinstance(nickname, str) and nickname.strip():
            entry["nickname"] = nickname.strip()
        if isinstance(agent_type, str) and agent_type.strip():
            entry["agent_type"] = agent_type.strip()
        if isinstance(task, str) and task.strip():
            entry["task"] = task.strip()

    for item in parsed.user_messages:
        notification = parse_subagent_notification(item.get("text", ""))
        if not notification:
            continue
        agent_id = notification.get("agent_id")
        if not isinstance(agent_id, str) or not agent_id.strip():
            continue
        entry = entries.setdefault(agent_id, {"agent_id": agent_id})
        status, summary = extract_subagent_status(notification)
        if status:
            entry["status"] = status
        if summary:
            entry["status_summary"] = summary

    return list(entries.values())


def parse_timestamp(value: str | None) -> datetime:
    if not value:
        return datetime.fromtimestamp(0, tz=timezone.utc)
    cleaned = value.replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(cleaned)
    except ValueError:
        return datetime.fromtimestamp(0, tz=timezone.utc)


def select_final_assistant_message(messages: list[dict[str, Any]]) -> str:
    final_candidates = [m["text"] for m in messages if m.get("phase") == "final_answer" and m.get("text")]
    if final_candidates:
        return unique_nonempty(final_candidates)[-1]
    all_messages = unique_nonempty([m.get("text", "") for m in messages])
    return all_messages[-1] if all_messages else ""


def extract_paths(text: str) -> list[str]:
    results: list[str] = []
    for match in PATH_RE.findall(text):
        cleaned = match.rstrip(").,:;")
        results.append(cleaned)
    return results


def extract_commit_hashes(text: str) -> list[str]:
    return unique_nonempty(
        value for value in COMMIT_RE.findall(text) if re.search(r"[a-f]", value)
    )


def parse_patch_files(patch_text: str) -> list[str]:
    return unique_nonempty(PATCH_FILE_RE.findall(patch_text))


def state_shortlist_size(limit: int) -> int:
    return max(limit * STATE_SHORTLIST_MULTIPLIER, STATE_SHORTLIST_MIN)


def discover_ssot_files(
    primary_repo: str | None,
    primary_workspace: str | None,
    cwd: str | None = None,
) -> list[str]:
    search_dirs: list[Path] = []
    seen_dirs: set[str] = set()

    def add_dir(path_value: Path | None) -> None:
        if path_value is None:
            return
        resolved = path_value.resolve(strict=False)
        key = str(resolved)
        if key in seen_dirs:
            return
        seen_dirs.add(key)
        search_dirs.append(resolved)

    workspace_path = Path(primary_workspace).resolve(strict=False) if primary_workspace else None
    repo_path = Path(primary_repo).resolve(strict=False) if primary_repo else None
    cwd_path = Path(cwd).resolve(strict=False) if cwd else None

    if workspace_path is not None:
        add_dir(workspace_path)

    if repo_path is not None:
        if workspace_path is not None:
            try:
                rel = repo_path.relative_to(workspace_path)
                current = workspace_path
                for part in rel.parts:
                    current = current / part
                    add_dir(current)
            except ValueError:
                add_dir(repo_path)
        else:
            add_dir(repo_path)

    if cwd_path is not None and repo_path is not None:
        try:
            rel = cwd_path.relative_to(repo_path)
            current = repo_path
            for part in rel.parts:
                current = current / part
                add_dir(current)
        except ValueError:
            pass
    elif cwd_path is not None and repo_path is None:
        add_dir(cwd_path)

    found: list[str] = []
    for directory in search_dirs:
        if not directory.exists() or not directory.is_dir():
            continue
        for name in ("AGENTS.md", "NORTHSTAR.md", "SPEC.md"):
            candidate = directory / name
            if candidate.exists():
                found.append(str(candidate.resolve(strict=False)))

    return unique_nonempty(found)


def infer_workspace_from_repo(repo_root: str) -> str:
    path = Path(repo_root)
    parts = path.parts
    if len(parts) >= 4 and parts[1] == "Users":
        return str(Path(*parts[:4]))
    if len(parts) >= 4 and parts[1] == "home":
        return str(Path(*parts[:4]))
    if path.parent == path:
        return str(path)
    return str(path.parent)


def normalize_path(value: str, workdir: str | None = None) -> str | None:
    cleaned = value.strip().strip("\"'").rstrip(").,:;")
    if not cleaned or any(token in cleaned for token in ("$", "*", "?", "{", "}")):
        return None
    path = Path(cleaned).expanduser()
    if not path.is_absolute():
        if not workdir:
            return None
        path = Path(workdir).expanduser() / path
    return str(path.resolve(strict=False))


def extract_command_paths(cmd: str, workdir: str | None) -> list[str]:
    results: list[str] = []
    if workdir:
        normalized = normalize_path(workdir)
        if normalized:
            results.append(normalized)
    for value in PATH_RE.findall(cmd):
        normalized = normalize_path(value)
        if normalized:
            results.append(normalized)
    for match in CD_TARGET_RE.finditer(cmd):
        raw_target = next((group for group in match.groups() if group), "")
        normalized = normalize_path(raw_target, workdir)
        if normalized:
            results.append(normalized)
    return unique_nonempty(results)


def infer_git_root(path_str: str, cache: dict[str, str | None]) -> str | None:
    if path_str in cache:
        return cache[path_str]

    path = Path(path_str)
    current = path if path.is_dir() else path.parent
    if not current.exists():
        existing_parent = next((parent for parent in [current, *current.parents] if parent.exists()), None)
        current = existing_parent or current

    for candidate in [current, *current.parents]:
        git_dir = candidate / ".git"
        if git_dir.exists():
            resolved = str(candidate.resolve(strict=False))
            cache[path_str] = resolved
            return resolved

    cache[path_str] = None
    return None


def score_thread_metadata(
    thread: IndexedThread,
    repo: str | None,
    contains: str | None,
) -> tuple[int, list[str]]:
    score = 0
    reasons: list[str] = []
    haystacks = {
        "cwd": thread.cwd.lower(),
        "rollout_path": thread.rollout_path.lower(),
        "title": thread.title.lower(),
        "first_user_message": thread.first_user_message.lower(),
    }
    combined = " ".join(haystacks.values())

    if repo:
        repo_text = repo.strip()
        repo_lower = repo_text.lower()
        repo_name = Path(repo_text).name.lower()
        if repo_lower and (repo_lower in haystacks["cwd"] or repo_lower in haystacks["rollout_path"]):
            score += 180
            reasons.append(f"state index matched repo path: {repo_text}")
        elif repo_lower and repo_lower in combined:
            score += 120
            reasons.append(f"state index mentioned repo hint: {repo_text}")
        elif repo_name and repo_name in combined:
            score += 40
            reasons.append(f"state index matched repo basename: {repo_name}")

    if contains:
        needle = contains.strip()
        needle_lower = needle.lower()
        if needle_lower and (
            needle_lower in haystacks["title"] or needle_lower in haystacks["first_user_message"]
        ):
            score += 90
            reasons.append(f"state index matched text in title/user message: {needle}")
        elif needle_lower and needle_lower in combined:
            score += 50
            reasons.append(f"state index matched text: {needle}")

    if not thread.archived:
        score += 5

    return score, reasons


def shortlist_logs_from_state_db(
    state_db: Path,
    repo: str | None,
    contains: str | None,
    limit: int,
) -> list[Path]:
    if not state_db.exists():
        return []

    shortlist_size = state_shortlist_size(limit)
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(str(state_db))
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT rollout_path, cwd, title, first_user_message, updated_at, archived
            FROM threads
            WHERE rollout_path IS NOT NULL AND rollout_path != ''
            ORDER BY updated_at DESC
            """
        ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        if conn is not None:
            conn.close()

    ranked: list[tuple[int, int, Path]] = []
    for row in rows:
        thread = IndexedThread(
            rollout_path=str(row["rollout_path"]),
            cwd=str(row["cwd"] or ""),
            title=str(row["title"] or ""),
            first_user_message=str(row["first_user_message"] or ""),
            updated_at=int(row["updated_at"] or 0),
            archived=int(row["archived"] or 0),
        )
        path = Path(thread.rollout_path).expanduser()
        if not path.exists():
            continue
        score, _ = score_thread_metadata(thread, repo, contains)
        ranked.append((score, thread.updated_at, path))

    if repo or contains:
        matching = [item for item in ranked if item[0] > 0]
        ranked = matching if matching else ranked

    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [path for _, _, path in ranked[:shortlist_size]]


def is_git_command(cmd: str) -> bool:
    stripped = cmd.strip()
    return (
        stripped.startswith("git ")
        or "&& git " in cmd
        or "; git " in cmd
        or "|| git " in cmd
    )


def emits_commit_hashes(cmd: str) -> bool:
    lowered = cmd.lower()
    return any(
        needle in lowered
        for needle in ("git log", "git commit", "git rev-parse", "git show")
    )


def is_bd_command(cmd: str) -> bool:
    stripped = cmd.strip()
    return (
        stripped.startswith("bd ")
        or stripped.startswith("~/.local/bin/bd ")
        or stripped.startswith("/Users/") and "/bd " in stripped.splitlines()[0]
        or "&& bd " in cmd
        or "; bd " in cmd
        or "|| bd " in cmd
        or "&& ~/.local/bin/bd " in cmd
        or "; ~/.local/bin/bd " in cmd
        or "|| ~/.local/bin/bd " in cmd
    )


def meaningful_user_messages(messages: list[dict[str, Any]]) -> list[str]:
    result: list[str] = []
    for item in messages:
        text = item.get("text", "").strip()
        if not text:
            continue
        if text.startswith(MEANINGFUL_USER_PREFIXES):
            continue
        if text.startswith("<") and text.endswith(">"):
            continue
        result.append(text)
    return unique_nonempty(result)


def collect_log_activity(
    parsed: ParsedLog,
    *,
    final_assistant_message: str,
    user_messages: list[str],
) -> dict[str, list[Any]]:
    exec_commands: list[dict[str, Any]] = []
    beads_commands: list[dict[str, Any]] = []
    apply_patch_files: list[str] = []
    referenced_paths: list[str] = []
    commit_hashes: list[str] = []

    for call in parsed.tool_calls:
        if call.name == "exec_command" and isinstance(call.arguments, dict):
            cmd = str(call.arguments.get("cmd", "")).strip()
            workdir = call.arguments.get("workdir")
            output = parsed.call_outputs.get(call.call_id or "", "")
            row = {
                "cmd": cmd,
                "workdir": workdir,
                "call_id": call.call_id,
            }
            exec_commands.append(row)
            if is_bd_command(cmd):
                beads_commands.append(row)
            referenced_paths.extend(extract_paths(cmd))
            if isinstance(workdir, str):
                referenced_paths.extend(extract_paths(workdir))
            if is_git_command(cmd) and emits_commit_hashes(cmd):
                commit_hashes.extend(extract_commit_hashes(output))
        elif call.name == "apply_patch":
            apply_patch_files.extend(parse_patch_files(call.raw_arguments))

    commit_lines = [
        line
        for line in final_assistant_message.splitlines()
        if re.search(r"\b(commit|checkpoint|git)\b", line, re.IGNORECASE)
    ]
    for text in [final_assistant_message, *user_messages]:
        referenced_paths.extend(extract_paths(text))
    for line in commit_lines:
        commit_hashes.extend(extract_commit_hashes(line))

    return {
        "exec_commands": exec_commands,
        "beads_commands": beads_commands,
        "apply_patch_files": unique_nonempty(apply_patch_files),
        "referenced_paths": unique_nonempty(referenced_paths),
        "commit_hashes": unique_nonempty(commit_hashes),
    }


def resolve_rollout_path_for_thread(
    thread_id: str,
    *,
    sessions_root: Path,
    state_db: Path,
    cache: dict[str, Path | None],
) -> Path | None:
    if thread_id in cache:
        return cache[thread_id]

    result: Path | None = None
    if state_db.exists():
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(str(state_db))
            row = conn.execute(
                "SELECT rollout_path FROM threads WHERE id = ? LIMIT 1",
                (thread_id,),
            ).fetchone()
            if row and row[0]:
                candidate = Path(str(row[0])).expanduser()
                if candidate.exists():
                    result = candidate
        except sqlite3.Error:
            result = None
        finally:
            if conn is not None:
                conn.close()

    if result is None and sessions_root.exists():
        matches = sorted(
            sessions_root.rglob(f"*{thread_id}*.jsonl"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        result = matches[0] if matches else None

    cache[thread_id] = result
    return result


def summarize_subagent_activity(
    subagent: dict[str, Any],
    *,
    child_parsed: ParsedLog | None,
    rollout_path: Path | None,
    depth: int,
) -> dict[str, Any]:
    final_message = (
        select_final_assistant_message(child_parsed.assistant_messages)
        if child_parsed
        else ""
    )
    child_messages = meaningful_user_messages(child_parsed.user_messages) if child_parsed else []
    child_activity = (
        collect_log_activity(
            child_parsed,
            final_assistant_message=final_message,
            user_messages=child_messages,
        )
        if child_parsed
        else {
            "apply_patch_files": [],
            "commit_hashes": [],
            "referenced_paths": [],
        }
    )
    summary = subagent.get("status_summary") or final_message or None
    return {
        "agent_id": subagent.get("agent_id"),
        "nickname": (
            child_parsed.agent_nickname
            if child_parsed and child_parsed.agent_nickname
            else subagent.get("nickname")
        ),
        "spawn_nickname": subagent.get("nickname"),
        "role": (
            child_parsed.agent_role
            if child_parsed and child_parsed.agent_role
            else subagent.get("agent_type")
        ),
        "depth": depth,
        "status": subagent.get("status"),
        "rollout_path": str(rollout_path) if rollout_path else None,
        "cwd": child_parsed.cwd if child_parsed else None,
        "task": subagent.get("task"),
        "summary": truncate(summary, 1200) if isinstance(summary, str) else summary,
        "apply_patch_files": child_activity.get("apply_patch_files", [])[:8],
        "commit_hashes": child_activity.get("commit_hashes", [])[-6:],
    }


def collect_subagent_activity(
    parsed: ParsedLog,
    *,
    sessions_root: Path,
    state_db: Path,
    max_subagents: int,
    max_depth: int,
) -> tuple[list[dict[str, Any]], bool]:
    if max_subagents <= 0 or max_depth <= 0:
        return [], False

    parsed_cache: dict[str, ParsedLog] = {
        str(parsed.path.resolve(strict=False)): parsed,
    }
    rollout_cache: dict[str, Path | None] = {}
    visited_ids = {parsed.session_id} if parsed.session_id else set()
    visited_paths = {str(parsed.path.resolve(strict=False))}
    activity: list[dict[str, Any]] = []
    truncated = False

    def load_parsed(path: Path) -> ParsedLog:
        key = str(path.resolve(strict=False))
        if key not in parsed_cache:
            parsed_cache[key] = parse_log(
                path,
                sessions_root=sessions_root,
                state_db=state_db,
                parent_cache=rollout_cache,
            )
        return parsed_cache[key]

    def walk(current: ParsedLog, depth: int) -> None:
        nonlocal truncated
        if depth >= max_depth or truncated:
            return
        for subagent in discover_subagents(current):
            if len(activity) >= max_subagents:
                truncated = True
                return
            agent_id = subagent.get("agent_id")
            rollout_path = (
                resolve_rollout_path_for_thread(
                    agent_id,
                    sessions_root=sessions_root,
                    state_db=state_db,
                    cache=rollout_cache,
                )
                if isinstance(agent_id, str) and agent_id
                else None
            )
            child_parsed = load_parsed(rollout_path) if rollout_path else None
            activity.append(
                summarize_subagent_activity(
                    subagent,
                    child_parsed=child_parsed,
                    rollout_path=rollout_path,
                    depth=depth + 1,
                )
            )

            if child_parsed is None or depth + 1 >= max_depth:
                continue

            child_path_key = str(child_parsed.path.resolve(strict=False))
            if child_path_key in visited_paths:
                continue
            if child_parsed.session_id and child_parsed.session_id in visited_ids:
                continue
            visited_paths.add(child_path_key)
            if child_parsed.session_id:
                visited_ids.add(child_parsed.session_id)
            walk(child_parsed, depth + 1)

    walk(parsed, 0)
    return activity, truncated


def infer_locations(parsed: ParsedLog) -> LocationInference:
    repo_cache: dict[str, str | None] = {}
    repo_counts: Counter[str] = Counter()
    workspace_counts: Counter[str] = Counter()
    repo_examples: dict[str, list[str]] = {}
    workspace_examples: dict[str, list[str]] = {}

    for call in parsed.tool_calls:
        if call.name != "exec_command" or not isinstance(call.arguments, dict):
            continue
        cmd = str(call.arguments.get("cmd", "")).strip()
        workdir_value = call.arguments.get("workdir")
        workdir = str(workdir_value).strip() if isinstance(workdir_value, str) else None
        for path_value in extract_command_paths(cmd, workdir):
            repo_root = infer_git_root(path_value, repo_cache)
            if repo_root:
                repo_counts[repo_root] += 1
                repo_examples.setdefault(repo_root, []).append(truncate(cmd, 140))
                workspace_root = infer_workspace_from_repo(repo_root)
                workspace_counts[workspace_root] += 1
                workspace_examples.setdefault(workspace_root, []).append(truncate(cmd, 140))

    repo_candidates = [
        {
            "path": repo,
            "count": count,
            "examples": unique_nonempty(repo_examples.get(repo, []))[:3],
        }
        for repo, count in repo_counts.most_common(5)
    ]
    workspace_candidates = [
        {
            "path": workspace,
            "count": count,
            "examples": unique_nonempty(workspace_examples.get(workspace, []))[:3],
        }
        for workspace, count in workspace_counts.most_common(5)
    ]

    return LocationInference(
        primary_repo=repo_candidates[0]["path"] if repo_candidates else None,
        primary_workspace=workspace_candidates[0]["path"] if workspace_candidates else None,
        repo_candidates=repo_candidates,
        workspace_candidates=workspace_candidates,
    )


def repo_activity_matches(parsed: ParsedLog, repo_hint: str) -> list[str]:
    repo_lower = repo_hint.lower()
    matches: list[str] = []
    locations = infer_locations(parsed)
    if locations.primary_repo and locations.primary_repo.lower().startswith(repo_lower):
        matches.append(f"inferred primary repo matched: {locations.primary_repo}")
    if locations.primary_workspace and locations.primary_workspace.lower().startswith(repo_lower):
        matches.append(f"inferred primary workspace matched: {locations.primary_workspace}")
    for call in parsed.tool_calls:
        if call.name != "exec_command" or not isinstance(call.arguments, dict):
            continue
        cmd = str(call.arguments.get("cmd", "")).strip()
        workdir = str(call.arguments.get("workdir", "")).strip()
        if repo_lower in cmd.lower():
            matches.append(f"exec_command targeted repo in cmd: {truncate(cmd, 120)}")
            continue
        if workdir and workdir.lower().startswith(repo_lower):
            matches.append(f"exec_command workdir targeted repo: {workdir}")
    return unique_nonempty(matches)


def candidate_summary(parsed: ParsedLog, repo: str | None, ends_with: str | None, contains: str | None) -> dict[str, Any]:
    final_message = select_final_assistant_message(parsed.assistant_messages)
    raw_text = parsed.raw_text
    lower_raw = raw_text.lower()
    lower_final = final_message.lower()
    locations = infer_locations(parsed)
    ssot_files = discover_ssot_files(
        locations.primary_repo,
        locations.primary_workspace,
        parsed.cwd,
    )
    score = 0
    reasons: list[str] = []

    if repo:
        repo_text = repo.strip()
        repo_lower = repo_text.lower()
        repo_name = Path(repo_text).name.lower()
        repo_matches = repo_activity_matches(parsed, repo_text)
        if repo_matches:
            score += 160
            reasons.extend(repo_matches[:2])
        elif parsed.cwd and parsed.cwd.lower().startswith(repo_lower):
            score += 90
            reasons.append(f"session cwd matched repo hint: {parsed.cwd}")
        elif repo_lower in lower_raw:
            score += 35
            reasons.append(f"repo hint mentioned in raw log: {repo_text}")
        elif repo_name and repo_name in lower_raw:
            score += 20
            reasons.append(f"repo basename matched raw log: {repo_name}")
        elif parsed.cwd and repo_lower in parsed.cwd.lower():
            score += 120
            reasons.append(f"session cwd mentioned repo hint: {parsed.cwd}")

    if ends_with:
        needle = ends_with.strip()
        needle_lower = needle.lower()
        if lower_final.endswith(needle_lower):
            score += 140
            reasons.append(f"final assistant message ends with: {needle}")
        elif needle_lower in lower_raw:
            score += 70
            reasons.append(f"log contains ending text: {needle}")

    if contains:
        needle = contains.strip()
        needle_lower = needle.lower()
        if needle_lower in lower_final:
            score += 90
            reasons.append(f"final assistant message contains: {needle}")
        elif needle_lower in lower_raw:
            score += 60
            reasons.append(f"log contains text: {needle}")

    if not reasons:
        reasons.append("no explicit hint match; sorted by recency")

    return {
        "path": str(parsed.path),
        "score": score,
        "timestamp": parsed.timestamp,
        "cwd": parsed.cwd,
        "primary_repo": locations.primary_repo,
        "primary_workspace": locations.primary_workspace,
        "ssot_files": ssot_files,
        "final_assistant_message": final_message,
        "reasons": reasons,
    }


def list_logs(sessions_root: Path) -> list[Path]:
    if not sessions_root.exists():
        raise FileNotFoundError(f"sessions root does not exist: {sessions_root}")
    return sorted(
        (path for path in sessions_root.rglob("*.jsonl") if path.is_file()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )


def shortlist_is_confident(
    candidates: list[dict[str, Any]],
    *,
    repo: str | None,
    ends_with: str | None,
    contains: str | None,
) -> bool:
    if not candidates:
        return False
    if not any([repo, ends_with, contains]):
        return True

    top = candidates[0]
    reasons = " ".join(top.get("reasons", []))
    if ends_with and "final assistant message ends with" in reasons:
        return True

    if repo:
        repo_lower = repo.strip().lower()
        for field in ("primary_repo", "primary_workspace", "cwd"):
            value = top.get(field)
            if isinstance(value, str) and value.lower().startswith(repo_lower):
                return True
        if "matched" in reasons:
            return True

    if contains and top.get("score", 0) >= 90:
        return True

    return False


def score_candidate_paths(
    paths: list[Path],
    *,
    repo: str | None,
    ends_with: str | None,
    contains: str | None,
    limit: int,
    include_zero_scores: bool,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for path in paths:
        parsed = parse_log(path)
        candidate = candidate_summary(parsed, repo, ends_with, contains)
        if include_zero_scores or candidate["score"] > 0 or not any([repo, ends_with, contains]):
            results.append(candidate)

    results.sort(
        key=lambda item: (
            item["score"],
            parse_timestamp(item.get("timestamp")),
        ),
        reverse=True,
    )
    return results[:limit]


def find_candidates(
    sessions_root: Path,
    state_db: Path,
    use_state_index: bool,
    repo: str | None,
    ends_with: str | None,
    contains: str | None,
    limit: int,
    include_zero_scores: bool,
) -> list[dict[str, Any]]:
    shortlisted_paths: list[Path] = []
    if use_state_index:
        shortlisted_paths = shortlist_logs_from_state_db(
            state_db=state_db,
            repo=repo,
            contains=contains,
            limit=limit,
        )
        shortlist_results = score_candidate_paths(
            shortlisted_paths,
            repo=repo,
            ends_with=ends_with,
            contains=contains,
            limit=limit,
            include_zero_scores=include_zero_scores,
        )
        if shortlist_is_confident(
            shortlist_results,
            repo=repo,
            ends_with=ends_with,
            contains=contains,
        ):
            return shortlist_results

    seen = {str(path.resolve(strict=False)) for path in shortlisted_paths}
    remaining_paths = [
        path
        for path in list_logs(sessions_root)
        if str(path.resolve(strict=False)) not in seen
    ]
    combined_paths = shortlisted_paths + remaining_paths
    return score_candidate_paths(
        combined_paths,
        repo=repo,
        ends_with=ends_with,
        contains=contains,
        limit=limit,
        include_zero_scores=include_zero_scores,
    )


def build_extract_payload(
    parsed: ParsedLog,
    *,
    sessions_root: Path,
    state_db: Path,
    max_commands: int,
    max_messages: int,
    max_paths: int,
    max_subagents: int,
    subagent_depth: int,
) -> dict[str, Any]:
    tool_counts = Counter(call.name for call in parsed.tool_calls)
    final_assistant_message = select_final_assistant_message(parsed.assistant_messages)
    recent_user_messages = meaningful_user_messages(parsed.user_messages)[-max_messages:]
    locations = infer_locations(parsed)
    ssot_files = discover_ssot_files(
        locations.primary_repo,
        locations.primary_workspace,
        parsed.cwd,
    )
    activity = collect_log_activity(
        parsed,
        final_assistant_message=final_assistant_message,
        user_messages=recent_user_messages,
    )
    subagent_activity, subagent_activity_truncated = collect_subagent_activity(
        parsed,
        sessions_root=sessions_root,
        state_db=state_db,
        max_subagents=max_subagents,
        max_depth=subagent_depth,
    )

    apply_patch_files = activity["apply_patch_files"]
    subagent_apply_patch_files = unique_nonempty(
        [
            value
            for row in subagent_activity
            for value in row.get("apply_patch_files", [])
            if isinstance(value, str)
        ]
    )
    referenced_paths = unique_nonempty(
        activity["referenced_paths"] + apply_patch_files + subagent_apply_patch_files
    )[:max_paths]
    commit_hashes = unique_nonempty(
        activity["commit_hashes"]
        + [
            value
            for row in subagent_activity
            for value in row.get("commit_hashes", [])
            if isinstance(value, str)
        ]
    )[-12:]
    exec_commands = activity["exec_commands"][-max_commands:]
    beads_commands = activity["beads_commands"][-max_commands:]

    return {
        "log_path": str(parsed.path),
        "session_id": parsed.session_id,
        "timestamp": parsed.timestamp,
        "cwd": parsed.cwd,
        "primary_repo": locations.primary_repo,
        "primary_workspace": locations.primary_workspace,
        "ssot_files": ssot_files,
        "repo_candidates": locations.repo_candidates,
        "workspace_candidates": locations.workspace_candidates,
        "final_assistant_message": final_assistant_message,
        "recent_user_messages": recent_user_messages,
        "tool_call_counts": dict(sorted(tool_counts.items())),
        "subagent_activity": subagent_activity,
        "subagent_activity_truncated": subagent_activity_truncated,
        "recent_exec_commands": exec_commands,
        "beads_commands": beads_commands,
        "apply_patch_files": apply_patch_files,
        "subagent_apply_patch_files": subagent_apply_patch_files,
        "referenced_paths": referenced_paths,
        "commit_hashes": commit_hashes,
    }


def render_find_text(candidates: list[dict[str, Any]]) -> str:
    if not candidates:
        return "No matching rollout logs found."

    lines = ["Candidate rollout logs:"]
    for index, candidate in enumerate(candidates, start=1):
        lines.append(f"{index}. {candidate['path']}")
        lines.append(f"   score: {candidate['score']}")
        lines.append(f"   timestamp: {candidate.get('timestamp') or 'unknown'}")
        lines.append(f"   cwd: {candidate.get('cwd') or 'unknown'}")
        lines.append(f"   primary_repo: {candidate.get('primary_repo') or 'unknown'}")
        lines.append(f"   primary_workspace: {candidate.get('primary_workspace') or 'unknown'}")
        ssot_files = candidate.get("ssot_files") or []
        if ssot_files:
            lines.append("   ssot_files:")
            for value in ssot_files:
                lines.append(f"     - {value}")
        else:
            lines.append("   ssot_files: (none resolved)")
        lines.append(f"   reasons: {'; '.join(candidate['reasons'])}")
        final_message = candidate.get("final_assistant_message", "").replace("\n", " ").strip()
        if final_message:
            lines.append(f"   final: {truncate(final_message, 180)}")
    return "\n".join(lines)


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def render_extract_text(payload: dict[str, Any]) -> str:
    lines = [
        "Rollout evidence packet:",
        f"- log: {payload['log_path']}",
        f"- session_id: {payload.get('session_id') or 'unknown'}",
        f"- timestamp: {payload.get('timestamp') or 'unknown'}",
        f"- cwd: {payload.get('cwd') or 'unknown'}",
        f"- primary_repo: {payload.get('primary_repo') or 'unknown'}",
        f"- primary_workspace: {payload.get('primary_workspace') or 'unknown'}",
    ]

    lines.extend(["", "SSOT files:"])
    ssot_files = payload.get("ssot_files") or []
    if ssot_files:
        for value in ssot_files:
            lines.append(f"- {value}")
    else:
        lines.append("- (none resolved)")

    lines.extend(
        [
            "",
            "Final assistant message:",
            payload.get("final_assistant_message") or "(none)",
            "",
            "Recent user messages:",
        ]
    )

    user_messages = payload.get("recent_user_messages") or []
    if user_messages:
        for message in user_messages:
            lines.append(f"- {message}")
    else:
        lines.append("- (none)")

    lines.extend(["", "Subagent activity:"])
    subagent_activity = payload.get("subagent_activity") or []
    if subagent_activity:
        for row in subagent_activity:
            label = row.get("nickname") or row.get("spawn_nickname") or row.get("agent_id") or "subagent"
            role = row.get("role") or "unknown-role"
            depth = row.get("depth") or "?"
            status = row.get("status") or "unknown-status"
            lines.append(f"- {label} ({role}, depth {depth}) [{status}]")
            if row.get("rollout_path"):
                lines.append(f"  rollout: {row['rollout_path']}")
            if row.get("task"):
                lines.append(f"  task: {truncate(str(row['task']), 180)}")
            if row.get("summary"):
                summary = " ".join(str(row["summary"]).split())
                lines.append(f"  summary: {truncate(summary, 220)}")
            patch_files = row.get("apply_patch_files") or []
            if patch_files:
                lines.append(f"  apply_patch: {', '.join(patch_files)}")
            child_commits = row.get("commit_hashes") or []
            if child_commits:
                lines.append(f"  commits: {', '.join(child_commits)}")
        if payload.get("subagent_activity_truncated"):
            lines.append("- (additional subagent activity omitted due to --max-subagents)")
    else:
        lines.append("- (none)")

    lines.extend(["", "Tool call counts:"])
    tool_counts = payload.get("tool_call_counts") or {}
    if tool_counts:
        for name, count in tool_counts.items():
            lines.append(f"- {name}: {count}")
    else:
        lines.append("- (none)")

    lines.extend(["", "Recent exec commands:"])
    exec_commands = payload.get("recent_exec_commands") or []
    if exec_commands:
        for row in exec_commands:
            lines.append(f"- {truncate(str(row.get('cmd', '')), 180)}")
            if row.get("workdir"):
                lines.append(f"  workdir: {row['workdir']}")
    else:
        lines.append("- (none)")

    lines.extend(["", "apply_patch files:"])
    patch_files = payload.get("apply_patch_files") or []
    if patch_files:
        for value in patch_files:
            lines.append(f"- {value}")
    else:
        lines.append("- (none)")

    lines.extend(["", "Subagent apply_patch files:"])
    subagent_patch_files = payload.get("subagent_apply_patch_files") or []
    if subagent_patch_files:
        for value in subagent_patch_files:
            lines.append(f"- {value}")
    else:
        lines.append("- (none)")

    lines.extend(["", "Beads commands:"])
    beads_commands = payload.get("beads_commands") or []
    if beads_commands:
        for row in beads_commands:
            lines.append(f"- {row.get('cmd')}")
    else:
        lines.append("- (none)")

    lines.extend(["", "Commit hashes:"])
    commit_hashes = payload.get("commit_hashes") or []
    if commit_hashes:
        for value in commit_hashes:
            lines.append(f"- {value}")
    else:
        lines.append("- (none)")

    lines.extend(["", "Referenced paths:"])
    referenced_paths = payload.get("referenced_paths") or []
    if referenced_paths:
        for value in referenced_paths:
            lines.append(f"- {value}")
    else:
        lines.append("- (none)")

    lines.extend(["", "Repo candidates:"])
    repo_candidates = payload.get("repo_candidates") or []
    if repo_candidates:
        for candidate in repo_candidates:
            lines.append(f"- {candidate.get('path')} ({candidate.get('count')})")
    else:
        lines.append("- (none)")

    lines.extend(["", "Workspace candidates:"])
    workspace_candidates = payload.get("workspace_candidates") or []
    if workspace_candidates:
        for candidate in workspace_candidates:
            lines.append(f"- {candidate.get('path')} ({candidate.get('count')})")
    else:
        lines.append("- (none)")

    return "\n".join(lines)


def render_prepare_text(candidate: dict[str, Any], payload: dict[str, Any]) -> str:
    lines = [
        "Prepared rollout continuation packet:",
        f"- selected_log: {candidate['path']}",
        f"- score: {candidate['score']}",
        f"- reasons: {'; '.join(candidate['reasons'])}",
        "",
        render_extract_text(payload),
        "",
        "Suggested compaction headings:",
        "- resolved SSOT files to reopen",
        "- subagent findings or delegated work",
        "- current hypothesis or frontier",
        "- proven evidence",
        "- files touched",
        "- important commands",
        "- unresolved questions",
        "- most promising next actions",
    ]
    return "\n".join(lines)


def print_payload(payload: Any, as_json: bool) -> None:
    if as_json:
        json.dump(payload, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        sys.stdout.write(str(payload) + "\n")


def main() -> int:
    args = parse_args()

    if args.command == "find":
        candidates = find_candidates(
            sessions_root=Path(args.sessions_root).expanduser(),
            state_db=Path(args.state_db).expanduser(),
            use_state_index=not args.no_state_index,
            repo=args.repo,
            ends_with=args.ends_with,
            contains=args.contains,
            limit=args.limit,
            include_zero_scores=args.all,
        )
        output: Any = candidates if args.json else render_find_text(candidates)
        print_payload(output, args.json)
        return 0

    if args.command == "extract":
        parsed = parse_log(
            Path(args.log).expanduser(),
            sessions_root=Path(args.sessions_root).expanduser(),
            state_db=Path(args.state_db).expanduser(),
        )
        payload = build_extract_payload(
            parsed,
            sessions_root=Path(args.sessions_root).expanduser(),
            state_db=Path(args.state_db).expanduser(),
            max_commands=args.max_commands,
            max_messages=args.max_messages,
            max_paths=args.max_paths,
            max_subagents=args.max_subagents,
            subagent_depth=args.subagent_depth,
        )
        output = payload if args.json else render_extract_text(payload)
        print_payload(output, args.json)
        return 0

    if args.command == "prepare":
        candidates = find_candidates(
            sessions_root=Path(args.sessions_root).expanduser(),
            state_db=Path(args.state_db).expanduser(),
            use_state_index=not args.no_state_index,
            repo=args.repo,
            ends_with=args.ends_with,
            contains=args.contains,
            limit=max(args.limit, 1),
            include_zero_scores=True,
        )
        if not candidates:
            raise FileNotFoundError("no rollout logs found under the requested sessions root")

        selected = candidates[0]
        if selected["score"] == 0 and any([args.repo, args.ends_with, args.contains]):
            raise SystemExit(
                "No confident rollout match found. Re-run `find` to inspect candidates or relax the hints."
            )

        parsed = parse_log(
            Path(selected["path"]),
            sessions_root=Path(args.sessions_root).expanduser(),
            state_db=Path(args.state_db).expanduser(),
        )
        payload = build_extract_payload(
            parsed,
            sessions_root=Path(args.sessions_root).expanduser(),
            state_db=Path(args.state_db).expanduser(),
            max_commands=args.max_commands,
            max_messages=args.max_messages,
            max_paths=args.max_paths,
            max_subagents=args.max_subagents,
            subagent_depth=args.subagent_depth,
        )
        result = {"selected": selected, "extracted": payload}
        output = result if args.json else render_prepare_text(selected, payload)
        print_payload(output, args.json)
        return 0

    raise SystemExit(f"unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
