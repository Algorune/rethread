---
name: rethread
description: Use when you need to recover context from prior Codex rollout or session JSONL logs, especially to find the last rollout for a repo, locate a session that ended with a known phrase, infer which repo/workspace the real work moved into, resolve the governing SSOT files for that context, follow delegated subagent rollout trees, extract raw evidence about what the agent actually did, or prepare an evidence-backed continuation handoff.
---

# Rethread

## Overview

Use this skill to rethread raw Codex rollout logs into a continuation packet we can trust. Start from the JSONL session log itself, not from repo notes or memory, and use the helper script to handle the repetitive search and extraction work.

When available, the helper uses the local Codex state SQLite DB as a fast shortlist index before it falls back to raw JSONL scanning. Raw JSONL remains the source of truth for exact evidence extraction.

## When To Use It

Use this skill when the user asks for things like:

- "Find the last rollout for this repo."
- "Compact the session that ended with `...`."
- "We started in one workspace but where did the real work happen?"
- "How exactly did the prior agent do this?"
- "Recover the handoff from the raw rollout log."

Do not use this skill for ordinary repo summarization or planning when no prior rollout/session evidence is needed.

## Workflow

### 1. Pick The Right Entry Point

- Use `prepare` by default. It is the ergonomic path: it finds the best candidate log, extracts the important evidence, and emits a continuation packet.
- Use `find` when the candidate is ambiguous and you want to inspect several possible logs first.
- Use `extract` when you already know the exact JSONL path and want a structured evidence dump from that log.

### 2. Run The Helper

Default path:

```bash
python3 "$RETHREAD_SKILL_DIR/scripts/rethread.py" prepare --repo /absolute/repo/path --ends-with "blind image retries."
```

Set `RETHREAD_SKILL_DIR` to the installed `skills/rethread` directory. If you are running from this repo root instead, use `skills/rethread` directly.

Useful variants:

```bash
python3 "$RETHREAD_SKILL_DIR/scripts/rethread.py" find --repo /absolute/repo/path --ends-with "blind image retries."
python3 "$RETHREAD_SKILL_DIR/scripts/rethread.py" prepare --ends-with "blind image retries."
python3 "$RETHREAD_SKILL_DIR/scripts/rethread.py" extract --log /absolute/path/to/rollout.jsonl
python3 "$RETHREAD_SKILL_DIR/scripts/rethread.py" prepare --repo /absolute/repo/path --contains "model-config service"
```

If you do not know the destination repo yet, omit `--repo` and let the helper surface `primary_repo` and `primary_workspace` from the rollout's actual command activity.

### 3. Read The Evidence Packet

Treat the helper output as the primary source. It is allowed to surface:

- selected log path and why it was chosen
- session metadata like session id, timestamp, and cwd
- inferred `primary_repo` and `primary_workspace`
- resolved `ssot_files` for the inferred workspace/repo context
- `subagent_activity` and descendant `apply_patch` evidence when the rollout delegated work
- final assistant message
- recent user prompts
- tool-call counts
- recent `exec_command` activity
- `apply_patch`-touched files
- Beads activity
- commit hashes mentioned in outputs
- referenced file paths

### 4. Write The Compaction

Turn the evidence into a concise handoff using this shape:

- resolved SSOT files to reopen
- current hypothesis or frontier
- proven evidence
- files touched
- important commands
- unresolved questions
- most promising next actions

## Evidence Rules

- Prefer raw rollout JSONL over `WORKSTATE.md`, repo notes, or memory.
- Use repo notes only as a cross-check after you have the log evidence.
- Resolve and point to the applicable `AGENTS.md`, `NORTHSTAR.md`, and `SPEC.md` files for the inferred context instead of assuming workspace defaults are obvious.
- When subagents were used, follow the recorded parent→child rollout links by thread id instead of stopping at inline notification summaries.
- If the user asks "how did it work?", quote the actual tool/process chain from the log rather than paraphrasing vaguely.
- If candidate selection is ambiguous, run `find` first and inspect more than one candidate instead of bluffing.
- Call out inference explicitly when a conclusion comes from assistant narration rather than a tool event.

## Script Notes

The helper script lives at `scripts/rethread.py` inside the skill folder.

- `find` scores logs by repo hint, phrase match, and recency.
- `find` and `prepare` opportunistically query the local Codex state SQLite DB to shortlist likely rollout paths before parsing JSONL files.
- `find` and `extract` also infer the dominant repo/workspace from actual `exec_command` paths and workdirs, so sessions that started in one workspace root can still surface work that moved into another repo.
- `find`, `extract`, and `prepare` resolve the applicable workspace/repo SSOT files so the next agent knows which governing docs to reopen first.
- `extract` and `prepare` can traverse descendant rollout logs for spawned subagents by resolving child thread ids through the local state DB (with filename fallback), so delegated work is not lost in the handoff.
- `extract` parses the raw JSONL and pulls out the concrete evidence we usually end up grepping for manually.
- `prepare` is the default ergonomic wrapper around `find` plus `extract`.

When the user explicitly cares about process, keep the explanation grounded in the helper output and the raw log path you used.
