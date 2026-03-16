# Rethread

Recover the right Codex rollout, extract the evidence, and continue the work without guessing the past.

Rethread is a Codex skill for turning raw rollout JSONL logs into a continuation handoff you can trust. It is built for the moments when memory is fuzzy, the repo changed mid-session, or delegated subagents did meaningful work that would otherwise vanish behind a thin summary.

## Why It Exists

Most handoffs lose the evidence trail. Rethread keeps it.

- It finds the right prior rollout by repo hint, phrase match, recency, and SQLite thread metadata when available.
- It infers where the real work actually happened, even when a session started somewhere else.
- It resolves the SSOT files for that recovered context so the next agent knows what to reopen first.
- It follows parent-to-child rollout links so delegated subagent work is not silently dropped.
- It turns the raw log into a continuation packet that is better suited for real work than a vague recap.

## What You Get

Rethread can surface:

- selected rollout log and selection rationale
- primary repo and workspace inferred from actual command activity
- resolved SSOT files for the recovered context
- recent user prompts and final assistant message
- recent `exec_command` activity
- touched files from patches
- commit and Beads evidence
- descendant subagent activity
- a continuation-oriented handoff shape you can reuse immediately

## Quick Start

Clone this repo, then place `skills/rethread` into your Codex skills directory or point `RETHREAD_SKILL_DIR` at the skill folder you want to run.

From an installed skill:

```bash
python3 "$RETHREAD_SKILL_DIR/scripts/rethread.py" prepare --repo /absolute/repo/path --ends-with "blind image retries."
```

From this repo root:

```bash
python3 skills/rethread/scripts/rethread.py prepare --repo /absolute/repo/path --ends-with "blind image retries."
```

Useful variants:

```bash
python3 skills/rethread/scripts/rethread.py find --repo /absolute/repo/path --ends-with "blind image retries."
python3 skills/rethread/scripts/rethread.py prepare --ends-with "blind image retries."
python3 skills/rethread/scripts/rethread.py extract --log /absolute/path/to/rollout.jsonl
python3 skills/rethread/scripts/rethread.py prepare --repo /absolute/repo/path --contains "model-config service"
```

## The Core Idea

Do not compact from memory.

Start from the rollout log itself, prefer raw JSONL as the source of truth, and use metadata only to accelerate candidate selection. Rethread keeps the evidence chain intact while making the result ergonomic enough to hand off to another agent without another archaeology pass.

## Repo Layout

```text
skills/rethread/
  SKILL.md
  agents/openai.yaml
  scripts/rethread.py
```

## Good Fit

Rethread is especially useful when:

- you know how the prior session ended but not where its log lives
- the session started in one workspace and the real work moved into another
- you need to explain how the prior agent actually did something
- subagents were involved and you want the real descendant evidence, not just inline notifications
- you want a restart packet that points back to the right SSOT files

## Philosophy

The job is not to produce the shortest summary.

The job is to recover enough trustworthy context that the next step is obvious, auditable, and fast.
