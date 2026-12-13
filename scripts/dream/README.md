# External review for a personal SynapStore deployment

The Rust server has no dependency on this directory. Python 3.11+, SQLite FTS5,
Claude Code CLI with an active login and the local Codex MCP configuration are used only by these scripts.
Before use, create a private ~/.local/state/synap-dream/settings.json
with {"url":"https://your-host.example/mcp","projects":"(?i)synapstore"}.
The projects field is a regular expression. The URL must match the SynapStore
entry in ~/.codex/config.toml. Adjust the working directory in the unit file. This installation uses
Claude Code in print mode with tools disabled. The Codex config supplies only the MCP endpoint and authorization. Selected project text, facts and conversation excerpts are sent to Claude.
Filters reduce exposure but cannot detect every sensitive message.

Run from the repository root.

    python3 scripts/dream/archive.py
    python3 scripts/dream/archive.py 'Agent Hub'
    python3 scripts/dream/archive.py show SESSION
    python3 scripts/dream/search.py 'synapstore'
    python3 scripts/dream/search.py --hybrid 'synapstore'
    python3 scripts/dream/dream.py review
    python3 scripts/dream/dream.py publish ID
    python3 scripts/dream/test_dream.py

The archive stores eligible visible turns after 15 minutes of inactivity.
It skips tools, attachments, long messages and potential secrets. It is an
independent local archive. Removing a source file or forgetting a memory
does not erase copies from the archive. Antigravity sessions use one key per
transcript chunk. The files table maps keys back to their local paths.
Search uses FTS5 in memory for current MCP records and optionally fuses
the first 100 results per ranking with reciprocal rank fusion (k=60).
This reads the entire store and is intended for small collections.

The daily user timer runs at 04:15 Europe/Amsterdam. Stop with
`systemctl --user disable --now synap-dream.timer` and stop an active
run with `systemctl --user stop synap-dream.service`. The private SQLite
index, checkpoints and unverified proposals live under
`~/.local/state/synap-dream`. By default proposals require review. To enable writes add `"auto_edit": true` to settings.json.
Before enabling, configure [verified daily backups](../../deploy/BACKUPS.md).
The external editor scans up to 24 project memories per run regardless of author.
It considers the newest 16 eligible records and up to 20 recent dated user turns.
Only eligible technical text is considered. Finance, health, private and no-dream
tags are excluded from repair. New turns with parseable timestamps can correct
older records. Undated historical turns cannot be used for automatic repairs.
Claude proposes literal patches, including changes to existing fact objects.
The script checks timing, scope and current values, records a before-image, then uses
memorize with supersedes. The read and write are separate, so concurrent edits
remain possible. Uncertain changes are skipped. New notes require a user statement
or more than one session. Conflicts remain for review.

Use `python3 scripts/dream/dream.py repairs` to list completed corrections and
`python3 scripts/dream/dream.py undo NUMBER` to revert a correction if the
replacement has not changed. Undo restores text, tags, source and facts. It cannot
restore hit counts, original creation times or explicit entity links.
A gzip snapshot of SQLite is made before every scheduled run. Snapshots older
than 30 days are removed after the next successful snapshot. The active archive
and audit trail do not expire with these snapshots.
A failed inference leaves the checkpoint unchanged. Each run reads at
most 24 new mutations and up to 32 evidence items in total.

## MCP additions

* list_memories(after,limit), get_memory(id), find_similar(id,limit).
  Similarity uses stored vectors, exact linear scan, skips deleted IDs.
* changes_since(cursor,limit) and history(id,cursor,limit) report committed
  chunk mutations from installation onward. Cursor is exclusive, database
  specific. Journal entries have no text. For initial sync capture a cursor,
  scan all pages, then replay changes. Reset after reindex/restore. Mutations
  to stand-alone facts and episodes are outside the chunk journal.
* usage_report(limit) requires admin.
* apply_batch(items) accepts 1–16 memorize inputs. merge_memories accepts
  memorize fields with two or more distinct supersedes IDs. Provide the full
  replacement text and facts. Superseded facts are retracted, source records
  the IDs. As with supersedes, absent IDs are ignored. Back up before merging.
