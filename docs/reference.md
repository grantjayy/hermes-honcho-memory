# Hermes Honcho Memory reference

## Identity and credentials

A profile name from `agent_identity` selects the Honcho session. The default lane name is `default`.
The resolved profile home and name seed the derived peer IDs. Moving a profile can change those IDs.
Set explicit peer IDs to retain access to the same peers. The plugin does not migrate identities or history.

The provider uses the selected profile’s secret scope. If a scope exists but lacks `HONCHO_API_KEY`, the provider does not borrow a key from the process.
Use the current `hermes-honcho-memory` settings block. If you still use the plugin’s earlier settings key, move its values to this block.
Both timeout settings must be finite and positive. The base URL cannot be blank. The plugin does not use `HONCHO_URL`.

## Automatic recall

One recall block has an 8,000-character limit, including the receipt. Reserved space is 2,500 characters for recent activity, 3,500 for facts, and 1,500 for observations.
`automatic_recall` decides which turns get the block. With `messages`, a turn that holds only gateway notices makes no recall request. A question that Hermes joined with a notice still gets its block. With `never`, no turn does.
Recent activity omits the current thread. It keeps up to 1,000 characters per user message and 400 per assistant reply.
Honcho session context supplies dated messages and profile facts. Peer context supplies ranked observations, excluding duplicates from the facts section. Both sections list facts newest first, so when a section is over its limit, the oldest facts are cut. A fact that Honcho inferred carries its level, such as `(deductive)`, after the date.
The provider does not inject the peer card. Use `honcho_profile` to read it.

The provider checks the shared retrieval query against the turn, session, and original message. A missing or rejected expansion uses the original text.
Each source admits at most one outstanding request. A generation change rejects late results from the previous turn.
The receipt distinguishes source failure from budget trimming. The four source states are `ready`, `empty`, `failed`, and `timed_out`.

## Writes and tools

The provider does not create peers or sessions during initialization or recall. A completed write can create them in the profile lane.
Messages above 25,000 characters split into consecutive parts without changing the text.

All conversations of a profile share one Honcho session, and Honcho extracts facts from a message together with the message stored before it. The provider therefore stores a copy of the assistant's last reply in the same conversation directly before each prompt. Progress notes beside tool calls and silent replies do not count as that reply. From a reply above 25,000 characters, the copy keeps the last 25,000. When there is no earlier reply, a short note takes its place, so a first “yes” is not read as an answer to another conversation. When Hermes compacts a conversation during the turn, the provider uses the reply from before the compaction.
A copy has `answered_reply: true` in its metadata. `honcho_search`, `honcho_context`, and automatic recall leave copies out. Honcho's own reasoning and session summaries can still read them.
When messages from several conversations arrive within seconds, Honcho can still extract facts from them in one request. Each prompt then follows its own copy, but Honcho's model decides which reply it uses.

A recognized gateway envelope skips the entire turn, including the reply. A quoted marker elsewhere does not count as an envelope.

Sessions stored with the source `oneshot` or `tool` can recall but never write, because a program writes their prompts. This includes `hermes chat -q` and `hermes -z`, and it still applies when someone resumes the session.
A prompt that one Hermes turn submits to another session also writes nothing. Later messages from a person in that session are saved. Hermes releases that do not record who submitted a prompt still save it.
In a session with the source `webhook`, only prompts that a chat client submits are saved. The report that a service delivers writes nothing, and a person's answer to it in the same session is saved.
A turn whose author Hermes marks as a bot writes nothing, unless author peers are enabled. A program that sends its own text to a person's session through `prompt.submit` sets that mark with `turn_author: {"id": "bot:<name>", "name": "<name>", "is_bot": true}`. Hermes then also keeps the text apart from messages that a person queued beside it.
During an event watch wake and in every turn that saves nothing for these reasons, the card and conclusion tools refuse to write, because nobody typed the prompt.

A message that a person sends on a chat platform while a turn runs is saved with that turn, after the prompt and before the reply. The gateway names the sender in the transcript row, so a message from a bot is not saved. When the prompt itself is not saved, for example a gateway notice, the person's message and the reply still are. Three kinds of these messages are not saved yet:
- A message sent from an app into a local session. Hermes does not record who sent it, so it could come from a program.
- A message in a profile with author peers. The row has the sender's ID but no name for the peer.
- A message that interrupts the model's reply, when `display.busy_input_mode` is `interrupt`.

With author peers enabled, each human sender gets a separate peer. The sender identity is captured before queuing a write.
The assistant does not invite Honcho to extract facts about itself. A failed bot join refuses the write.
Session switches, resets, and shutdown invalidate pending work. The provider cannot retract a request it already sent.

With `search_passages`, `honcho_search` asks Honcho for up to 100 messages and leaves out saved gateway notices. It cuts the rest into passages of up to 350 characters. A passage must match the query at least 30% as well as the best passage. It then ranks by the rare query words in it, by the rank of its message, and by its age. If no passage holds a query word, the order from Honcho decides. No model call is involved.
The result holds up to three passages per message and about 6,000 characters in total, oldest message first. `[...]` marks text that was left out.

Explicit tools do not share the automatic recall budget. Reasoning does not override the server’s model or output token limit.
Conclusion deletion checks the observer and target before sending the delete request. That check and deletion are not a single server operation.

## Attribution

This extension builds on the [Hermes Agent](https://github.com/NousResearch/hermes-agent) memory provider interface from Nous Research.

## Running the tests

Use a Hermes Agent Oren checkout with the shared retrieval query API, Python 3.14, and `uv` on your path.
The test command uses Bash. Keep the checkouts outside your live Hermes home.
The tests use native provider discovery and dispatch with Honcho service fixtures. They do not verify inference quality on a live server.

From the plugin checkout, set `PLUGIN="$PWD"`. Set `HOST` to the absolute path of your Hermes Agent Oren checkout. Start a disposable Bash shell for the setup and test commands. Then run:

```bash
set -e
WORK=$(mktemp -d)
trap 'rm -rf -- "$WORK"' EXIT
mkdir -p "$WORK/home/tools/bin" "$WORK/userhome" "$WORK/tmp" "$WORK/cache"
PY=$(command -v python3.14)
ln -s "$(command -v uv)" "$WORK/home/tools/bin/uv"
cd "$HOST"
export HOME="$WORK/userhome" HERMES_HOME="$WORK/home"
export HERMES_RUNTIME_DIR="$WORK/home/tools" TMPDIR="$WORK/tmp"
export PYTHONDONTWRITEBYTECODE=1
"$PY" -B -m pm.build_env --source "$HOST" --export-requirements "$WORK/host-export.txt" \
  --extra all --extra discord --cache "$WORK/cache"
cat "$WORK/host-export.txt" "$PLUGIN/requirements.txt" "$PLUGIN/tests/requirements-test.txt" \
  > "$WORK/requirements.txt"
"$PY" -B -m pm.build_env --requirements "$WORK/requirements.txt" \
  --lock "$HOST/uv.lock" --out "$WORK/test-venv" --python "$PY" --cache "$WORK/cache"
```

Run the [README test command](../README.md#tests) next. The runner should report the isolated `HERMES_PYTHON` path.
Read the test counts before exiting the shell. On exit, the trap removes the temporary files.
