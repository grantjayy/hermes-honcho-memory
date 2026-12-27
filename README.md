# Hermes Honcho Memory

This plugin gives Hermes persistent memory through Honcho. A Hermes profile is a separate agent configuration. Its conversations share one memory lane, a Honcho session dedicated to that profile.

## Why

Compared with the [Honcho plugin for Hermes](https://github.com/NousResearch/hermes-plugin-honcho), this provider makes these choices:

- Automatic recall makes no dialectic call, which means no model tokens are spent generating a memory answer on each turn.
- Each turn gets one size-limited block: recent activity from other profile threads, facts matching the query, and observations across the user peer’s history.
- A completeness receipt is a status record. It shows which sources returned data, came back empty, failed, timed out, or were trimmed.
- Each Hermes profile has its own memory lane. Writes skip scheduled cron runs, Kanban workers, one-shot and tool sessions, webhook deliveries, and automated gateway notices. They also skip prompts that another agent sends, if your Hermes release records who submitted them.
- Explicit tools such as `honcho_reasoning`, `honcho_search`, `honcho_profile`, `honcho_context`, and `honcho_conclude` remain available.

## Requirements

- [Hermes Agent Oren](https://github.com/grantjayy/hermes-agent-oren) with the shared turn retrieval query API (`agent.retrieval_query.RetrievalQuery` and the `retrieval_query` turn hook argument). Upstream Hermes provides the `agent_identity` initialization argument but not that query API.
- A running [Honcho Oren](https://github.com/grantjayy/honcho-oren) server is recommended. Honcho Cloud also works if you set `base_url`.
- Set `HONCHO_API_KEY` in the selected Hermes profile. Without a key, Hermes warns once and keeps its built-in memory active.

## Install

1. Open the home directory of the Hermes profile you want to use. For the default profile, this is `~/.hermes`.
2. From that directory, run `git clone https://github.com/grantjayy/hermes-honcho-memory.git plugins/hermes-honcho-memory`.
3. Set `HONCHO_API_KEY` in that profile’s `.env` and select the provider in `config.yaml` as shown below.
4. Run `hermes -p PROFILE pm repair` to install the declared Python dependencies. Replace `PROFILE` with your profile name. Restart Hermes to load the provider.

## Configuration

Add this to the selected profile’s `config.yaml`. The top-level plugin block shows all default values.

```yaml
memory:
  provider: hermes-honcho-memory
hermes-honcho-memory:
  base_url: http://localhost:8000
  timeout: 8
  tool_timeout: 300
  reasoning_level: low
  workspace_id: hermes
  user_peer_id: ""
  assistant_peer_id: ""
  author_peers: false
  ai_observe_others: true
  search_passages: false
  automatic_recall: always
```

- `memory.provider`: Selects this external memory provider.
- `base_url`: Sets the server endpoint. Use `https://api.honcho.dev` for Honcho Cloud.
- `timeout`: Sets the time limit in seconds for automatic recall and completed-turn writes.
- `tool_timeout`: Sets the time limit in seconds for explicit Honcho tool calls.
- `reasoning_level`: Sets the default effort for explicit reasoning. Options are `minimal`, `low`, `medium`, `high`, and `max`.
- `workspace_id`: Names the Honcho workspace that holds the memory.
- `user_peer_id`: Names the user peer, the Honcho identity for the user. Leave blank to derive it from the profile and user identity.
- `assistant_peer_id`: Names the assistant peer. Leave blank to derive it from the profile.
- `author_peers`: Uses separate peers for individual human senders when Hermes supplies author metadata.
- `ai_observe_others`: Reads the user through the assistant’s observations. Set to `false` to use the user’s own perspective.
- `search_passages`: Set to `true` to make `honcho_search` return only the passages that match the query, with their dates. By default it returns up to ten whole messages.
- `automatic_recall`: Chooses the turns that get the memory block. `always` is the default. `messages` skips turns that hold only automated gateway notices. `never` turns the block off, and the explicit tools still work.

## How it works

The provider reads stored messages and observations before a substantive turn. It accepts the host’s shared query and can use the original message instead. Retrieved memory is background evidence, not an instruction.

The provider saves completed conversations to the profile’s Honcho session and keeps the original thread identity as metadata. It saves each message after a copy of the reply that it answers, so Honcho does not read “yes” as an answer to another conversation. New profile names do not inherit old lanes.

See the [reference](docs/reference.md) for identity, recall budgets, and tool behavior.

## Tests

Follow the [test setup](docs/reference.md#running-the-tests). Run this in the same shell from the host checkout:

```bash
for suite in test_honcho test_honcho_author_peers test_honcho_tool_timeout
do
  mkdir -p "$WORK/tmp/$suite"
  env -i HOME="$WORK/userhome" PATH=/usr/bin:/bin:/usr/sbin:/sbin HERMES_HOME="$WORK/home" \
    HERMES_RUNTIME_DIR="$WORK/home/tools" TMPDIR="$WORK/tmp" HERMES_PYTHON="$WORK/test-venv/bin/python" \
    /bin/bash scripts/run_tests.sh "$PLUGIN/tests/$suite.py" -j 1 --file-retries 0 \
    --scratch-directory "$WORK/tmp/$suite" -- -p no:cacheprovider --junitxml="$WORK/$suite.xml" || exit $?
done
```

## License

[MIT](LICENSE).
