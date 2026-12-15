# Ares

Projects4Me AI service (FastAPI). House rules and architecture: `CLAUDE.md`.

## Models

Model names come from the environment (see `.env.example`); an empty value means the default.

| Variable | Default |
|---|---|
| `ARES_DEFAULT_MODEL` | `claude-sonnet-5-5` |
| `CLIO_MODEL` | `ARES_DEFAULT_MODEL` |
| `ARES_DOCS_ASK_MODEL`, `ARES_DOCS_REVIEW_MODEL` | `ARES_DEFAULT_MODEL` |
| `ARES_DOCS_COMPLETE_MODEL` | `claude-haiku-5-5` |

`CLIO_MODEL` is only the fallback: a Clio request runs on the acting agent's `modelConfig`, which Gaia sends with
the request (Clio D-007 in `docs/architecture/clio/decisions.md`):

```json
{"model": "...", "maxTokens": 4000, "models": {"writer": "...", "validator": "..."}}
```

A role's model is `models.<role>`, else `model`, else `CLIO_MODEL`. `writer` writes the Ask and Review answers,
`validator` the grounding rewrite.

When the provider does not know the model (HTTP 404, e.g. a retired one), a Clio request fails with the reason
`model_not_found` and the log names the model, never the prompt. A request whose project names a provider Ares has
no Clio adapter for (`AI_PROVIDER` is the one it runs) fails with `provider_not_supported`. Neither falls back to
another model or provider.

## Tests

`pytest` runs the suite (see the workspace skill `run-tests`). No test calls a live model.

### Clio's Gaia setup

Ares uses its one `ares` service credential (`GAIA_CLIENT_ID`, `GAIA_CLIENT_SECRET`) for both semantic search sync
(`client_credentials`) and Clio's delegation grant (acting as the Clio agent). It needs no second or runtime-kind credential. In Gaia:

- the `ares` client holds `agent.delegate`;
- the Clio agent is bound to the `ares` client (agent binding, agaia-5395);
- the Clio agent's `delegationScopes` cover `doc.get docassist.get docassist.update user.get` (see aa-5394).

### Mnemosyne integration tests (Clio)

`tests/test_mnemosyne_integration.py` runs the Mnemosyne gateway and Clio's grounding against a **real** Mnemosyne
(contract v1) with an indexed Gaia repository, instead of the in-test fake. They are **skipped unless
`MNEMOSYNE_IT_URL`, `MNEMOSYNE_IT_TOKEN` (an agent token) and `MNEMOSYNE_IT_ACTED_FOR` (a user id who sees the
repository) are set**, so the default run and CI never call it.

```
MNEMOSYNE_IT_URL=http://localhost:PORT MNEMOSYNE_IT_TOKEN=... MNEMOSYNE_IT_ACTED_FOR=<user id>   python -m pytest tests/test_mnemosyne_integration.py -rs
```

Optional, each with a default or a skip message: `MNEMOSYNE_IT_MODEL` (a model the index knows, default
`Workspace`), `MNEMOSYNE_IT_NEW_SUBJECT` (one it does not), `MNEMOSYNE_IT_BAD_DRAFT` / `MNEMOSYNE_IT_GOOD_DRAFT` (a
draft that breaks a field-role convention, and its rewrite), `MNEMOSYNE_IT_NO_REPO_ACTED_FOR` (a user who sees no
repository). The stale test skips unless the index reports stale. No live model is called (the rewrite is a fake),
and tokens never appear in assertions (don't run with `-l`, and don't share failure output from a real index).

### Proactive integration tests (Clio)

Opt-in, like the tests above: each file is skipped without its env, so the default run and CI never call a service.

- `tests/test_clio_proactive_mnemosyne_integration.py` (same `MNEMOSYNE_IT_URL`, `MNEMOSYNE_IT_TOKEN`,
  `MNEMOSYNE_IT_ACTED_FOR`): learn takes proactive `accepted`, `edited` and `expired` outcomes. The conflict test also
  needs `MNEMOSYNE_IT_CONFLICT_SUBJECT` (a subject with a doc-vs-fact conflict) and `MNEMOSYNE_IT_CONFLICT_DOC_ID` (the
  doc whose claim is one side), and checks the conflict becomes a note on the block that says it.
- `tests/test_clio_proactive_gaia_integration.py`: needs `GAIA_URL`, `GAIA_CLIENT_ID`, `GAIA_CLIENT_SECRET` (the ares
  service client) and `GAIA_IT_DOC_ID` (a `mine` doc), `GAIA_IT_PROJECT_ID`, `GAIA_IT_AGENT_ID` (the project's AI
  agent), `GAIA_IT_PERSON_ID`. It reads the proactive config and creates a proactive row (closed failed at once).
  `GAIA_IT_OVER_BUDGET_DOC_ID` (a doc whose daily budget is spent) adds the `429 doc_budget` refusal test.
- `tests/test_clio_proactive_collab_simulation.py`: ana types in a `mine` doc and pauses; Clio's proactive run (fake
  models) makes one suggestion owned by her, another writer cannot accept it, an undecided one expires, and an asked
  run is unchanged. Run it like the collab simulation tests (`COLLAB_SIM_DIR`); it also skips until the Hermes
  harness supports the scenario field `aiMode`.

These write to the services they target: the Mnemosyne tests add `learn` records (a per-run project and doc
`clio-it-*` id) that are not cleaned up, so point `MNEMOSYNE_IT_URL` at a disposable index; the Gaia row test creates
one proactive Docassist row and closes it as failed.

```
python -m pytest tests/test_clio_proactive_mnemosyne_integration.py tests/test_clio_proactive_gaia_integration.py \
  tests/test_clio_proactive_collab_simulation.py -rs
```

### Collab simulation tests (Clio)

`tests/test_clio_collab_simulation.py` runs Clio's Ask and Review for real against the collab server as the
Hermes simulation harness serves it (`npm run sim:serve`, hermes `collab/docs/sim-serve.md`), with scripted people
typing while Clio works, a fake streaming model and a fake Docassist reporter. They are **skipped unless
`COLLAB_SIM_DIR` is set**, so the default run and Ares CI do not need Node or Hermes.

1. In a Hermes checkout that has the harness (`collab/scripts/sim-serve.js`), install the collab server's
   dependencies: `cd <hermes>/collab && npm install`. Use a current Hermes `dev`: Clio speaks the Deltos schema version in
   `app/schemas/collab_intents.py` (`SCHEMA_VERSION`, now 2), and the collab server refuses any other, so a harness on
   an older deltos fails every scenario with `schema_version`.
2. Run the tests with `COLLAB_SIM_DIR` set to that `collab` folder (needs `npm` on `PATH`):

   ```
   COLLAB_SIM_DIR=/path/to/hermes/collab python -m pytest tests/test_clio_collab_simulation.py
   ```

   Without it, the run reports the module as skipped with that reason.

`tests/test_clio_collab_watch_simulation.py` runs the proactive watch and observe gateways the same way (a ping on
a person's edit, authored changes on an observe session, the idle close, the `ai_mode` refusal). It also needs a
harness that lets a scenario set the doc's `aiMode`, and skips with that reason on an older Hermes checkout.

Each scenario starts its own harness process on a free loopback port (about two seconds each) and checks the final
doc the harness prints plus what was reported to the Docassist row (status, reason, usage). Prompts, tokens and doc
content are never logged. Support code (harness process, connector, fake model and reporter): `tests/collab_sim.py`.
