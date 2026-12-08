# Clio decisions

Agreed decisions for Clio, the doc agent in Ares. Add a new decision whenever Clio's behaviour is agreed or
changed.

| Field | Value |
|-------|-------|
| Status | Proposed |
| Scope | Clio: the doc agent module of Ares (modes, how it writes, its pipeline, where its knowledge comes from) |
| Primary code | None yet. The seed is the Clio PoC in `Pr4M/clio` (`server/clio/`: `document.py`, `gate.py`, `prompts.py`, `session.py`, `claude_stream.py`) |

---

## How to use this file

- Record Clio-owned choices only: when it acts, what it may write, how it decides, where its knowledge and
  feedback go. The doc server's intent API belongs to Hermes (D-027 to D-030), the `Agent` resource and its
  access rules to Gaia, workspace knowledge to Mnemosyne.
- These decisions are the foundation of the Docs + AI plan (Phase 0). They hold no code; implementation is
  planned separately.
- Mark open questions separately so they are not treated as settled policy.

---

## Architecture decisions

### D-001 — Clio is a module of Ares, defined as a regular Gaia Agent

| | |
|---|---|
| Status | Proposed |
| Decision | Clio, the doc agent, is a module of Ares, not a service of its own. A workspace turns Clio on by defining a regular Gaia `Agent` in that workspace (`workspaceId`, `name`, `rolePrompt`, `modelConfig`, `delegationScopes`). Clio's doc settings (gate and writer models, how eager it is, which modes are allowed) live in that agent's `modelConfig` for now. A dedicated agent type for doc agents is deferred. |
| Rationale | Ares already holds the model adapters and the Gaia gateway, so Clio needs no new service to deploy or turn off. A regular `Agent` gives Clio the identity, sponsor, workspace scope and delegation rules every other agent has, with no new Gaia resource. Agent types are an optimisation (typed settings, a type picker in the UI) that only pays off once there is more than one kind of agent with its own settings. |
| Implications | Clio's settings are untyped JSON until agent types exist, so Clio validates `modelConfig` itself and falls back to Ares env settings on unknown or missing keys. Ares stops being a service with a single caller (Gaia `core/services/LLM.php`) once Clio runs; the Ares boundaries in `CLAUDE.md` are updated in the issue that builds it. Today the `ares` service client may only read and write the search-embedding fields, so Clio needs a Gaia contract (with a linked Gaia PR) for how Ares reads an Agent's `modelConfig` and gets a token delegated by a user (D-003). Clio keeps no database: a doc session's state lives in memory and in the doc itself. The Clio agent's `delegationScopes` must cover `doc.get`, `docassist.get`, `docassist.update` and `user.get` (collab's agent hello reads `/user/me`); Gaia refuses a requested scope outside them with `invalid_scope`. |

---

### D-002 — Three modes: Asked, Proactive and Keeper

| | |
|---|---|
| Status | Proposed |
| Decision | Clio works in three modes. **Asked**: a person asks Clio to Ask (answer or draft something) or to Review (leave notes on the doc), and Clio acts for that person. **Proactive**: opt-in per person; while that person writes, Clio watches their edits and suggests sections or revisions on its own, acting for the person whose edit triggered it. **Keeper** (later): Clio watches for drift between docs and the workspace (code, records, decisions) and keeps decisions in docs up to date. Asked and Proactive are built first; Keeper is not built until they are in use. |
| Rationale | Asked is the least surprising mode and is useful on its own. Proactive is what the PoC showed to be valuable (sections that appear as you write) but it acts without being asked, so it must be the person's own choice and must act with that person's rights only. Keeper needs reliable workspace knowledge (D-005) and outcome data (D-006) first. |
| Implications | In Asked and Proactive mode every action Clio takes has one person it acts for: the requester in Asked mode, the person whose edit triggered it in Proactive mode. Clio never acts for a person who has not asked or opted in. Keeper acts with nobody asking or editing, so who it acts for (and who owns its suggestions, D-003) is undecided and must be settled before Keeper is built. Proactive mode is gated per doc and per person in Gaia (Gaia Docs D-013, agaia-5411, aa-5415): each doc has an AI mode (`Doc.aiMode`: `off`, `asked`, `mine`, `everywhere`) and each person may opt out of proactive AI on a doc (a `Docaioptout` row). Clio acts on its own only in `mine` (only in blocks the triggering person alone wrote) and `everywhere` (in any block no opted-out person wrote), never for an opted-out person, and never in a block whose author it does not know. It reads the mode and the opt-outs as the `ares` service (`doc.get`, `docaioptout.get`), then logs each proactive run itself: it creates a `proactive` Docassist row as the agent (`POST docassist {docId, kind: "proactive", requestedBy}`, with a token limited to `docassist.create`, which the agent's `delegationScopes` must include), and any refusal (mode, opt-out, budget 429) means no run. The row starts running; the run then goes the same way as an asked one, reporting its end and usage on that row. The entry point is `services/clio_proactive_starter.py`. What calls it (the watch, the rules and the gate) is D-008 to D-010; the human block authorship it needs comes from the doc server's agent feed. Asked mode is unchanged by all of this: a person's ask still starts a run at once, with no rules, gate or proactive limits, and acts for the requester as before. |

---

### D-003 — Clio writes only suggestions, through the doc server's intent API

| | |
|---|---|
| Status | Proposed |
| Decision | Clio writes to a doc only through the doc server's intent API (Hermes D-027): `propose`, `stream`, `note` and `stop`. It never sends raw Yjs updates and never joins a doc as a Yjs peer. Everything it writes is a suggestion or a note, owned by the person it acts for (D-002), and only a person accepts or rejects it. Each intent carries the read-set hash of the blocks Clio read, and Clio drops its work when the doc server refuses the intent because those blocks changed. |
| Rationale | The PoC kept conflicts away by writing only into Clio's own blocks and handing them to the human on accept; the intent API gives the same guarantee on a shared doc, with the doc server checking access and staleness. Owning the suggestion by the person Clio acts for keeps the doc's access rules and audit trail personal: Clio can never write what that person could not. |
| Implications | Clio calls the doc server with a token delegated by the person it acts for, not as a service with its own rights over docs. The intent messages, the hash and the lease rules are a contract to be written with the doc server (Hermes D-027) and Prometheus before Clio is built. The contract must also carry the ungrounded label (D-005) on a suggestion, and the doc server must tell Clio when a person accepts, edits or rejects a suggestion (doc server to Clio), since Clio keeps no state of its own (D-006). A refused intent is not an error to show the person: Clio may look again on the next trigger. |

---

### D-004 — Pipeline: cheap rules, then a gate model, then a writer model

| | |
|---|---|
| Status | Proposed |
| Decision | Clio decides and writes in three steps. **Rules**: cheap checks in code decide whether a change is worth a look at all (the person paused, enough new text, a sentence ended, not too many pending suggestions). **Gate**: a small, fast model decides whether to act and what to do (create or revise a section, its title and intent, a confidence); Clio validates that answer in code (no duplicate section, not a section the person rejected, confidence above the bar) before acting on it. **Writer**: a stronger model writes the suggestion, streamed to the doc as it is generated. Later, classifiers trained on people's outcomes (D-006) take over parts of the rules and the gate. In Proactive mode the rules are D-008's first pass and the gate runs only after they pass (D-009); Asked mode has no rules and no gate. |
| Rationale | Most edits need no action, and the PoC showed the gate says "wait" most of the time; the rules keep model calls off the edits that cannot matter, and a small gate model keeps the frequent decision cheap (gate decisions 1.3 to 4.4 s, writes about $0.015). Validating the gate's answer in code means a bad model answer cannot create duplicates or bring back a rejected section. Streaming the writer's output gives the person something to read within about a second and lets them stop it early. |
| Implications | The gate and writer models, the thresholds and the pending limit come from the agent's `modelConfig` (D-001) with defaults from env, never from code; the gate's model is the `gate` role of D-007 (`models.gate`, else `model`, else `CLIO_MODEL`), so it can be a smaller model than the writer's. The gate and writer go through Ares's model adapters (`adapters/base_ai_adapter.py`), so a provider can change without changing Clio. Stopping a suggestion while it streams interrupts the writer and sends `stop`. |

---

### D-005 — Knowledge comes from Mnemosyne; missing or stale knowledge is labelled, not a pause

| | |
|---|---|
| Status | Proposed |
| Decision | Clio grounds what it writes in workspace knowledge from Mnemosyne: `facts` for what the doc touches (models, fields, conventions, decisions) and `validate` to check a suggestion against them before it is offered. When the knowledge it needs is missing or stale, Clio still makes the suggestion but labels it **ungrounded**, so the person knows it was not checked against the workspace. |
| Rationale | The grounding experiment (aa-5259) showed the value: with a ~2k-token workspace context, Clio's Fields tables passed 48 of 48 Gaia convention checks, against 16 of 48 without it, for about 1.5 s more and $0.004 more per write. Pausing Clio whenever knowledge is missing would make it silent for exactly the new work people most want help with; a label keeps it useful and honest. |
| Implications | Clio does not mine repositories or Gaia records itself (the PoC's `grounding/mine.py` is a stand-in). Mnemosyne's API (facts, validate) and its "indexed as of" date on every fact are a contract to be written with Mnemosyne; Clio decides what counts as stale from that date. The ungrounded label is part of the suggestion the doc server stores (D-003), so Prometheus can show it. |

---

### D-006 — Accept, edit and reject outcomes go to Mnemosyne's learn

| | |
|---|---|
| Status | Proposed |
| Decision | When a person accepts, edits and then accepts, or rejects one of Clio's suggestions, Clio sends that outcome to Mnemosyne's `learn` as feedback: the suggestion, what the person kept or changed, the outcome, the mode and whether it was grounded. Clio also uses a rejection at once within the doc session: it does not suggest the same section again. Proactive suggestions add two outcomes: **proactive** (the mode field of the feedback says the suggestion was not asked for) and **expired** (nobody answered it before Clio's expiry, D-010). The kept text is taken from the doc server's feed, which reports what is in the block after the person's accept or edit; Clio does not diff the doc itself. Learn is the only place Clio sends outcomes: collab already records accept, edit and reject in Gaia `docassistdecision`, so Clio does not write them again. |
| Rationale | People's outcomes are the only honest measure of whether Clio helps, and they are the training data for the classifiers of D-004 and for the conventions Mnemosyne learns. Sending them to Mnemosyne, not keeping them in Ares, keeps Ares without stored data and puts all workspace knowledge in one place. |
| Implications | The feedback message is part of the Mnemosyne contract. When Mnemosyne is off or unreachable, outcomes are dropped (logged as such), and Clio keeps working. What `learn` does with feedback, and when a learned convention becomes a fact, is Mnemosyne's decision. Feedback carries no more of the doc than the suggestion and its edited form. |

---

### D-007 — The acting agent's `modelConfig` and the project's provider come with the request

| | |
|---|---|
| Status | Accepted (aa-5399) |
| Decision | Gaia sends the acting agent's `modelConfig` (the Agent's JSON object) and the project's `provider` (Projectai) in the body of `POST /clio/requests`, as optional fields beside `agentId`. Clio reads this shape: `{"model", "maxTokens", "models": {"writer", "validator"}}`. `writer` is the model that writes the Ask and Review answers, `validator` the one that rewrites a draft that broke workspace conventions (D-005); the `gate` role is the model of the proactive gate (D-004, D-009) and is read the same way. A role's model is `models.<role>`, else `model`, else `CLIO_MODEL`, else the adapter's default; `maxTokens` falls back to `CLIO_MAX_TOKENS`. A missing or invalid key falls back (D-001); unknown keys are ignored. A provider other than the one Ares runs Clio on (`AI_PROVIDER`) fails the request with `provider_not_supported` before any session or model call; a model the provider refuses (HTTP 404) fails it with `model_not_found`. Neither falls back to another provider or model. |
| Rationale | Gaia already loads the Projectai row and the agent to accept the request, so sending the config costs no extra call and needs no new ACL, where reading `GET agent/<id>` with the agent's token would need `agent.get` in every Clio agent's delegation scopes and an ACL rule letting an agent read its own row. The run also uses the config as it was when the request was accepted. Failing on a refused model or provider tells the agent's owner what to fix; a silent fallback would run on a model nobody chose and hide the misconfiguration. |
| Implications | Both fields are optional, so Ares accepts them before Gaia sends them (Ares first, then the Gaia change in `core/services/LLM.php`). Changing the model for a project is an edit of its agent's `modelConfig`, not an Ares deploy. Prices stay in Ares env (`CLIO_MODEL_PRICES`): a model without a price costs 0. A second provider needs a Clio adapter (and handlers) per provider; until then Ares supports exactly one. |

---

### D-008 — Proactive trigger: Clio watches the doc through collab and acts on settled changes only

| | |
|---|---|
| Status | Proposed |
| Decision | In Proactive mode Clio observes a doc session through the doc server's collab connection (the agent feed of Hermes D-027): it is told about edits and does not poll the doc or Gaia. A change is **settled** when the person has stopped editing the block for a quiet period; while anyone is typing in the block, Clio waits and looks again on the next settled change. The **first pass** runs on a settled change and is deterministic: the rules of D-004 (enough new text, a sentence ended, the person's mode and opt-outs of D-002, the limits of D-010) plus Mnemosyne's `validate` on what is already written. It makes no model call. |
| Rationale | Most edits need nothing, so the first pass has to be free: no polling means no load on idle docs, and waiting while someone types stops Clio from answering text that is about to change. Running `validate` first lets Clio spot a doc that already breaks workspace conventions without paying for a model. |
| Implications | The quiet period, the minimum new text and the other thresholds are `modelConfig` keys with env defaults (D-004). Without a watch connection (collab down) Clio does nothing proactive; Asked mode still works. Mnemosyne off or unreachable means the first pass skips `validate` and the suggestion is labelled ungrounded (D-005). |

---

### D-009 — A Docassist row exists only once the rules pass, so every model call has one

| | |
|---|---|
| Status | Proposed |
| Decision | Clio creates the `proactive` Docassist row (D-002) only after the first pass of D-008 passes. From then on every model call, the gate's and the writer's, runs on that row and reports its usage there. When the gate declines, or Clio's validation of its answer rejects it (D-004), Clio closes the row as ended with no suggestion. A change the rules reject creates no row. |
| Rationale | A row per model call keeps usage, the daily budget (D-010) and the audit trail exact, with no model spend outside Gaia's records. Creating a row per edit would flood Gaia with rows for edits the rules already discard. |
| Implications | A gate decline is a normal, closed row, not an error, and counts in usage but not against the open-suggestion limit. Gaia refusing the row (mode, opt-out, budget 429, D-002) means no run. |

---

### D-010 — Proactive suggestions are owned by the person, and limited per doc

| | |
|---|---|
| Status | Proposed |
| Decision | **Ownership**: a proactive suggestion is `ownerOnly` (D-003): only the person it acts for sees it. Clio suggests only in that person's own blocks, unless the doc's AI mode is `everywhere` (D-002). **Limits** are per doc: how many suggestions may be open for one person, and how long one may stay open before it expires, are enforced by Clio, with defaults from env (and per-doc values from `modelConfig` or the doc's Gaia settings). The **daily budget** is enforced by Gaia as `doc_budget`: once Gaia refuses a row with 429, Clio pauses proactive work on that doc until UTC midnight and does not retry before then. An expired suggestion is withdrawn and sent to learn as `expired` (D-006). |
| Rationale | A suggestion nobody asked for must not clutter the doc or show another person's work: ownership and a small open limit keep it quiet. The budget has to be one number for all Ares instances, so Gaia, which already records usage, holds it, and Clio only reacts. Pausing until a fixed time avoids a stream of refused calls. |
| Implications | Clio keeps the open and expiry counts in memory (D-001, no database): after an Ares restart it rebuilds them from the doc server's feed and may briefly allow one extra suggestion. The pause is also in memory; a restart ends it and the next Gaia 429 starts it again. |

---

### D-011 — A disagreement between the doc and its sources becomes a review note, not a rewrite

| | |
|---|---|
| Status | Proposed |
| Decision | When Mnemosyne's conflicts report that what the doc says disagrees with its sources (code, records, decisions), Clio leaves a **note** (D-003) on the passage saying what disagrees with what and where the source is. It does not rewrite the passage. The person decides which one is right. |
| Rationale | Clio cannot know whether the doc or the source is wrong: the doc may describe the intended change. A note keeps the person in charge and carries no risk of overwriting a decision. |
| Implications | A conflict note counts as a suggestion for the limits of D-010. The note is built from Mnemosyne's report with no model call unless the report needs rewording; if it does, the model call follows D-009. Keeper (D-002) may later change what is done with conflicts. |

---

## Open questions

- When agent types are worth adding, and which further Clio settings (thresholds, modes) join `modelConfig` (D-007
  settles the model keys).
- How long a doc session may keep its gate and writer context warm (the PoC recycles its processes after a few
  turns), and the cost limit per person or per workspace.
- When Keeper mode starts, what counts as drift, and whom Keeper acts for (D-002).
- The Gaia contract for how Ares gets a user-delegated token (D-003); `modelConfig` comes with the request (D-007).
- How the doc server reports suggestion outcomes to Clio, and where the ungrounded label sits in the intent
  messages (D-003, D-005, D-006).
