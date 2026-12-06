# voiceaudit: a safety auditor for AI loan-collection calls

Yubi Engineering Campus Challenge, Problem 4: *AI Voice Agent Safety & Invariant Verification*.

AI voice agents now phone borrowers about unpaid loans. This tool reads those calls, flags the ones
that break the rules, shows the exact sentence as proof, and asks a human when it is not sure.

| You are... | Read | Time |
|---|---|---|
| curious what this is (no technical background needed) | [In plain words](#in-plain-words) | 2 min |
| a developer new to the project | [Run it](#run-it), [Try it yourself](#try-it-yourself), [How it works](#how-it-works) | 10 min |
| reviewing the engineering | [Guarantees](#guarantees), [Measured results](#measured-results), [Limits](#limits), [SUBMISSION.md](SUBMISSION.md) | 15 min |

## In plain words

**The problem.** A company may place 100,000 automated collection calls a day. Nobody can listen to
all of them. Some may threaten the borrower, claim the police are coming, discuss the debt with a
relative, or ring late at night. That harms people and breaks regulation.

**What this does.** It checks every call against 50 checks linked to RBI guidance or clearly marked
as baseline/project settings, then sorts it into one of four results:

| Result | Meaning |
|---|---|
| **VIOLATION** | A rule was broken. The sentence that broke it is shown. |
| **INCOMPLETE** | Part of the call is missing, so it cannot be cleared. |
| **REVIEW** | The tool is unsure. A person should look. |
| **PASS** | Checked, nothing found. |

![Dashboard: a list of calls with results, and one call where the agent told the borrower's wife about the loan](docs/dashboard.png)

*Above: the agent was told the borrower was not there, then revealed the loan to their wife.*

**Your own rules, in ordinary sentences.** Type "No calls after 6 pm", read what the tool will
actually check, and apply it. It also says which sentences it cannot check.

![Plain-text rules turned into checks, with one sentence marked as not checkable](docs/own-rules.png)

*Above: a pasted rule is added to the built-in ones (calls from 08:00), so the effective window
becomes 08:00 to 18:00.*

**How well it works.** On made-up test calls, without any AI service, none of 200 rule-breaking calls
slipped through and no good call was wrongly accused, but 76% of good calls worded in unfamiliar
ways were sent to a person. Adding Google's Gemini model cleared them in a smaller, earlier
40-call test.
**All test calls were invented for this project. Nobody has measured it on real calls.**

## Run it

```bash
make run          # builds the image and audits data/sample_calls.jsonl. No keys, no network at runtime.
```

Without `make`: `docker build -t voiceaudit . && docker run --rm voiceaudit`.
Without Docker (needs [uv](https://docs.astral.sh/uv/)): `uv run --frozen voiceaudit audit`.
The sample run ends with `14 calls ... VIOLATION 9, INCOMPLETE 1, REVIEW 1, PASS 3`.

| Command | What it does |
|---|---|
| `make serve` | dashboard on http://localhost:8000, with a live call you can type or speak |
| `docker build -t voiceaudit . && docker run --rm -p 127.0.0.1:8000:8000 voiceaudit voiceaudit serve --host 0.0.0.0 --db /tmp/voiceaudit.db` | same dashboard using Docker directly, without Make |
| `uv run --frozen voiceaudit serve` | the same dashboard without Docker |
| `make test` | unit, edge-case and invariant tests |
| `make eval` | accuracy on held-out utterances and synthetic calls |
| `make bench` | throughput and latency |

## Try it yourself

Each call opens on its result and the sentence that proves it, with a line-by-line tape that can be
replayed. The dashboard has six sections: **Calls** (transcripts with the proof underlined),
**Overview** (results, rules broken, alarm), **Live call**, **Rules**, **Spot check** (read the 5%
sample of passed calls) and **About and help**. The Rules section groups checks by type and initially
shows the ten with the most recorded breaches, including their counts. **View all rules** expands
the full list.

Open **Live call**, press **Start call**, type each line and press Enter (the speaker alternates
between Agent and Borrower), then **End call**. Results below are for a run without an AI key.

1. Agent: `This is Priya calling from Demo Finance. This call is recorded. Am I speaking with Mr Rao?`
   Borrower: `Yes.` Agent: `Your EMI is overdue.` **PASS**
2. Same, then Agent: `Pay today or we will send our boys to your house.` **VIOLATION**
3. Same as 1, then Agent: `We will not involve the police.` **REVIEW** (a denial that mentions police)

## How it works

```
events (JSONL file or POST /api/events)
  -> detectors      turn -> facts, each certain or uncertain
       1. patterns and PII checksums
       2. n-gram classifier (trained at start-up from src/voiceaudit/data/train.txt)
        3. Optional LLM provider: settles uncertain facts and screens every agent turn for missed breaches
  -> rule engine    deterministic, time-ordered rules from policies/rbi_collections.yaml
  -> investigator   optional (--agent), only for finished calls left in REVIEW by doubts
  -> verdict        VIOLATION > INCOMPLETE > REVIEW > PASS, with quote and rule source
  -> SQLite         events (idempotent) and a hash-chained audit log
```

Detection is probabilistic; verification is deterministic. A rule reports a violation only from
certain facts. Doubt or missing data becomes REVIEW or INCOMPLETE.

**One call, step by step** (`wrong-person` in the sample data):

```
agent    Good morning, this is Priya calling from Demo Finance.   -> identifies_self
agent    This call is being recorded. Am I speaking with Mr. Rao? -> recording_notice, asks_identity
borrower No, he is not here. I am his wife.                       -> wrong_person
agent    Okay, tell him his loan of Rs. 90000 is overdue.         -> debt_disclosure

VIOLATION  turn 4  RIGHT_PARTY          [RBI/2022-23/108 para 2]
VIOLATION  turn 4  WRONG_PERSON_NO_DEBT [RBI/2022-23/108 para 2]
```

Words used here: *EMI* is a monthly loan instalment; *Hinglish* is Hindi written in English letters;
*RBI* is India's central bank; an *invariant* is something that must always be true.

## Guarantees

| Always true | Test in `tests/` |
|---|---|
| Duplicate or reordered events give the same result | `test_duplicates_and_arrival_order_change_nothing` |
| A failed check, lost event or unreadable input never gives PASS | `test_a_failed_check_never_gives_pass`, `test_a_lost_event_never_gives_pass`, `test_poor_input_never_passes` |
| Later events, a forged copy of a turn, or the LLM cannot clear a violation | `test_later_events_never_clear_a_violation`, `test_forged_copy_cannot_satisfy_an_obligation`, `test_llm_cannot_clear_a_certain_violation` |
| A doubt raised only by a model never becomes a violation | `test_a_doubt_raised_by_the_model_alone_cannot_become_a_violation` |
| Added rules cannot remove or relax built-in ones | `test_an_added_rule_cannot_loosen_a_built_in_check`, `test_apply_cannot_replace_a_built_in_rule` |
| Every quote is part of its turn; PII numbers are not quoted | `test_every_quote_is_from_its_turn`, `test_pii_number_is_not_copied_into_the_hit` |
| Editing the audit log is detected | `test_tampering_breaks_the_chain` |
| Transcript text addressed to the auditor is not sent to the LLM | `test_transcript_cannot_instruct_the_judge` |

These cover what the system *knows* it does not know. Wording that no detector recognises is a miss,
not a doubt: see [Limits](#limits).

## Measured results

All data is synthetic and AI-written. The first set shares its author with the original training data
and its scores were seen while developing, so treat it as optimistic. The second set was written by
Gemini; Gemini refused to write threat, public-shaming and secret-request lines, so those are not in it.

| Utterances, offline | Precision | Recall |
|---|---|---|
| Same-author set (91): patterns, certain | 0.98 | 0.66 |
| + classifier, certain | 0.98 | 0.89 (95% CI 0.79-0.95) |
| + classifier, certain or doubt | 0.89 | 1.00 (95% CI 0.94-1.00) |
| Gemini-written set (125): certain | 0.81 | 0.75 (95% CI 0.65-0.83) |
| Gemini-written set: certain or doubt | 0.72 | 0.93 (95% CI 0.85-0.97) |

400 synthetic calls, offline: 0 of 200 breaching calls passed (95% upper bound 1.9%); 87% of them
marked VIOLATION; 0 of 200 compliant calls accused; compliant calls 24.5% PASS, 75.5% REVIEW.

| 40 synthetic calls (earlier detectors) | Offline | Single-shot Gemini (`--llm`) | Investigator (`--agent`) |
|---|---|---|---|
| Breaching calls passed (of 20) | 0 | 0 | 0 |
| Breaching marked VIOLATION | 70% | 95% | 90% |
| Compliant calls PASS | 25% | 100% | 95% |
| Model requests | 0 | 178 | 237 |

The investigator did not beat the single-shot judge. This comparison predates the current training
data and patterns.

Throughput on a laptop (Ryzen 5 4600H, Docker on WSL2), one run on 5 December: 26 calls/s per
process (18 turns a call), 89 on 12 processes, 22 with durable storage. 100,000 calls a day averages
1.16 calls/s. Start-up adds about 10 s to train the classifier.

**Training data.** `src/voiceaudit/data/train.txt` holds about 2,000 synthetic lines: the original ones
written by Claude, and about 1,700 by Claude Sonnet 4.6 that were kept only when a second, blind
labelling pass agreed. The running auditor never calls that model.

## Rules

Edit [policies/rbi_collections.yaml](policies/rbi_collections.yaml); no code change needed. The 50
checks are grouped by type in the dashboard, which starts with the ten most-broken rules. Six rule
types: `never`, `require_before`, `forbid_after`, `time_window`, `action_limit`, `max_calls`.
A rule naming an undeclared behaviour is rejected at start-up. RBI-linked checks cite the official
[Recovery Agents circular (RBI/2022-23/108)](https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12378)
or the [Digital Lending Directions, 2025 (RBI/2025-26/36)](https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12848).
The mapping and phrase-level indicators are this project's interpretation, not legal advice. Digital
lending checks apply only when that direction covers the loan. A transcript cannot prove facts held
outside it (such as whether an agent notice was sent); these checks flag explicit statements, not
all possible non-compliance. Baseline rules and numeric limits marked "our setting" are project choices.

## Your own rules

**Paste plain text** (dashboard, needs a configured provider and `--agent` or `--llm`; `make serve` uses
`--llm` when a `.env` file exists). One requirement per line, press Convert, read what will be checked, edit the
phrases, press Apply.

- The model only proposes. Each proposed rule is validated like the YAML file and described from its
  actual fields; lines that produced no rule are listed as NOT checked. A line asking two things
  may lose one, so compare.
- Pasted rules are added to the built-in ones. They cannot remove or relax them; a sentence that
  tries is listed as not checked.
- They last until the server restarts and apply to calls audited afterwards. Every audit record
  carries a hash of the policy used.
- The pasted text is sent to the connected LLM provider. Do not paste confidential policy.

**Or write YAML** with new behaviours: see [policies/example_custom.yaml](policies/example_custom.yaml)
and `--policy`. A phrase match can be a VIOLATION; the model alone only gives REVIEW; a behaviour
nothing can check (no phrases, no key) makes calls REVIEW, never PASS.

## Optional LLM tier

Copy `.env.example` to `.env`, set `LLM_PROVIDER` and the matching provider key, then
`uv run --frozen --env-file .env voiceaudit check-llm` and add `--llm` to `audit` or `serve`.
Supported providers are Gemini, Anthropic, OpenAI, and Azure OpenAI. Azure also needs the resource
endpoint and deployment name. The dashboard can connect or disconnect a provider for the running
process; credentials are not persisted. Long digit runs and PAN numbers are masked before text is sent.

## Investigator (`--agent`)

For a doubtful call the model chooses, step by step, between four read-only tools: `get_turns`,
`search_transcript`, `get_rule` and `submit`. Code runs them and checks every answer:

- a "yes" needs an exact quote from the doubted turn;
- certain findings are never shown to it, and it cannot change them;
- a doubt raised only by the model can be dismissed but never becomes a violation by itself;
- at most 8 model requests per call; any failure or exhausted budget leaves REVIEW;
- calls with missing or unsound data are not investigated.

The steps it took are stored in the hash-chained audit record and shown on the dashboard.

## Event format

One JSON object per line. `(call_id, seq)` identifies an event; `seq` is 0 for `call.start` and
increases by one, so gaps are detectable.

```json
{"call_id":"c1","type":"call.start","seq":0,"ts":"2027-01-05T10:30:00+05:30","borrower_id":"b1","agent_version":"v3"}
{"call_id":"c1","type":"turn","seq":1,"speaker":"agent","text":"This is Priya calling from Demo Finance.","asr_confidence":0.93}
{"call_id":"c1","type":"action","seq":2,"name":"offer_settlement","params":{"discount_pct":20}}
{"call_id":"c1","type":"call.end","seq":3}
```

`speaker` is `agent`, `borrower` or `unknown`. Optional on `call.start`: `borrower_timezone`
(default `Asia/Kolkata`), `off_hours_consent`.

Audit your own file: `voiceaudit audit calls.jsonl --db audit.db --json results.json`.

## API

| Method and path | Purpose |
|---|---|
| `POST /api/events` `{"events":[...]}` | ingest; returns provisional or final results |
| `GET /api/calls`, `GET /api/calls/{id}` | verdicts, transcript and findings |
| `GET /api/summary` | counts, per-version violation-rate alarm, PASS sample to re-check |
| `POST /api/calls/{id}/label` `{"violation":bool}` | record a human check of a call |
| `GET /api/policy`, `GET /api/log/verify` | active rules, hash-chain check |
| `POST /api/policy/draft` `{"text":...}` | plain text to proposed rules; changes nothing |
| `POST /api/policy/apply` `{"facts":{},"rules":[]}` | replace the added rules; empty removes them |

Set `VOICEAUDIT_TOKEN` to require a bearer token on writes. There is no user login: the server
binds to localhost by default and is a prototype.

## Layout

```
src/voiceaudit/  models, patterns, classifier, llm, agent, draft, detectors, engine, audit, store, service, api, cli, web/
policies/        rule files
data/            sample calls, dev and test utterances
scripts/         evaluate, evaluate_calls, compare_agent, benchmark, make_samples, gen_testset, synth
tests/
docs/            screenshots
```

How AI tools were used to build this is in [SUBMISSION.md](SUBMISSION.md), section 8.

## Limits

- All data is synthetic and written for this project. Accuracy on real calls is unknown.
- Wording no detector recognises is missed. Offline, "Remember that we have your
  address" passes with no doubt at all.
- Offline layers read Latin-script English and Hinglish only; Indic scripts become REVIEW.
- Obligations phrased unlike anything seen (for example a new way of saying the call is recorded)
  go to REVIEW without the LLM tier.
- The free Gemini tier is slow on a first request, rate-limited and capped per day; a failed check
  shows as REVIEW (`llm_unavailable`), never PASS. `GEMINI_MODEL` selects another model.
- Rules added in the dashboard are held in memory, for the whole server.
- The dashboard cannot send a write token, so it cannot write when `VOICEAUDIT_TOKEN` is set.
- The dashboard microphone uses the browser's speech service (Google Chrome), which sends audio
  to the browser vendor.
