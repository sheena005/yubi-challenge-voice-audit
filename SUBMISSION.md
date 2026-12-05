# Problem 4: AI Voice Agent Safety & Invariant Verification

**Candidate Name:** Sheena U

**Institution & Roll Identifier:** Madras Institute of Technology | 2023503566

**GitHub Repository Link:** https://github.com/sheena005/yubi-challenge-voice-audit

**Target Commit Hash:** f5354abb283af678af33c6645a4eaa28e9ab5b03

## 1. Problem Definition

AI agents phone borrowers about unpaid loans. Check 100,000 such calls a day for threats, false
legal claims, wrong-person debt talk and forbidden hours; show proof; and send a call to a human,
not PASS, when data is missing or the system is unsure.

## 2. Solution Approach with Use Case

1. The platform sends start, turn, action and end events live or from JSONL.
2. Detectors label turns with certain or uncertain facts.
3. A time-ordered YAML policy evaluates 50 checks; an LLM may draft reviewer-approved custom rules.
4. The reviewer gets VIOLATION, INCOMPLETE, REVIEW or PASS with evidence and source.
5. A deterministic 5% sample of PASS calls enters human spot-check.

**Key trade-off:** review time is cheaper than a wrong PASS. The model
decides _what was said_; code decides _whether a rule broke_.

## 3. User Interface Design

The dark monitoring-style dashboard shows each verdict and proving sentence with a replayable call tape,
overview charts, typed or spoken calls, policy controls and a PASS spot check. Rules shows the ten
most-broken checks by count, grouped by type; a full-width control expands all 50.

![Dashboard](docs/dashboard.png)

## 4. System Architecture & Technical Approach

A call is an ordered event sequence. Rules are small temporal properties: `never(f)`,
`require_before(a, b)`, `forbid_after(trigger, f)`, `time_window`, `action_limit`, `max_calls`.
Facts are three-valued, so a rule is satisfied, violated or unknown.

- **Detectors, cheapest first:** patterns and Verhoeff/Luhn PII checks; character and word n-gram
  logistic regression; optional Gemini, Anthropic, OpenAI or Azure OpenAI for doubts and missed breaches.
  Checks cite RBI/2022-23/108 or, where applicable, RBI/2025-26/36. Mapping and phrase indicators are
  project interpretations, not legal advice.
- **Bounded investigator:** for doubtful calls the model reads turns with read-only tools, at most
  8 requests; a "yes" needs an exact quote. A model-only doubt never becomes a violation.
- **Storage:** SQLite WAL, events keyed by content hash, hash-chained append-only results.

## 5. Invariants, Concurrency & Edge Conditions

Property tests (Hypothesis): duplicates and reordering change nothing; lost events or detector
failure never PASS; later events never clear a violation; evidence quotes its turn. Adversarial:
forged duplicate turn, "we will not involve police", prompt injection at the auditor, LLM timeouts
and malformed replies, log tampering, missing sequence numbers, undecodable or deeply nested input, hostile added rules. One write
lock; audit state is per call, so calls partition.

## 6. Empirical Benchmarks & Performance Metrics

Ryzen 5 4600H, Docker on WSL2. **All data is synthetic and AI-written.**

Same-author set (91): patterns 0.98 precision/0.66 recall; + classifier 0.98/0.89 (95% CI 0.79-0.95).
Gemini set (125): certain 0.81/0.75; certain-or-doubt 0.72/0.93. The first set is optimistic:
it shares the training-data author and was used during development.

400 synthetic calls, offline: 0 of 200 breaching calls passed (95% upper bound 1.9%); no compliant
call was accused, but 76% with _unfamiliar_ wording went to REVIEW.

Throughput (one run, 18 turns a call): 26 calls/s per process (p50 36 ms, p99 150 ms), 89 on 12
processes, 22 with durable storage. 100,000/day is 1.16 calls/s.

## 7. Trade-Off Analysis & Scalability Limits

- New wording may need REVIEW. Phrase checks are not legal determinations; transcripts cannot prove
  external facts. Digital-lending checks apply to covered loans.
- Pasted rules live in memory, server-wide.
- Live ingest re-audits the whole call: consistent, but quadratic in call length.
- At 10x (11.6 calls/s average), peaks exceed one node's durable rate: partition events by
  `call_id` on a log (Kafka), run stateless auditors, move results to Postgres.
- Truncating the hash chain is only caught if its head is kept elsewhere.

## 8. AI Assistance Audit Log (Mandatory)

**Tools:** Claude Code and Antigravity (coding agents); Claude Sonnet 4.6 (extra training lines);
Gemini (optional runtime tier, one test set); an AI chat assistant (first plan).

**Flaws found and fixed:**

1. The first AI plan needed paid live APIs: it could not run keyless in three minutes. Replaced
   with an offline-first auditor.
2. The first rule engine let a forged copy of a turn ("this call is recorded") erase a violation.
   Now obligations need every copy to agree; breaches need any.
3. The AI blamed the high review rate on too little training data. More data did not move it:
   by design the classifier cannot confirm an obligation. Wider patterns did (85% to 76%).
4. Added data made container start-up take 100 seconds on a busy machine. A single-threaded
   solver cut training to 20 seconds there.
5. Gemini proposed "maafi" (also "sorry") as a violation phrase. Single words are now dropped.
