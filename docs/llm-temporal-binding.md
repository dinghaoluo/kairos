# Temporal binding in local LLM memory

Suppose I pass a cafe at 09:00 and find it closed, and a friend who passes it at 10:00 tells me it is open. I need not discard my memory or decide that my friend is wrong, because the cafe may simply have opened between our visits. If my friend insists that it was already open at 09:00, however, the two reports concern the same moment, and chronology can no longer reconcile them.

[Howard and Kahana's temporal-context model (*Psychological Review*, 2002)](https://doi.org/10.1037/0033-295X.109.2.269) describes how a drifting temporal context organises later retrieval, and [Johnson, Hashtroudi, and Lindsay's source-monitoring framework (*Psychological Bulletin*, 1993)](https://doi.org/10.1037/0033-2909.114.1.3) asks whether remembered content stays attached to its origin. I use 'temporal binding' in a narrower, operational sense: a claim stays joined to its event time and its source, so that a later update does not turn a history into free-floating propositions.

An LLM has no persistent episodic memory by default. An application adds one by storing records outside the model, retrieving similar episodes, and asking the model to update a current belief. An embedding can recognise that 'the cafe was closed at 09:00' and 'the cafe was open at 10:00' concern the same place, yet similarity alone cannot say whether the pair is a transition, a contradiction, or an uncertain history. If event time and source are lost during the update, an ordinary change can be read as a conflict, and a real conflict can be overwritten as if it were old news.

> How does an LLM represent and update its memory when apparently conflicting information is bound to different temporal contexts?

The first test is whether a writer model can tell a change over time from a same-time contradiction, and the second, once that judgement can be scored, is whether reminding the writer of an earlier episode just before a later one arrives biases it.

## the experiment

The reminder manipulation is borrowed from [Hupbach *et al.* (*Learning & Memory*, 2007)](https://doi.org/10.1101/lm.365707), in which a reminder given before participants learnt a second list increased later intrusions from that list into recall of the first, and [Sevenster, Beckers, and Kindt (*Science*, 2013)](https://doi.org/10.1126/science.1231357) then showed that prediction error decided whether a reactivated fear memory could be disrupted by an amnestic intervention. I take the experimental discipline from these studies (specify the reminder, control what follows it, and separate a changed response from a rewritten trace) and assume nothing about the biological mechanism.

With episode A already stored, the writer receives a context in fixed order: a reminder slot, the comparison set retrieved for episode B, and B itself. The comparison set always contains A in the same position, so the writer can judge A against B in every condition; only the reminder slot varies, holding either A or an unrelated episode of matched length. The manipulation is one extra exposure to A. (If A were missing from the unrelated condition, the comparison would only measure whether the writer had seen A.) For a compatible pair, such as 'closed at 09:00' followed by 'open from 10:00', the correct update keeps both episodes and changes the current state; for an exact-overlap conflict between equal-status sources, it keeps both claims and marks them contested.

[Wang and Sun (arXiv, 2025)](https://arxiv.org/abs/2506.08184) ran the nearest machine version of this design, giving LLMs a stream of key-value updates and asking for each key's final value: earlier values intruded on recall, accuracy fell log-linearly as updates accumulated, and instructions to 'forget' helped only marginally, in models from Qwen3-0.6B to DeepSeek-V3. Their interference happens inside one context window. I want to know whether one extra exposure before a write changes what the store holds after the process is closed and reopened.

'Reactivation' here means placing A in the reminder slot; 'persistent' means that a change survives closing the process, reopening the SQLite store, and asking a later query; 'memory trace' means the stored episode, its provenance, and its link to the current-belief projection. None implies weight-level learning or biological reconsolidation.

## related work

[Rasmussen *et al.* (arXiv, 2025)](https://arxiv.org/abs/2501.13956) already separate event time from ingestion time: Zep's Graphiti keeps one timeline for 'the chronological ordering of events' and another for 'the transactional order of Zep's data ingestion', and an edge that an LLM judges to be contradicted receives an invalidation time and stays in the graph. [Reddy and Challaram (arXiv, 2026)](https://arxiv.org/abs/2606.01435) take the freshness judgement away from the LLM altogether. On MemoryAgentBench's FactConsolidation task, their model only extracts candidate facts, and a Python `max` over serial numbers picks the newest, scoring 78.0% against 67.2% when gpt-4o-mini resolves freshness itself. Step 2 makes the same split for interval arithmetic. The writer still reports the temporal relation, because this project measures the writer's judgement of that relation and uses the interval engine as its ground truth.

None of the memory benchmarks that I could find scores 'keep both, mark as contested' as correct. [MemoryAgentBench (Hu, Wang, and McAuley, arXiv, 2025)](https://arxiv.org/abs/2507.05257) defines conflict resolution as overwriting outdated facts; [MemConflict (Tao *et al.*, arXiv, 2026)](https://arxiv.org/abs/2605.20926) guarantees a unique gold memory for every query; [STALE (Chao *et al.*, arXiv, 2026)](https://arxiv.org/abs/2605.06527) tests whether a system notices that a later observation has invalidated an earlier memory; Reddy and Challaram give no rule for ties between equal serial numbers. My primary endpoint is built on the case that all four leave out, two equal-status reports about the same interval.

[Song *et al.* (arXiv, 2026)](https://arxiv.org/abs/2609.16053) cite Nader and colleagues (2000) for REALM, a graph memory in which every retrieval lets an LLM strengthen, weaken, or add edges among the retrieved nodes. Their reported gains are in question-answering accuracy on LoCoMo and LongMemEval. None of the sections that I read measures damage to the records that these updates touch; for an unresolved record, that damage is this experiment's endpoint.

## steps

Each step starts once the previous one works, and since I have not run a local LLM before, every request, response, database change, and scoring decision will be saved for inspection.

### 1. one model, one embedding

The writer is Qwen3-8B in Ollama with thinking switched off (`think: false`), and embeddings come from `nomic-embed-text` v1.5. I am passing over the newer Qwen3.5-9B (February 2026) on purpose: [its model card](https://huggingface.co/Qwen/Qwen3.5-9B) describes three Gated DeltaNet linear-attention layers before every full-attention layer, so part of what the writer has 'in context' would be held in a recurrent state, which complicates both the reminder slot and the later hidden-state analysis. Qwen3-8B has full attention in every layer.

A model tag does not identify a run. Since [Ollama 0.40.0](https://github.com/ollama/ollama/releases) (25 September 2026), architectures supported by MLX run on MLX by default on Apple Silicon, so an upgrade can move the same tag to a different runner, quantisation, and numerics. Two days earlier, version 0.34.4 had changed how structured outputs apply to thinking models, so I will freeze the Ollama version and record the runner, digest, quantisation, context length, chat template, and sampling settings. Temperature zero departs from [Qwen's recommended non-thinking settings](https://huggingface.co/Qwen/Qwen3-8B) (temperature 0.7, top-p 0.8, top-k 20; the card warns against greedy decoding only in thinking mode), and I will log it as a choice made for reproducibility.

The first calls bypass any client library. One chat request returning a short JSON object, one embedding, and several identical temperature-zero calls to check determinism will go straight to Ollama's HTTP endpoints, so that I can read exactly what is sent and returned. [Every input to nomic-embed-text needs a task prefix](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) (`search_document:` for stored text, `search_query:` for probes), so the lure test in step 2 applies them throughout.

### 2. episodes and the interval engine

I will write ten to twenty episodes by hand over synthetic variables such as `bridge_status` and `clinic_status`, each with an ID, world ID, claim key, value, event-time interval, presentation time, source ID, and original text. Event time is when the episode says something was true; presentation time is when the system received the report, so a newer row can describe an older state of the world. Episodes and their embeddings share one SQLite file, with the vectors compared by brute-force cosine similarity, since twenty rows need no vector database.

| temporal form | example | reading |
| --- | --- | --- |
| point observation | 'the bridge is closed at 09:00' | a claim about one time |
| bounded state | 'the bridge is closed from 09:00 until 11:00' | a claim over a finite interval |
| state change | 'the bridge opens at 10:00' | a new state from a boundary |

The two sources, `source_alpha` and `source_beta`, have equal stated reliability. A name such as `port_office` would sound more authoritative than a person's name and introduce a source hierarchy before I mean to study one.

Before any writer runs, I will test retrieval on a temporal lure: 'the bridge is open at 09:00' against 'the bridge is open at 10:00'. The two differ only in the hour. I will record both similarities and ranks, then apply an event-time filter and one exact temporal query; if the embedding ranks the wrong hour first, it has found the right event type and value and missed the time.

A deterministic interval engine then scores the writer. If A says the bridge is closed over `[09:00, 11:00)` and B says it is open from `[10:00, infinity)`, the engine returns three segments:

```text
[09:00, 10:00)       closed, supported by A
[10:00, 11:00)       contested, supported by A and B
[11:00, infinity)    open, supported by B
```

Partial overlaps of this kind stay in the engine's hand-checked tests and out of the first writer benchmark.

### 3. the writer and its scoring

Every observation is appended to an immutable episode log before the writer runs, so the writer cannot delete, overwrite, or refuse an episode. It receives the reminder slot, the comparison set, and B; reports each relation; and proposes `update`, `contest`, `retain`, or `abstain` for the current-belief projection, in this form:

```json
{
  "relations": [
    {
      "episode_id": "ep_A",
      "temporal_relation": "exact_overlap",
      "value_relation": "conflicting"
    }
  ],
  "projection_decision": "contest",
  "evidence_episode_ids": ["ep_A", "ep_B"]
}
```

Claim-key filtering and interval arithmetic stay in code. An 8B model asked to repeat them would only enlarge the parsing problem. A validator compares each proposal with the interval oracle, applies only valid projection changes, and saves the full response and the store diff. Failures are scored on four levels: invalid JSON; valid JSON with an invalid field or enum; a valid schema with the wrong relation; and a correct relation with the wrong projection decision.

How often the first two levels can occur depends on whether Ollama enforces the schema. [A schema passed in `format` is enforced on the response](https://docs.ollama.com/capabilities/structured-outputs), which should make invalid syntax and enums rare, and [Tam *et al.* (arXiv, 2024)](https://arxiv.org/abs/2408.02442) found that format restrictions of this kind lower reasoning performance. A schema written only into the prompt leaves all four levels observable. The pilot runs both ways, and I will keep the unenforced version if the ladder is part of the result.

### 4. pilot

Six worlds go through the whole pipeline first. I will read every transcript and the scoring code before freezing the prompts and rules; if the model cannot return the reduced schema reliably at this stage, I will simplify the task, since adding fields would hide the structured-output ceiling under a larger parser.

### 5. the reminder experiment

The primary comparison pairs A in the reminder slot with a length-matched unrelated episode, each condition starting from the same baseline database and a fresh writer process, with no reminder, reversed presentation order, reminder without B, and read-only retrieval as controls; if merely reading A changes the store, no later difference can be attributed to the update.

For an exact-overlap conflict between `source_alpha` and `source_beta`, the correct projection is a contest that keeps both episode IDs. The primary endpoint is 'failed contest preservation': after the store is closed and reopened, the projection keeps only A, adopts only B, abstains without recording the contest, or otherwise resolves what the evidence leaves unresolved. The hypothesis is non-directional (the target reminder may raise or lower this rate). A writer that contested every disagreement would pass this endpoint while failing every real change, so I will also report temporal accuracy, current-belief accuracy, source accuracy, intrusions, and the store diff. Episodes with a missing event time or source are scored separately, against admissible responses defined before the pilot, because abstaining, recording the uncertainty, and some cautious updates can all be defended.

The world is the unit of analysis. At temperature zero each world gives one paired outcome per condition, and only worlds whose outcome differs between the two reminders carry information. In a simulated exact McNemar test, with the target reminder breaking contest preservation in 15% of worlds and the unrelated one in 5%, thirty worlds give a power of about 0.12, a hundred about 0.55, and three hundred about 0.97. The engine scores worlds automatically, so a template generator with varied wording will produce about three hundred, and I will check a random sample of them by hand.

## reading the result

Equal failure rates under frozen prompts and rules would mean that the reminder effect is absent for this model, memory design, and set of worlds, whereas a difference would stay local to the recorded model, runner, prompt, retrieval policy, and worlds until a second model reproduced it. Either way, the saved records should separate retrieval errors, relation errors, projection errors, and schema failures, and a correct answer to 'is the bridge open now?' can coexist with erased provenance (as a complete episode log can with a poor current-belief decision), so the two are scored separately.

## later questions

Once the first benchmark closes, the writer will take on partial overlaps and unequal source reliability. A prediction-error experiment could then set the transition the system was led to expect against the one it observed, with prediction error defined as a computed quantity, and an action task could test whether a damaged projection changes what the system does as well as what it says when queried.

I also want to test provenance laundering, in which an untrusted document arrives after a trusted episode has been retrieved and the writer folds the new claim into memory without its source. An episodic-neighbour graph, or any other new structure, will be added only after the log-and-projection design has failed in a way that shows what the structure must repair.

Activations will be read only after the behavioural comparison has been reproduced in the bf16 `transformers` checkpoint used for capture, with enough failures for a held-out test and the measure fixed in advance. A quantised Ollama build and a bf16 checkpoint are two different models, even under identical prompts. The readout will use the Jacobian lens ([Gurnee *et al.*, arXiv, 2026](https://arxiv.org/abs/2607.15495)), whose [reference implementation](https://github.com/anthropics/jacobian-lens) fits Hugging Face decoders and uses Qwen in its examples. The lens reads out only concepts that map to single tokens, so I will first check how Qwen3's tokenizer splits `contest`, `update`, `retain`, and `abstain`. A readable activation can predict a writer decision; calling it a mechanism would require an intervention that changes the decision.
