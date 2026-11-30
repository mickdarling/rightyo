# Local speech tool

RightyO supplies speech input: transcript, anonymous speaker labels, attention decisions,
and complete attended turns with bounded preceding context. The website is a test/demo
rig over the same controller. Replies, prerecorded acknowledgement voices, agent routing,
and application actions belong to the host. This is an experimental finalized-turn tool,
not a trained streaming attention model or a Whisper-compatible drop-in library.

## First developer experiment

From a clone of this repository, using Python 3.11 or newer:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/rightyo tool-replay --input examples/synthetic-turns.json --provider mock
```

This supplies authored text and fixture rules, with no capture, models, credentials, or
hosted inference. Partial revisions and duplicate turns are validated but only committed
final turns produce events. Each JSONL line is an independently parseable versioned event.
The transcript remains untrusted input, including when an attention decision accepts it.

The command writes plaintext transcript events intentionally. A host should consume the
pipe in memory; redirecting stdout to a file creates a transcript archive owned by that
host. Keep private conversation exports outside this public checkout.

## Explicit local audio

Follow [the native setup guide](prototype.md) to provision existing local Whisper, Nemotron,
and capture assets. This package does not download or bundle them. The configuration is
the same absolute-path `local/prototype.json` used by the lab. Then choose one source:

```sh
# Explicit foreground microphone capture; may request macOS microphone permission.
.venv/bin/rightyo listen --config local/prototype.json --mode microphone \
  --session-id local-session-001

# Process a supplied authored WAV in causal order, faster than wall clock.
.venv/bin/rightyo listen --config local/prototype.json --mode demo \
  --session-id demo-session-001

# A local process pipes raw PCM in and declares where it came from.
some-local-pcm-source | .venv/bin/rightyo listen --config local/prototype.json \
  --mode stdin --provenance causal-replay --session-id stdin-session-001
```

`--mode stdin` is a local adapter only. It adds no network transport, authentication, or
source authorization, and the provenance it reports is whatever the local caller declares.
Hailing Station's ambient-audio path (hailing-station #203) pipes a phone's or Mac's
microphone into this command and is in daily use. In that setup the Hailing Station daemon
owns transport and authentication, runs this command as a local child process, and declares
`--provenance live-microphone` for the audio it relays.

`--mode stdin` reads headerless mono 16,000 Hz signed 16-bit little-endian PCM (the format
the Mac capture helper produces and `push_pcm16` accepts) from stdin. Nothing else is
accepted or detected. Reads of any size are regrouped into 200 ms chunks, and an odd byte
is carried to the next read. EOF finishes the open utterance and ends with the ordinary
`stopped` event. stdout carries only JSONL; diagnostics go to stderr. The bytes do not
say where they came from, so `--provenance` is required with `--mode stdin` and refused
otherwise. There is no default. Pass `live-microphone` only for a person speaking live
(for example a phone microphone relayed by the Hailing Station daemon), and
`causal-replay`, `recorded-file` or `synthetic` for anything else. Turns carry exactly that value. Timing follows it too.
`live-microphone` uses the wall clock for the session budget and retention, as microphone
mode does. The replay values use media time, as demo mode does, so a slow producer is never
cut off early. The started session
event adds a top-level `audio_input` object
(`{"source": "stdin", "encoding": "s16le", "sample_rate": 16000, "channels": 1}`) beside
the unchanged capability set. At most 32 seconds of audio is queued. If processing falls
further behind, the input overruns and the session fails closed. RightyO stops reading,
drops the unqueued audio, and processes the audio already queued. Turns finalized before
the drop stand. The open utterance is clipped mid-speech, so it is discarded and never
emitted. The session then ends with a `session` `error` event with reason
`input-overrun` and exits non-zero, even if it is stopped or sent SIGTERM while finishing.
No audio after the drop reaches speech recognition or the diarizer, so speech is never
spliced across a gap and speaker labels stay consistent for the session.
A notice goes to stderr. The terminal session event of every stdin session carries
`input_gaps` (`gaps`, 0 or 1; `dropped_bytes`; `discarded_tail_bytes`).
When the host stops a session while it still holds stdin open (SIGTERM, or a session
that ends on an error), the reader notices within 0.1 s and is joined before exit; it reads
the descriptor directly, so interpreter shutdown no longer aborts on the stdin buffer lock
([#74](https://github.com/mickdarling/rightyo/issues/74)). SIGTERM exits 0 with
`cancelled`, an `error` terminal exits 2.

Unusable recognizer timestamps no longer end the session
([#78](https://github.com/mickdarling/rightyo/issues/78)):

- whisper.cpp only ([#285](https://github.com/mickdarling/rightyo/issues/285)): retain
  the bounded PCM window through validation. Keep usable segments in source order with
  their times, dropping only unrepairable segments. Clamp end padding of at most 1,000 ms
  to received audio, preserving the pinned CLI's existing padding allowance. Repair
  reversals and neighbour-order jitter of at most 20 ms (two timestamp ticks, one PCM
  frame); larger reversals, negative or non-integer offsets, and onsets beyond the window
  are rejected. Zero-duration text stays at a point, without direct speaker evidence;
  zero-duration word units remain valid
  ([#95](https://github.com/mickdarling/rightyo/issues/95)). Inconsistent token timing falls
  back to whole-segment text/times, including when token detail backtracks between valid
  overlapping segments. Neither turn merging nor edge attribution crosses dropped text.
  If no text survives, enqueue one local background re-decode with the same PCM and
  executable/model. Four recovery slots include the active/cancelling worker and queued
  windows. One worker runs retries serially, each with its own `min(timeout_seconds, 5)`
  decode deadline starting when it launches, plus existing bounded cleanup. A busy worker
  does not discard a newer recoverable window. Only when all four slots are full does
  the newest invalid window lose its retry, with an ordered, content-free gap diagnostic.
  Later completed results wait in input order. They never cancel an earlier recovery;
  cancellation is reserved for that recovery's own deadline or session shutdown.
  Four serial recoveries can occupy 4 x (5 s decode + 6 s cleanup) = 44 configured
  seconds. At the fastest supported endpoint (20 ms voice + 20 ms silence), 44,000 / 40
  gives a 1,100-window result hold. An independent 16 MiB logical payload budget charges
  PCM plus conservative text/timeline entry costs. These limits protect accelerated
  replay or overload too: refuse newest results, never cancel older recovery. Consecutive
  overflow is stored as one tail gap with id range, bounds and loss count, so even loss
  metadata stays bounded. Mixed/private overflow is withheld conservatively. No text
  from later windows is emitted ahead of an unresolved earlier recovery.
  Each recovery window is at most 15,020 ms (15 s maximum plus one PCM frame of rounding):
  four x 15,020 x 32 bytes/ms = 1,922,560 PCM bytes (nominal 15 s windows: 1,920,000).
  Completed results use at most the separate 16 MiB logical budget and 1,100 slots,
  plus one compact overflow record. Timeline snapshots retain overlapping or touching spans,
  preserving the original timeline-presence/provenance signal. The active window and
  snapshot, pre-roll/chunk, native WAV/response staging and pending-window metadata are
  separately bounded. At most two local recognizer processes overlap per processor;
  native model memory and sustained throughput remain unvalidated.
  The first decode uses the configured timeout unchanged from the base: default 30 s,
  up to 120 s. It remains synchronous. Its input-path subprocess blocking budget is the
  configured timeout plus existing cleanup (2 s terminate + 2 s kill/reap + 2 s feeder
  join, at most 6 s), with setup/validation and OS scheduling overhead. That is nominally
  36 s at default or 126 s at the maximum, potentially exceeding the default 32 s capture
  queue; this is a pre-existing limitation, not a queue-safety guarantee. The background
  retry adds no wait to this input path. Moving first-pass decoding off the input path is
  a separate follow-up. EOF alone drains queued recoveries, each with its own deadline;
  Stop cancels/discards. Worker construction, publication-before-start and the closed
  flag share one lifecycle lock, so Stop cannot miss a starting worker or start another
  once closing begins. Stop takes the reference under that lock, then cancels/reaps/joins
  outside it; no native wait or host callback holds the lock. Late recovery results are
  discarded and owned PCM/text are released. `buffered_audio_bytes` includes worker-held
  PCM until release even after the input queues are cleared. A repeated Stop can finish
  a pending join without repeating backend teardown. Shutdown joins have a bounded retry
  timeout plus cleanup allowance; if still finishing, ownership/accounting remain visible
  until cleanup completes. No network fallback is used. Rejected segments from both
  attempts count in `skipped_segments`; wholly lost windows count in `skipped_utterances`.
  Touching speaker segments remain blocking evidence at both edges of an uninterrupted
  text run. Evidence on the other side of a dropped-text boundary cannot supply a label
  or extend the edge-inference slack, even when it touches that boundary.
  Merger boundaries also follow delayed results: one internal barrier token on each
  queued window settles the merger after that window and before the next one. Repeated
  barriers at the same queue position coalesce (privacy settlement supersedes a flush,
  a flush supersedes a stall, and the latest stall replaces the previous stall),
  so they add no queue slots and cannot grow without bound. They add no host wire keys.
  The merger-event audit is:
  - Privacy start/end: transitions observed on the received-frame clock carry a privacy
    settlement; the explicit privacy-end cutoff carries it too. Public held pieces are
    flushed separately, private/unknown pieces discarded under the existing privacy
    policy. While privacy is still on, acceptance still treats every turn as private.
    Empty toggles with no audio or intervening text need no additional boundary.
  - Speaker forget: the existing privacy-end/reset cutoff carries the settlement;
    publisher/runner/identifier permission revocation remains immediate. Diarizer
    renewal does not flush the merger; its existing stale-label watermark still
    removes old label evidence when delayed text is eventually emitted.
  - An input stall is carried after any queued results, even below the hard cap. Those
    results can join before the stall checks the remaining hold. Elapsed input wait
    can expire the hold, and gap observations use received stream time.
    Explicit `release_pending` calls still carry an immediate flush after that prefix.
  - Meeting/media toggles: neither touches the merger or flushes it; no merger event
    is added. Their existing downstream policy checks remain immediate.
  - Normal EOF: drain ordered results and their barriers, then flush. Stop/error:
    cancel and discard all queued results and barriers. Session-budget release uses
    `release_pending`; subsequent cancellation still discards unfinished recovery.
  - Lost segments/windows: their existing flushes remain inside their ordered result.
    Speech-onset and elapsed-gap observations are replayed with each result's stream
    times; per-frame merger advancement remains paused behind waiting results.
- Every backend: the units an utterance produces are then checked together. If any unit
  has timestamps that are not integers, NaN, negative, reversed, past the utterance, or
  earlier than the unit before it, the whole utterance is suppressed. No turn is
  published for it, and it is counted in `skipped_utterances`. Partial text could invert
  meaning ("do not stop" becoming "do stop"), and merging or sorting units could move text
  onto the wrong speaker, so nothing is dropped, merged or reordered piecemeal. Zero-length
  units in order, such as punctuation, are valid.

The session keeps listening, and the next valid utterance is published as usual. Each
salvaged, re-decoded or lost Whisper window reports a content-free `rightyo: asr_window`
line on stderr: window id, stream bounds in ms, original/retry segment counts, retained
unit and repair/rejection counts, numeric rejection counts, and total ASR elapsed ms.
The six `reasons` counts are ordered: type, bounds, reversal, order, retry failure or
malformed retry/deadline, retry queue or completed-result hold full. Overflow ranges add
`last_window_id` and `windows_lost` on stderr only. Recognizer text, audio and paths are
never included. As before, diagnostics
and public loss counters are withheld for private windows. Other backends retain their
count-only suppression notice. The terminal session event still carries `skipped_segments`
and `skipped_utterances` only when nonzero; host event keys are unchanged. A malformed
initial recognizer result structure still ends the session with `error`; a failed or
malformed recovery attempt is contained to its already unusable window.

Repeatable `--name` flags (for example `--name "Hailing Station" --name computer`) declare
the forms of address the system answers to for `listen`, `tool-replay` and `prototype`. They
are advertised in the started session event and given to the decision provider as evidence,
not as a required wake word; see [the API reference](tool-api.md). Nothing is configured by
default. Sessions have no default duration ceiling; `--session-budget SECONDS` on `listen`
and `prototype` ends a session after that many seconds with the ordinary `cancelled` event.
`--request-former template` on `listen` and `tool-replay` adds a `formed_request` string to
each request beside the unchanged raw turns; it is off by default (see
[request forming](tool-api.md#request-forming)).

No attention is fabricated in these commands: local-only audio emits transcript and session
events. Optional Jev inference requires both `--use-jev --allow-hosted`, or the equivalent
`decision` section in the configuration file (below), with the existing
[secure credential setup](mvp.md#secure-jev-setup-on-macos). The native audio tool remains
macOS-only; authored transcript replay uses standard Python on other platforms. Hosted
replay likewise requires `--provider jev --allow-hosted`; `--max-requests` bounds that run.

### Jev decisions from the configuration file

A host that runs `listen` with a fixed argument list, such as the Hailing Station daemon,
cannot add `--use-jev --allow-hosted`. The owner can give the same consent in the
configuration file that the host passes with `--config`:

```json
"decision": {"provider": "jev", "allow_hosted": true}
```

This is equivalent to `--use-jev --allow-hosted` for `listen`: finalized transcript text
and bounded context go to Jev, and attention/request events are emitted. Both keys are
required and exactly typed. An optional `"max_requests"`, a positive whole number, caps the
Jev requests of each session, ending it with `attention-budget-exhausted` when reached; it
is accepted only with `"provider": "jev"`. Without it, live microphone and stdin sessions
have no request cap, since Jev is called once per finalized turn for as long as the session
listens, and a demo keeps its bounded default of 20. `provider` is `"jev"` or `"mock"` (the default when the section
is absent); `allow_hosted` is a JSON boolean. `"provider": "jev"` without
`"allow_hosted": true`, a missing or extra key, another provider name, a non-boolean
value or an invalid `max_requests` is refused with a message naming the rule before any capture starts. `"mock"` with
`"allow_hosted": true` is refused, as `--allow-hosted` alone is.

An optional `"attend_min_probability"`, a number from 0 to 1, is a stricter bar for attend
alone: a turn Jev would attend becomes `uncertain` unless Jev's probability for attend is at
least this ([#199](https://github.com/mickdarling/rightyo/issues/199)). Ignore, recipient,
dismissal and speaker-role answers keep `min_confidence` (0.7 by default). Within a
conversation window, the engaged speaker's follow-ups are still governed by
`conversation.follow_up_min_probability`, so a turn below the bar can still form a follow-up
request there. Absent, attend is decided as before. In an internal evaluation on real turns
(not published), 0.9 raised precision from 0.71 to 0.81 at the same F1 and halved false acts
per speech hour. It is accepted only with `"provider": "jev"`.

An optional `"other_answered_blocks": true` makes another person's answer decisive
([#199](https://github.com/mickdarling/rightyo/issues/199)). A turn that names no
assistant, and that a different speaker answers within the reply window (the post-turn
gap's `following` is `different_speaker`), is not attended and never becomes a
conversation follow-up. Its attention event's `decision` carries `answered_by_other: true`.
It does not apply when:
- the host reported the assistant's own playback (a reply or an acknowledgement clip)
  running when that speech started, within 300 ms, since it may be its echo. This guard
  relies on the host reporting playback promptly through `listen --control-fd`; without
  it there is no echo guard;
- the turn is an enrolled owner's or trusted speaker's, whose requests a guest's quick
  word never vetoes.

Two labels the diarizer gives one unenrolled person can still read as a different
speaker. It needs the post-turn gap (`turns.reply_wait_ms` above 0, the default) and is
refused without it. Default false.

An optional `"state_log": "/absolute/path.jsonl"` keeps a local record of each decided
live turn ([#199](https://github.com/mickdarling/rightyo/issues/199)), so live decisions
can be compared turn by turn with offline runs. Each line holds the exact bounded state
sent to Jev and its answer (label, choice, recipient, confidence, probabilities, model).
**The state contains transcript text**, so the log is off unless named, and a path inside
a Git checkout is refused. The file is created `0600`. Writing stops for good, with one
content-free `decision_state_log stopped` note, if the file is a symlink, someone else's,
readable by others, or hard-linked, or once it reaches 50 MB. A failed write never affects
a decision; a disk failing mid-write can leave a short last line, so readers should skip
a last line that does not parse. Clear and Stop do not delete the file: delete it when
the comparison is done. Each record also carries `answered_at_ms` from
`other_answered_blocks`. It is accepted only with `"provider": "jev"`.

An optional `"request_context": true` gives each decision the latest request the assistant
acted on ([#199](https://github.com/mickdarling/rightyo/issues/199)). The state carries
`assistant_request`: that request's text (up to 400 characters), its `speaker_id` and
`ms_before`, how long before the current turn began it ended. That lasts for up to 120 s,
and never past the transcript's own retention. A dismissal, a withdrawal or an explicit
closing of the conversation forgets it at once; talk to another person in between does
not. It needs the tool's event stream (`listen`); without one it does nothing. Guidance
tells Jev that a turn continuing, correcting or referring back to it is evidence that it
is addressed to the assistant. In an internal evaluation (not published), the owner's
follow-ups 30 to 120 s after a request were the largest group of missed requests.
Default false.

The flags keep their rules. `--use-jev` without `--allow-hosted` is still refused before the
file is read, and the file never supplies the missing half. Both flags select Jev even when
the file names `"mock"`; neither source can switch the other's Jev selection off. With the
file selecting Jev, a redundant `--allow-hosted` is accepted. The section consents to Jev
decisions only: hosted speech backends still require `--allow-hosted` on the command line.
The `prototype` lab ignores the section and keeps its per-session page choice.

The credential lookup is unchanged: `TYPESAFE_API_KEY` from the process environment when
set, otherwise the login Keychain item with service `rightyo.jev` and account `api-key`.
The key is read for each Jev request, not cached. When a process the daemon started reads
the Keychain item, macOS shows its access prompt for `rightyo.jev` on the Mac. **Allow**
permits that one read, so the prompt returns on the next request; **Always Allow** stops
the prompts, but it grants the shared `/usr/bin/security` executable persistent access to
the item (see the caution in [the credential setup](mvp.md#secure-jev-setup-on-macos)).
Decide which before an unattended run: if nobody answers, the lookup times out and the
hosted decision fails, ending the session with an error event rather than silently falling
back to the mock provider. A credential failure is not treated as transient; see
[hosted unavailability](tool-api.md#hosted-unavailability) for the failures that degrade
one turn instead.

The foreground consumer refreshes the controller lease and drains events every 50 ms;
there is no HTTP server or browser requirement. Ctrl-C or SIGTERM cancels capture and
clears pending content. End of a demo emits normal stopped status after its final decisions.
Errors and consumer backlog cancel the session rather than quietly dropping attended
requests. Restart with a fresh session identifier; a host may supply `--session-id`, or
the command generates one. No listening or hosted inference starts on import.

## Version 1 event stream

The formal Python and JSONL boundary is documented in [the API reference](tool-api.md).

Every event has `schema_version: 1`, `type`, `session_id`, an increasing `sequence`, and
stream-relative `emitted_at_ms`. Sequence gaps can occur when retention discards queued
content; they do not imply transport reconnection or license a retry. Only one foreground
session runs per command. These are local process events, not an authenticated remote
audio API or a promise of reconnect/replay durability.

| Type | Meaning |
| --- | --- |
| `session` | Started capabilities, or terminal `stopped`, `cancelled`, or `error` phase. |
| `transcript` | A committed final `turn`, including text, speaker, timing, and provenance. |
| `attention` | A decision for one utterance; includes a request ID only for accepted system attention. |
| `request` | Complete accepted `turn`, decision evidence, and frozen bounded preceding `context`. |

Only `attend` with recipient kind `system` produces a `request`. Ignore and uncertain
speech remain eligible preceding context for a later attended request. The decision's
`provider` and `model` identify fixture/mock evidence or the configured provider.
Speaker IDs are anonymous session labels, not authentication or named-person recognition.
Hosts must deduplicate `request_id`, reject stale sessions and malformed events, and handle
cancellation. They must not treat model attention as permission for privileged operations.

Context is frozen when the triggering transcript arrives, before later turns arrive or
hosted inference completes. The opening words of that entire finalized turn are preserved;
request-span extraction across multiple turns is not implemented. Future speech appears
as later transcript events, and a host can associate it with its own interaction state.
The default history retains five minutes with 1,000 turns / 1 MiB caps. Pending decisions
and event output are independently bounded; expiration and cancellation release owned
plaintext references, without claiming forensic memory zeroization.

## Delivery and validation

The first adapter target is Hailing Station's explicit local Mac input path; its mobile
on-device speech recognition remains unchanged. A consumer should process `request`
events rather than scrape the lab or infer activation from transcript strings. A remote
transport, mobile input, general assistant framework, and response generation are outside
this tool contract.

Run the repository's [CI-equivalent checks](ci.md) before contributing. Tests use authored
turns and fake capture/models/providers. Native speaker/ASR smoke results remain in
[the prototype guide](prototype.md); whole-file throughput does not establish live response
latency, false-activation rates, or everyday conversation quality. The existing 1.44-second
endpoint silence wait and fresh Whisper process per utterance remain measured optimization
work rather than silently revised behavior in this delivery.

Tracked scope: [tool delivery #46](https://github.com/mickdarling/rightyo/issues/46),
[activation interface #43](https://github.com/mickdarling/rightyo/issues/43), and
[host handoff #40](https://github.com/mickdarling/rightyo/issues/40).
