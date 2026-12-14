# RightyO

**Who was that question for?** “What time is it?” might be for the assistant.
“Do you want coffee?” might be for someone else in the room. A moment later,
“And in Tokyo?” could be a follow-up to the first question.

RightyO gives a host application three pieces of information for that conversation —
what was said, who spoke, and whether the assistant should respond. It can keep a
conversation going without a wake word on every turn. The host chooses where to
send a request and what to do with it.

This is an active personal research project, used on a Mac with
[Hailing Station](https://github.com/mickdarling/hailing-station). Live use takes
native tools, separately provisioned models and some tuning. There is no packaged
release or public accuracy benchmark. The code and docs are [AGPLv3 or later](LICENSE).

## Try it without a microphone

From a source checkout with Python 3.11 or newer, replay the
[authored conversation](examples/synthetic-turns.json).

```sh
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/rightyo tool-replay --input examples/synthetic-turns.json --provider mock
```

The first utterance has two revisions. Only the final one produces a
`transcript` event. Here’s what to look for in the JSON lines that follow.

| Authored turn | Mock `attention` | `request` emitted? |
| --- | --- | --- |
| “Rightyo, what time is it?” | `attend` · system | Yes |
| “Speaker A, do you want coffee?” | `ignore` · other human | No |
| “Could you help me?” | `uncertain` · unknown | No |

The mock uses fixture rules. You can inspect the event contract without weights,
credentials or hosted inference.

## How live listening works

The Mac transcribes speech **before** deciding who it was for. It tracks speakers
alongside the recognizer and aligns words with the speaker timeline.

```mermaid
flowchart TD
    A["Audio capture · Mac microphone or host PCM stream"]
    A --> B["Speech and silence · optional Smart Turn v3 for end of turn"]
    A --> C["Nemotron 3 Diarization · streaming on Metal"]
    A --> V["Silero VAD · speech and silence for privacy exits"]
    B --> D["whisper.cpp · local audio windows"]
    C --> E["Speaker labels · optional WeSpeaker voiceprint match"]
    D --> F["Final turns with speaker attribution"]
    E --> F
    F --> G["Local JSONL stream"]
    F -->|Opt-in text and context| H["Hosted Jev · /v1/systemone"]
    H --> I["Local attention and direct-address rules"]
    I -->|Decisions and accepted requests| G
    G --> J["Hailing Station or another host"]
```

- **Turn taking.** Silence rules close an utterance. Optional Smart Turn can
  recognize a complete thought sooner. Silero checks speech and silence for
  voice exits from Privacy Mode. It is separate from ordinary turn detection.
- **Who spoke.** Nemotron assigns session labels. Optional
  [WeSpeaker enrollment](docs/speaker-enrollment.md) matches voices locally.
  With `live` alone, matches are diagnostic. Enable `roles` too and map enrolled
  IDs under `speakers` to give an `owner` or `trusted` speaker precedence.
  The system can also treat a speaker as a `participant` or leave the role `unknown`.
- **Who was addressed.** Jev estimates a recipient and an `attend`, `ignore` or
  `uncertain` decision. Configurable rules can accept a follow-up from an engaged
  speaker or require a direct address from a guest. Only a final `attend` for the
  system can produce a request. A request grants no authority to execute a tool.
- **Interruptions.** Optional [host echo tags](docs/tool-api.md#host-echo-tags)
  help exclude the assistant’s own playback. With
  [dismissal enabled](docs/tool-api.md#natural-dismissal-and-barge-in), a directed
  “never mind” can tell the host to stop playback or withdraw a request.

## Run the live tool

Follow the [Mac setup guide](docs/prototype.md) for macOS 14+, Xcode command-line
tools, the capture helper, model files and configuration. With the local speech
backends and no hosted decision configured, this starts foreground capture and
emits session and transcript events. Use a fresh session ID each time and Ctrl-C
to stop.

```sh
.venv/bin/rightyo listen --config local/prototype.json --mode microphone \
  --session-id demo-session-001
```

**What leaves the Mac depends on the backends you choose.**

| Configuration | Data flow |
| --- | --- |
| Local whisper.cpp and Nemotron | Audio processing and enrolled voiceprints stay on the Mac. A phone acting as the microphone streams audio to that Mac. |
| Local speech plus Jev | Jev receives finalized text and bounded conversation context, including speaker labels. It receives no audio or voiceprints. Enable with `--use-jev --allow-hosted` or [explicit configuration](docs/tool-quickstart.md#jev-decisions-from-the-configuration-file). |
| [Hosted speech backends](docs/prototype.md#speech-backends) | Selecting hosted transcription or diarization **sends audio** and requires `--allow-hosted` for that run. Check the speech configuration before adding the flag. |

The event stream contains plaintext transcripts. Keep it out of shared logs.
Privacy Mode suppresses public turns while local recognition can still check
for an exit phrase. See [privacy and retention](SECURITY.md) for the limits
on temporary audio, optional logging and remote transport.

## Build on the stream

| Command | Use it for |
| --- | --- |
| `tool-replay` / `evaluate` | Stream synthetic turns as events or [evaluate a transcript file](docs/mvp.md). |
| `listen` / `prototype` | Consume microphone, demo or stdin audio in a [host process](docs/tool-quickstart.md), or open the [browser lab](docs/prototype.md) with capture initially off. |
| `enroll add`, `list`, `verify`, `delete` | [Manage local voiceprints](docs/speaker-enrollment.md) with the speaker’s consent. |
| `coach-replay` / `listen --coaching` | Try [synthetic advice](docs/conversation-coaching.md) or explore the separate [private coaching experiment](docs/coaching-listen.md). Real-world quality and private playback remain unverified. |

Hailing Station’s Mac daemon pipes ambient audio into `listen`, reads the
[versioned JSONL events](docs/tool-api.md) and routes accepted requests to the
selected session. Its tap-to-talk path uses on-device speech recognition separately.

## Research and licensing

A local open-weight System-1 replacement for Jev is a future direction. The
[proposed audio-first detector](docs/architecture.md) would go further by deciding
when to transcribe. Neither ships here. See the [roadmap](docs/roadmap.md),
[evaluation plan](docs/evaluation.md) and [training process](docs/training-process.md).

Original code and documentation use [AGPL-3.0-or-later](LICENSE), without warranty.
Separate commercial licensing may be available. No project weights are released.
Upstream models and datasets keep [their own terms](docs/licensing.md).
[Reports and design discussion](CONTRIBUTING.md) are welcome. External code
contributions are currently closed.
