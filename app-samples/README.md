<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# App SDK samples

Apps on the `xr_ai_app` core (`../app-sdk/xr-ai-app`); the samples that also
use its kit (`xr_ai_kit`, `../app-sdk/xr-ai-kit`) say so below. Samples are
grouped by the model servers they need: a group folder has one model-server
launcher for all its samples, and one launcher for DeviceIOHub and any of
its samples' apps (a sample not grouped yet has its own); every sample runs on a headset or in the browser (the web client)
with the real models, and without a device on scripted or real models
(`scenarios/`). The core package README (`../app-sdk/xr-ai-app/README.md`)
lists every public name of the core classes.

| Folder | Samples | Model servers (its `model-servers/`) | Run on DeviceIOHub |
|---|---|---|---|
| [`single-multimodal-model-examples/`](single-multimodal-model-examples/README.md) | `simple-vlm/`: the simple-vlm-example agent sample on the core alone | the group's: Cosmos, Pocket TTS, speaker ASR | `uv run single-multimodal-model-examples simple-vlm` |
| [`sdk-tour/`](sdk-tour/README.md) | 01-12: a numbered walk through the SDK, one small sample per piece (voice, vision, monitoring, routing, multi-party, delegation, LangChain, procedures, tracing, capture) | the conversation-example agent sample's: Cosmos, Nemotron-3 Nano Omni, Clef, Pocket TTS, speaker ASR | `uv run sdk-tour 01` ... `uv run sdk-tour 12` |
| [`conversation/`](conversation/README.md) | the conversation-example agent sample on the core and the kit | the conversation-example agent sample's | `uv run conversation` |
| [`lab-instruments/`](lab-instruments/README.md) | the lab-instrument-monitoring agent sample on the core and the kit | the lab-instrument-monitoring agent sample's | `uv run lab_instruments` |
| [`tea-making/`](tea-making/README.md) | tea-making guidance: a procedure that watches the camera (`xr_ai_kit.sop`) next to a conversation | Nemotron-3 Nano Omni, Clef, Pocket TTS, speaker ASR (the conversation-example agent sample's servers, without Cosmos) | `uv run tea_making` |

Each folder's README has its run commands: first its model servers
(`uv run --project model-servers <...>_model_servers`, which reuses servers
already running), then the launcher for DeviceIOHub and the app (the group's
or the sample's), which starts both and prints the web client's URL. Every sample is its own uv project: its `pyproject.toml` names the packages of this repository (by
path) and from PyPI that it needs.
`ETHOS.md` here is how every sample should behave (NeMo Compass compares traces against it).
[`CONVENTIONS.md`](CONVENTIONS.md) lists the rules every sample follows.

| Sample | Needs from this repo | Needs from PyPI (beyond what those bring) |
|---|---|---|
| simple-vlm | `xr-ai-app` | none (`pytest`, `pytest-asyncio` as dev tools). Its group's launcher (`launch.py`: `xr-ai-launcher`, `xr-ai-logging`) and `model-servers/` are separate uv projects |
| `sdk-tour/` | see [its README](sdk-tour/README.md) | |
| conversation | `xr-ai-app`, `xr-ai-kit`, `xr-ai-launcher` and `xr-ai-logging` for its launcher | `pydantic` (`pytest`, `pytest-asyncio` as dev tools). Its `model-servers/` is its agent sample's launcher, a separate uv project |
| lab-instruments | `xr-ai-app`, `xr-ai-kit`, `xr-ai-tools[marker-tracking]` (the QR/ArUco detector: OpenCV, zxing-cpp), `xr-ai-launcher` and `xr-ai-logging` for its launcher | `pydantic`, `pyyaml`, `Pillow` (`pytest`, `pytest-asyncio` as dev tools). Its `model-servers/` is its agent sample's launcher, a separate uv project |
| tea-making | `xr-ai-app`, `xr-ai-kit`, `xr-ai-launcher` and `xr-ai-logging` for its launcher | `Pillow` (the test packets), `pydantic`, `pyyaml` (`pytest`, `pytest-asyncio` as dev tools). Its `model-servers/` runs the conversation-example agent sample's servers, a separate uv project |

| Sample | Scenarios | Evaluates | Record for a real run |
|---|---|---|---|
| simple-vlm | `typed.yaml`, `spoken.yaml`, `on_demand.yaml` | a question about a streamed frame, typed and spoken; with no stream, the app asks for one picture | nothing (synthetic pictures, `scenarios/make_images.py`) |
| conversation | `general.yaml`, `view.yaml`, `view_on_demand.yaml`, `notes.yaml`, `alert.yaml` | each destination: a general question; a question about the view (streamed, and one picture on demand); a note taken, recalled by the conversation, note mode left; an alert that fires when the picture changes | nothing (synthetic pictures, `scenarios/make_images.py`) |
| lab-instruments | `read_one.yaml`, `read_two.yaml`, `view.yaml`, `unknown_marker.yaml`, `no_marker.yaml`, `unreadable.yaml`, `monitor_change.yaml`, `monitor_lost.yaml`, `watch.yaml` | marker detection then one vision call: one and two instruments (two from one picture on demand), the view, an unknown marker, no marker, an unreadable display; the instrument monitor's change (said once) and lost instrument; the silent visual watch, asked about later | nothing (synthetic pictures with the agent sample's printable markers, `scenarios/make_images.py`); for your own, photograph instruments wearing `sample-markers/` and edit the expected readings |
| tea-making | `guide.yaml` | the whole guide: label read and settings recommended, water seen, the display at the target, tea in the water, the countdown, a question answered from the run's state | nothing (synthetic pictures, `scenarios/make_images.py`, sent on demand) |

`xr-ai-app` in turn brings the foundation packages it uses (`agent-sdk/`;
the earlier `xr-ai` layer was folded into it); see `DEPENDENCIES.md` at the
repository root for the full graph.

| Sample | Shape | What it shows |
|---|---|---|
| simple-vlm | one handler, the core only (no kit) | the simple-vlm-example agent sample on `xr_ai_app`: `app.on_turn`, `p.frames.current()` (a streamed frame, or one picture asked for), `role.stream` answered with `p.reply`; the agent sample's `models.json` and `yaml/`, shared by its group, and the group's model servers and launcher (`uv run single-multimodal-model-examples simple-vlm`) for DeviceIOHub and the app |
| conversation | the kit's showcase | the conversation-example agent sample on the core and the kit: `Router` (Clef) over `Conversation` (dialogue and notes as context), the current view (`p.frames.current()`, `role.stream`), a note-taking destination that holds focus (`RouterDestination` with `admit=` and `focused=`, `ContextLog`), a one-shot visual alert (`p.spawn`, `role.decide(frames=...)`, `p.say(urgent=)`), optional `Ack`; the agent sample's `yaml/`, prompts and `model-servers/`, a launcher (`uv run conversation`) |
| lab-instruments | a deterministic detector, then a model; the kit's tool loop | the lab-instrument-monitoring agent sample on the core and the kit: `Conversation` with nine `@tool`s, QR/ArUco markers found with `xr_ai_tools.marker_tracking` on `p.frames.current()`, one `vlm.ask` on the marked frame, two monitors as `p.spawn` tasks (`p.say`), a `ContextLog` the conversation reads, JSONL records with `p.artifacts`; the agent sample's `yaml/`, prompts and `model-servers/`, a launcher (`uv run lab_instruments`) |
| tea-making | a procedure next to a conversation | `SopRunner` (`xr_ai_kit.sop`) running `procedure.py`: a `ReadStep` (the package into a `Tea` schema), a `TransformStep` (the brewing settings it does not print), three `WatchStep`s (the omni model perceives, Clef decides; one reads a `Thermometer` schema and checks it in code), each with a `ReasoningEscalator` beside it, a `WaitStep`; the runner's controls as a router destination, its state as the `Conversation`'s context, its record in `p.artifacts`; a launcher (`uv run tea_making`) |
