<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Customizing model servers

## Overview

Change a sample's model selection, GPU placement, or inference endpoints to
suit your application and hardware. Keep the model-server settings and worker
profile aligned, and stop the relevant services before applying deployment
changes.

## Existing services

Each agent sample has a `model-servers/` convenience launcher that starts
its required local inference servers and monitors them in the foreground.
A port or Docker container name already in use causes startup to fail.
Stop the existing service through its own launcher or ask its operator to
release the address before retrying.

Applications can also use compatible services launched individually or
independently operated endpoints. Refer to {doc}`deploying-with-nim` for
external NIM endpoints.

## Required local servers

| Sample | Servers |
|---|---|
| Conversation example | Speaker ASR, Pocket TTS, Nemotron Omni, Cosmos VLM, Clef router |
| Simple VLM (legacy) | speaker ASR, Pocket TTS, Cosmos VLM |
| Lab instrument monitoring | Speaker ASR, TTS, Nemotron Omni, Cosmos VLM |
| Tea making | Speaker ASR, TTS, Nemotron Omni, Clef router, Nemotron embedding |
| XR render demo | Speaker ASR, TTS, Nemotron Omni, Cosmos VLM |
| Procedure capture and guide | Batch STT, Pocket TTS, Nemotron Omni, Cosmos VLM |

The conversation example uses Omni for language and Clef for turn routing.
Tea making uses Omni for both language and vision; its RAG service needs
embeddings. XR rendering uses one Omni server for its LLM roles and does not
need embeddings. Hubs, workers, RAG, scene, and rendering processes remain in
the agent launcher; the model launcher brings up inference servers only.

The conversation example, Simple VLM, lab monitoring, tea making, and XR render
workers require speaker ASR on port 8102. They do not contain a batch-STT model
role or automatically fall back to the batch server on 8103. Procedure capture
and guide uses batch STT on port 8103 with speaker selection disabled.
For explicit batch speech, declare the `stt-server` project and `stt_server`
command in place of the speaker server. Replace the `speaker_stt` key with
`stt_server` in each hardware profile, add the existing
batch adapter under `models.stt` in the worker profile, and disable
`speaker.enabled` in the selected voice-gate YAML. To use automatic selection,
retain both servers and a real batch client. Refer to
{doc}`/reference/agent-sdk-voice` for backend policy.

## Start, develop, and stop

Use the Conversation sample to run the model stack and agent in separate
terminals. Configure `HF_TOKEN` first. Refer to
{doc}`/getting_started/credentials`. From `agent-samples/conversation-example/`,
start the model stack in the first terminal.

```bash
uv run --project model-servers conversation_example_model_servers
```

The launcher downloads missing weights and selects a bundled profile for the
detected GPU. To choose a profile explicitly, pass `--gpu-profile NAME` with the
filename stem of a YAML file in the sample's `model-servers/yaml/` directory.
Refer to {doc}`/reference/command-line` for each sample's command.

Wait for the launcher to report that every process is ready. Keep it running,
then start the agent from the same sample directory in a second terminal.

```bash
uv run conversation_example
```

Restart the agent as needed while the first terminal keeps the models loaded.
When finished, press Ctrl+C in the agent terminal and then in the model
terminal. A supervisor can send SIGTERM to the model launcher instead.

If a service fails or the launch is interrupted, the launcher shuts down
every service it started, including services that already signaled readiness.
Fix the reported error and rerun the model command. The downloaded weight
cache remains available. For shutdown limits, refer to
{ref}`model-server-lifecycle`.

On failure, the generated YAML files remain in a private `model-configs-*`
directory under the run logs at the paths printed in the failure summary.
Ordinary shutdown removes them. Retained snapshots clear the supported inline
`hf_token` field. Supply credentials through the environment and review
customized configurations and logs before sharing diagnostics.

## Switch samples or update the checkout

1. Stop the agent, then stop its foreground model launcher.
2. Switch samples, update the checkout, or edit the server configuration.
3. Start the destination model launcher, wait for readiness, and start the
   agent in a second terminal.

Samples commonly use the same ports and Docker container names. Run one
local sample model stack at a time unless you configure distinct resources.
When upgrading from a checkout that kept services running after the model
launcher returned, use the old checkout's stop command before updating.
Refer to {ref}`foreground-model-server-migration`.

## Developer sample API

Model-server samples call the public
{py:func}`xr_ai_model_server_stack.run_model_stack` entry point. Their code
owns argument parsing, the base directory, and an ordered tuple of
`(project_path, command)` pairs. Each command names the Python package that
provides its defaults. For example, a sample can launch just Cosmos with

```python
run_model_stack(base, ((projects / "vlm-server", "vlm_server"),))
```

Here `base` is the sample's model-server directory and `projects` is the
directory containing the service projects. The launcher reads package data
without importing inference code into the sample environment. It starts
servers in declaration order and waits for readiness between launches.
For stacks using both Omni and Cosmos, put Omni first so its compilation
precedes Cosmos initialization.

## Custom deployments

To run a single model service, copy its packaged `default.yaml` to your
deployment, edit it, and supply the complete file with `--config`. Set
`model_cache` to an absolute path if the copy should use the same cache as the
packaged default.

For an application that owns several model services, declare them with
`Process` and supervise them with `run_stack`. For example, save this launcher
as `apps/local-models/main.py` and put the edited Cosmos YAML beside it as
`cosmos.yaml`.

```python
from pathlib import Path

from xr_ai_launcher import Process, run_stack

base = Path(__file__).resolve().parent
root = base.parents[1]

if __name__ == "__main__":
    run_stack(
        [
            Process(
                "cosmos",
                root / "services" / "vlm-server",
                "vlm_server",
                config=base / "cosmos.yaml",
            ),
        ],
        base,
    )
```

From the repository root, run the example with the launcher project available.

```bash
uv --config-file uv.toml run --project utils/xr-ai-launcher python apps/local-models/main.py
```

For a different checkpoint supported by the same runtime, start with the
service YAML. Update the model, architecture options, and consumer adapter
as needed. An independently hosted model only needs a compatible endpoint
in the consumer profile.

For a new runtime, the same list can include a command from your own uv
project. For example, a sibling `apps/my-depth-service/` project can expose
a `serve-depth` console script.

```python
Process("depth", base.parent / "my-depth-service", "serve-depth", config="depth.yaml")
```

The launcher passes the absolute path of `apps/local-models/depth.yaml` as
`--config`. Omit `config` if the service has its own defaults. The command
must accept `--ready-file PATH`, create that file once it can serve requests,
and stay in the foreground. On SIGTERM it should stop and wait for its own
workers and containers. Exit with a nonzero status on failure. This works
with a `src/` package layout and needs no registration or model dependencies
in the launcher. Refer to {doc}`/components/launcher-and-process-model`.

## Configuration layers

| Layer | Location | Responsibility |
|---|---|---|
| Service defaults | `services/<service>/<package>/default.yaml` | Models, images, ports, cache paths, and common runtime settings |
| Sample GPU profile | `agent-samples/<sample>/model-servers/yaml/<gpu-profile>.yaml` | Placement, memory budgets, concurrency, and workload overrides for that sample |
| Model selection | `agent-samples/<sample>/model-servers/main.py` | Explicit list of required local servers |
| Consumer profile | `agent-samples/<sample>/yaml/models*.json` | Client adapters and endpoints used by workers and capability services |

The launcher combines each server's service defaults with its entry in the
selected sample GPU profile. Use the full command as the profile key.
Sample values replace whole top-level fields;
there is no recursive inheritance. For example, a `hf_overrides` mapping
replaces the shared mapping entirely. Every selected server must have a
mapping in the profile, including `{}` if no overrides are needed.

The resulting complete YAML files are temporary startup inputs to the existing
service commands. Cache paths in service defaults resolve relative to the service
YAML; a sample `model_cache` override resolves relative to that sample profile.
The helper makes those paths absolute before launching services. Other relative
path settings must be supplied as absolute paths when added to an override.
Refer to {doc}`/reference/configuration` for the checked-in YAML and comments.

## Tune a sample and hardware combination

Edit the sample's GPU profile rather than copying complete server YAML files.
For example, this entry places Cosmos on GPU 0 with an explicit cache:

```yaml
vlm_server:
  cuda_visible_devices: "0"
  gpu_memory_utilization: 0.47
  kv_cache_memory_bytes: 1610612736
  max_model_len: 8192
  enforce_eager: true
```

`gpu_memory_utilization` controls vLLM's startup admission threshold. With
explicit `kv_cache_memory_bytes`, the byte value sizes the cache independently;
neither is a cap on total server memory. Embedding models retain a fractional
memory budget. Place STT and TTS alongside the larger models deliberately.

Context length, concurrency, image and video limits, and CUDA graph settings
can also affect memory. Tune them with placement and cache size, accounting for
all selected models and application processes; XR rendering also needs graphics
memory. The initial per-sample overrides retain the former conservative stack
budgets. Removing unused models leaves spare capacity rather than automatically
increasing the remaining models' allocations.

To support custom hardware, copy the closest profile YAML within that sample,
edit its server entries, and select its filename stem with `--gpu-profile NAME`.
An explicit profile bypasses automatic selection; it does not establish that
the models fit. Validate a cold start of the whole sample stack on the target
hardware and inspect vLLM's reported token capacity and concurrency.

## Change a model or endpoint

Stop models before changing service defaults, sample overrides, or ports. A
service default edit affects every sample and standalone launch that uses that server. Keep each
consumer profile's model adapters and endpoints synchronized with the service.
Consumer profiles do not need deployment ownership objects; the convenience
launcher's explicit server list controls local startup and shutdown.

For an independently operated or hosted model, start no local replacement:
configure the corresponding role in the sample's consumer profile and launch
the agent against that endpoint. If keeping some local models, edit the local
launcher list and its GPU-profile entries to match. Refer to
{doc}`/reference/agent-sdk-models` for adapters and credentials.

## Launch a service individually

Each model server ships its own `default.yaml`. To start Cosmos with its
packaged settings, run this command from the repository root.

```bash
uv run --project services/vlm-server vlm_server
```

The editable service projects share the repository's `models/` cache. A standalone
wheel uses `models/` in the working directory so the service can run with a
read-only package installation. To choose another cache or change server
settings, pass a complete YAML file with `--config`. Relative paths resolve
against that file. A missing explicit file stops startup.

The packaged settings target individual launch and can use more memory than a
multi-model sample stack. A sample override file is
partial and cannot be passed directly to a service command. For a manually
assembled stack, provide complete service YAML and tune the aggregate GPU use.
Refer to {doc}`/components/ai-services` for the service entry points and lifecycle.

(rag-embedding-health)=
## RAG embedding health

Tea making's RAG service reads the `embedding` role from the same
`yaml/models.local.json` profile as its worker. It calls embedding `health()`
before indexing and while reporting readiness. Preserve its health settings
when changing the endpoint.

For a hosted provider without a health route, set `readiness: none` in the
embedding role's `endpoint`. Otherwise use `readiness: health` and the
provider's `health_path`. Omitting these settings probes `/health`, which can
prevent RAG startup when that route is absent.

`readiness: none` disables only the health probe. The OpenAI-compatible
embedding adapter still requires a successful `GET /v1/models` for model
identity discovery during indexing, using the embedding role's credentials.
HTTP errors (including 401 and 404), transport failures, and invalid metadata
abort startup; fix the endpoint or its access settings before retrying. A
successful response with no matching backing `root` permits indexing without
persistent caching, so documents are re-embedded on every startup. `cache_key`
does not override missing metadata. Refer to
{ref}`v030-to-v040-embedding-service-identity-migration`
for the identity contract and {doc}`deploying-with-nim` for native Riva speech
and NIM configuration.
