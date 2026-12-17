<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Choosing models per role

## Overview

Applications ask for a model by job, and a profile says which model fills each job. This guide lists the roles, the
categories of model that may fill them, and three common ways to place them. Use it to decide what to put in
`yaml/models.<profile>.json` for your application.

## Roles

| Role | Job | Categories that may fill it | Earlier name |
| --- | --- | --- | --- |
| `perceive` | Describe or question what a frame shows | `vlm` | `vlm` |
| `decide` | Pick one of N choices (intent, routing, judge) | `decision` | `decision` |
| `extract` | Turn text or an image into structured fields | `llm`, `vlm` | none |
| `answer` | Conversational reply and tool loop | `llm` | `llm` |
| `ack` | Short acknowledgment while the answer is produced | `llm` | `acknowledgment_llm` |
| `embed` | Text embeddings for retrieval | `embedding` | `embedding` |
| `speech_in` | Speech to text | `stt` (the `speaker_stt` preset for speaker ASR) | `speaker_stt` or `stt` |
| `speech_out` | Text to speech | `tts` | `tts` |

An application names only the roles it uses: a camera-question app might need `perceive`, `decide`, `speech_in`
and `speech_out`, and a conversation adds `answer` and `ack`. Other role names are allowed for sample-specific jobs.
A profile can fill several roles with one entry through its `roles` map. An entry whose category does not match
the role fails when the profile loads, with the file and role name in the message.

The profile also selects speech input: a `speech_in` entry with the `speaker_stt` preset (and the speaker ASR
service's `base_url`) is speaker ASR, any other `stt` entry is batch speech to text. `voice_gate.yaml` only tunes
voice behaviour and names no endpoint.

<!-- docs-snippet: run group=roles cwd=yaml -->
```python
from xr_ai_app import App, PerConnection

app = App.from_config("app.yaml", profile="local", enrollment=PerConnection(admit=None))
print(app.role("decide").name)
try:
    app.role("not-a-role")
except KeyError as error:
    print(error)  # names the profile file and lists the roles it defines
```

## Where the models run

| Profile | Meaning | Choose it when |
| --- | --- | --- |
| `local` | Every model on one Spark or RTX PRO 6000 (or two 48 GB GPUs), started by the sample's `model-servers/` launcher | You have the GPU and want nothing hosted |
| `hybrid` | `answer` and `extract` on a hosted large model; perception, decisions, speech and embeddings local | Recommended: the best language model without giving up local perception |
| `nim` | NIM endpoints for every role; nothing is started | Models are deployed and operated elsewhere |

`hybrid` needs `NVIDIA_API_KEY` for the hosted entry. Each sample ships one local profile, `models.json`; add a
`models.hybrid.json` or `models.nim.json` beside it and choose it with `--profile`. Refer to {doc}`profiles-and-deployment` for the
file format, selection order and model servers.

## How to decide

1. Start from the profile that matches where the models run.
2. Change one role at a time, and compare the candidates on your application's own scenarios
   (`xr-ai-dev run app.py scenarios/ --real-models`) with the same profile and GPU placement.
3. Prefer the model that handles the cases closest to your use; break ties on latency and GPU memory.
