<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Model profiles and deployment

## Overview

How an `xr_ai_app` application finds its models: the profile file, how a profile is selected, the model servers a
profile can name, and how to point a profile at hosted or NIM endpoints. This page is the single place for the
profile file format; {doc}`choosing-models` says which model to put in it, and {doc}`deploying-with-nim` covers
operating NIM endpoints. Samples that have not moved to `xr_ai_app` still use `yaml/models.json` with
`model-servers/` launchers, documented in {doc}`customizing-model-servers`.

## The profile file

A profile is JSON or YAML named `models.<name>.json` (or `.yaml`, `.yml`) beside the sample's `yaml/app.yaml`. The
`models` mapping holds one entry per role; the optional keys `profile`, `roles` and `budgets` add metadata, role
sharing and per-role limits. A trimmed example of a `models.local.json`:

```json
{
  "profile": {"name": "local", "description": "Everything on one GPU."},
  "models": {
    "perceive": {
      "category": "vlm",
      "adapter": {"kind": "openai_compat", "model_name": "llm"},
      "endpoint": {"base_url": "http://localhost:8108"}
    }
  },
  "budgets": {"perceive": {"max_concurrency": 2}}
}
```

- `adapter` selects the wire protocol and `endpoint` says where the server is. An app profile starts nothing: the
  server must already be running, so entries leave `deployment` out (it defaults to `external` ownership).
- `roles` maps a role to another entry so one server can fill several roles.
- `budgets` caps `max_concurrency` per role so background work cannot starve the foreground turn.

## How a profile is selected

The first of these that is set wins:

1. `--profile <name-or-path>` on the command line.
2. The `XR_AI_PROFILE` environment variable.
3. `profile:` in `app.yaml`.
4. The default name `models`, which is the older `models.json`.

A value with a path separator or a `.json`, `.yaml` or `.yml` suffix is a path, relative to the directory of
`app.yaml`. Any other value is looked up as `models.<name>.json`, `.yaml` or `.yml` in that directory. Refer to {doc}`/reference/configuration` for the generated field
reference.

## Model servers

App samples are grouped by the model servers they need. A group folder, such as
`app-samples/single-multimodal-model-examples/`, has one `model-servers/` launcher that starts the local servers
its samples' profiles point at, before an app runs, and one `launch.py` that starts DeviceIOHub and a sample's app. Its `--gpu-profile` placement files hold exactly the group's services,
placed and sized for that GPU; ports, models and images come from each service's own YAML under `services/`, so
{doc}`customizing-model-servers` applies unchanged. Samples
that are not grouped yet run their agent sample's model-server stack from their own `model-servers/` launcher.

The optional servers include `nano` (a text model for `answer`), `magpie` (Magpie TTS for `speech_out`), `stt`
(batch speech to text for `speech_in`) and `ocr`, a container whose image is built once (refer to
{ref}`ocr-serving`).

## Hosted and NIM endpoints

A `hybrid` profile points `answer` at a hosted endpoint, with `api_key_env` naming the environment variable that
holds the key (never put the key in the file):

```json
{
  "answer": {
    "adapter": {"kind": "openai_compat", "model_name": "nvidia/llama-3.3-nemotron-super-49b-v1.5"},
    "endpoint": {"base_url": "https://integrate.api.nvidia.com/v1", "api_key_env": "NVIDIA_API_KEY"}
  }
}
```

A `nim` profile has `external` entries for every role, so no model server runs locally for it. Deploy and validate the NIM endpoints first; {doc}`deploying-with-nim` explains ownership, credentials
and the smoke check.

## Related pages

- {doc}`choosing-models`: roles, categories and where the models run.
- {doc}`/components/ai-services`: the bundled model servers and OCR serving.
- {doc}`customizing-model-servers`: the earlier `model-servers/` launchers.
