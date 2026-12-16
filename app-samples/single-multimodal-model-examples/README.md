<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Single-multimodal-model samples

Apps that need one multimodal model (the Cosmos VLM) plus speech in (speaker
ASR) and speech out (Pocket TTS). The samples in this folder share those
servers and one launcher for them, [`model-servers/`](model-servers/README.md).

| Sample | What it shows |
|---|---|
| [`simple-vlm/`](simple-vlm/README.md) | ask about what the camera sees, by voice or by typing: one handler on the `xr_ai_app` core, no kit |

## Start the model servers

From this folder:

```bash
uv run --project model-servers single_multimodal_model_servers
```

The launcher returns once every server is ready; servers that already run are
reused. Then start a sample from its own folder (see its README). Stop the
servers with `--stop`, for example before switching to a sample of another
group.
