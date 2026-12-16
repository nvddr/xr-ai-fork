<!--
  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# The rules every sample follows

- **Roles, not models.** Code asks for a role (`perceive`, `decide`,
  `answer_lightweight`, `answer_with_reasoning`); the group's `models.json`
  (`sdk-tour/models.json` for 01-12, `single-multimodal-model-examples/models.json`
  for its samples, `yaml/models.json` in the others) says
  which model fills it.
- **Output is explicit.** Everything spoken names where it goes:
  `p.reply(..., to=dialogue)` answers a turn, `p.say(..., to=dialogue)`
  speaks on the assistant's own initiative (`dialogue`, the kit's `Dialogue`,
  also keeps what was said, `dialogue.log`).
- **Context is explicit.** A model sees exactly the channels listed in its
  `context=[...]`. Channels are `ContextLog` (append; the oldest dropped when
  full, or summarized by a model role with the kit's `SummarizingLog`)
  or `ContextValue` (replaced); each names its scope: `app`, `participant`,
  `session`.
- **State has a lifetime.** `app.state`, `p.state` (the participant),
  `p.session.state` (the connection), `turn.state` (one turn).
- **Background work is named.** `p.spawn(coro, key=...)` outlives the turn;
  `p.cancel(key)` stops it; it is cleaned up when the participant leaves.
- **Routing is optional, and always visible.** One handler:
  `app.on_turn(fn)`. Several: `app.on_turn(routing.handle)` for a
  `routing = app.add(Router(...))`, or `decide.decide(...)` in your own
  handler (05). Every app says in one line where its turns go.
- **Long work goes behind the front end.** `Delegate` runs it as a job and
  turns its updates into context and speech; the back end never speaks.
- **Everything is traced** with ids that tie each event to its cause.
- **Frameworks plug in at the edges.** LangChain/LangGraph through the
  optional `xr_ai_kit.langchain` adapters; the core never imports them.
