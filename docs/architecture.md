# SpecuFrame runtime

[English README](../README.md) · [中文概览](../README.zh-CN.md) · [接入说明](running.md)

## What runs in parallel

A session owns one ordered device history. Executor replicas make predictions concurrently. Each request gets a snapshot of the current step and its own observation. The video service may supply the same frame twice on a static page. Replicas do not own separate copies of the device.

![The device feeds a frame buffer. Replicas read frames and shared history. Only one accepted proposal goes back to Android.](figures/architecture.svg)

The [runtime](../src/specuframe/runtime.py) builds each step from the session ID, instruction version, step number, current history and a history version called the epoch. A new user message changes the instruction version. A history switch or an invalidated speculative receipt changes the epoch. An old result cannot win under a new instruction or epoch.

## A decision from launch to receipt

1. The [pool](../src/specuframe/executor/pool.py) chooses an eligible replica with a free lease and no unfinished prefill. Equal scores rotate. When explicit prefill is disabled, the client can prefer a larger estimated reusable prefix.
2. The [scheduler](../src/specuframe/executor/scheduler.py) calls the device to observe the screen when it can launch. Each request carries the chosen replica, step and observation. Optional OCR belongs to the sampled frame. The screen may move before the result arrives.
3. Admission is serial. The scheduler requests a reference frame for a candidate and checks [ownership and step rules](../src/specuframe/candidates.py). A missing reference or incorrect confirmed step prevents acceptance. A rejected proposal does not change the phone.
4. The [Android validator](../src/specuframe/validation/screen.py) checks frame dimensions, then uses different evidence for different actions. Taps and long presses use local pixels and text. Swipes include the gesture region. Other actions can require page-level checks. App launch skips pixel comparison.
5. A single winner can reach the [dispatcher](../src/specuframe/action/dispatcher.py). It rechecks instruction ownership and permits only one outstanding device action. A wait is local. A completed receipt confirms execution at the device boundary. A later observation is still needed to tell whether the app did what the user intended.

| Previous device outcome | Consequence |
| --- | --- |
| Completed | Apply the relevant page wait, then allow the next candidate to pass admission. |
| Explicit failure or cancellation before dispatch | Invalidate dependent work and observe again. |
| Unknown or possibly executed | Stop and inspect the screen. An automatic retry might repeat a real side effect. |

A user can interrupt an instruction during inference or terminal review. The runtime invalidates the previous work and keeps the session. A receipt for an already dispatched action stays attached to its original step.

## SF-S1

![Two staggered predictions compete. The losing replica warms history while the phone processes the accepted action.](figures/sf-s1.svg)

The first request after the page wait goes to a ready replica. Further launches within the step are separated by at least `stagger_ms`. Another replica can return a usable proposal while an earlier one fails validation. Once an ordinary action wins, the scheduler cancels the remaining prediction tasks. Cancellation frees client resources. The inference server determines how quickly model work stops.

With `prefill = "ahead"`, the runtime can warm the accepted prefix on other participating replicas. The winner skips that batch. The next step can start on a ready replica. After that step has a winner, the runtime joins any remaining work from the preceding prefill batch before launching another. A prefill error falls back to the full history on the next request.

## SF-S2

![A starts the next prediction before the page settles. B keeps running, then its earlier result fails revalidation.](figures/sf-s2.svg)

Each instruction staggers initial launches once. After returning a prediction, each active replica has its own `repeat_delay_ms` before it can sample again. Setting the delay to zero removes the extra pause. Resource availability still applies. An ordinary winner does not cancel the other requests.

The next executor snapshot may provisionally mark a pending action as completed. This projection never becomes an authoritative session receipt. The next admission waits for the real receipt and page wait. If a definite pre-dispatch failure contradicts the projection, the runtime advances the epoch and cancels dependent requests.

### When a late click can compete

A previous-step result can compete only if cross-step reuse is enabled. The Android adapter requires all of the following, in addition to normal validation.

- The same session, instruction and epoch, exactly one step behind, with a newer reference frame.
- Both the previous action and the candidate are clicks. Repeated or nearby taps are rejected.
- The target has a unique OCR label of at least two characters at the same point in both frames. The current user instruction contains that label.
- Both the target region and the page pass the additional visual checks.

A late answer, handoff or swipe cannot use this path. Disabling reuse keeps the scheduling policy and discards late results. [The offline example](../examples/continuous_ab.py) uses synthetic targets. Its simulated validator does not exercise the Android image pipeline.

## Helper and session history

The [review board](../src/specuframe/helper/board.py) offers the first observation of an instruction to the optional Helper. Further reviews are spaced by committed step count. When all review slots are busy, only the newest pending position is kept. The board publishes the newest eligible result at a decision boundary. Late reviews cannot overwrite more recent advice or affect a different instruction.

An accepted streamed `answer` or `interact` tool name starts a separate review when the Helper is enabled. The runtime closes the executor stream. The Helper receives the signal type, history and reference observation, without the executor's proposed answer body. It can reply, request user input or return a correction if steps remain. With the Helper disabled, the executor supplies the full text.

The [session log](../src/specuframe/session.py) records user messages, steps, receipts, reviews and replies. The [context manager](../src/specuframe/context.py) changes the view presented to the executor. The underlying records remain on disk.

## Compaction and cache reuse

A new Helper summary can replace a covered prefix while leaving the more recent trajectory intact. The runtime estimates saved input tokens against the cost of processing the remaining history, using recent step duration and a configurable prefill cost. The default minimum gap between ordinary compactions is 16 steps. Reaching the hard input limit can force truncation even when regular compaction is off.

| Mode | Transition |
| --- | --- |
| `rolling` | One group keeps predicting while the other warms a compressed prefix. At a step boundary the returning group catches up, the view switches and the first group warms in turn. |
| `sync` | The history changes for all new requests together. With `wait_for_sync = true`, dispatch waits for a result from every participating replica on the switch step. SF-S2 defaults to false. |
| `off` | Skip summary-driven compaction. |

With `compaction = "auto"`, SF-S1 uses rolling groups and SF-S2 uses a unified switch. One replica switches directly. Prefix prefill and remote KV sharing are separate settings. Remote sharing requires a compatible server-side connector. Matching history alone cannot guarantee a server cache hit.

## Inspect a run

Use `specuframe report runs/SESSION_ID` for aggregate timing and look in `trace.jsonl` for the order of launches, results, checks, cancellation, acceptance, dispatch and receipt. Compare an accepted request's source step with its destination step to identify reuse. Simulation checks sequencing. It cannot establish device latency, model quality or actual cache performance.
