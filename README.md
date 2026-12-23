# SpecuFrame

**Prepare ahead. Select on demand.**

[简体中文](README.zh-CN.md) · [Running SpecuFrame](docs/running.md#running-specuframe) · [Configuration](configs/sf-s1.toml) · [Evaluation](docs/evaluation.md#english-quick-start)

SpecuFrame is a low-latency GUI agent framework for Android. It continuously receives screen frames from the phone, predicts several candidate actions in parallel, and uses the latest frame to select an action at execution time.

**What’s included**

This repository contains the Python runtime and offline replay examples. Live use requires model services and a compatible Android bridge or direct-connect app. The app, device bridge, video and gesture components, model weights, and OCR engine are not included. See the [live deployment guide](docs/running.md#live-deployments).

## 1. Traditional GUI agent architecture

A typical serial GUI agent **requests an observation on demand and waits for it to arrive**. After the phone completes an action, the runtime waits for the interface to respond, then requests a screenshot and on-screen text. Only when the observation arrives does the model begin predicting the next action.

![A serial GUI agent waits for the phone, the interface, and the observation before running inference and sending the next action.](docs/figures/on-demand.svg)

### 1.1 On-demand screen transfer increases observation lag

**Observation lag** means that the screen the model sees may be out of date by the time the phone acts. The interface can change while the screenshot travels to the model and again while the model predicts an action.

By the time the model receives frame F1, the phone is already showing F2. When inference finishes at F4, the filter panel has expanded. **Newest** has moved down, and the original coordinates now point to **Comedy**.

![The filter panel expands from F1 to F4. Transfer and inference both add to the time between capture and tap.](docs/figures/observation-lag.svg)

### 1.2 How long should the agent wait for the page to settle?

It makes sense for a GUI agent to wait for the page to settle before acting, but common ways of deciding when to proceed have limitations.

The agent may wait too long or act too soon.

| Method | When to proceed | Limitation |
| --- | --- | --- |
| Fixed delay | After a preset interval, such as one second | Too long for a quick filter change, too short for a new page |
| Compare UI trees | Successive reads show the same controls and states | Reading the tree can add significant latency. Custom controls may be missing, and two empty trees can look stable. |
| Compare screenshots | The difference between consecutive frames falls below a threshold | A carousel or video keeps changing even when the target is ready. |
| Wait for accessibility events to stop | No relevant events arrive for a set period | Unrelated regions may keep emitting events, and changes to the target may emit none. |

### 1.3 Retrying a stale action in a serial loop

Sending the tap predicted from F1 would select **Comedy** and could take several more actions to undo. Checking the target before dispatch can catch the mistake. In a serial loop, the agent must then collect a fresh observation, run inference again, and check the new action.

![Both paths begin with the same screenshot. Acting immediately can require several corrections. Rejecting the stale tap still leaves a full serial retry.](docs/figures/serial-retry.svg)

## 2. SpecuFrame’s low-latency architecture

Traditional agents request an observation on demand and wait for it to arrive. SpecuFrame’s guiding principle is **“Prepare ahead. Select on demand.”** Before the first tap prediction returns, the runtime can start a second prediction using a newer frame. If the first tap is already stale, the second prediction may be nearly complete. The trade-off is extra computation.

### 2.1 Streaming brings observations to the model ahead of time

The phone continuously streams video to a server that buffers recent frames. Each inference request takes the latest usable frame from the buffer when it starts.

Below, F5 is still in transit and F4 is ready. The model can start with F4 immediately.

![The server selects F4 from its buffer while F5 is still in transit. Inference begins on F4.](docs/figures/video-stream.svg)

### 2.2 Action validation — Has the action gone stale?

In an LLM-based agent, inference takes time, so the screen can change before the model returns an action. SpecuFrame checks whether the action still applies before sending it to the phone. For a tap predicted from F2, the runtime checks the target region again on F7. It accepts the tap if the coordinates still point to **Newest** and discards it if they now point to **Comedy**.

![Two possible outcomes for the same tap. The runtime accepts it when the target stays in place and rejects it when the target moves.](docs/figures/click-check.svg)

### 2.3 SpecuFrame-S1/S2 (SF-S1/S2) — Predict in parallel and select a valid action on demand

Requests for the same step share an execution history. Each samples the latest usable frame at launch. The runtime checks candidates in arrival order and **accepts at most one per step**.

#### SF-S1 for limited concurrency

SF-S1 starts a new schedule at each step. The first ready replica can launch immediately. All later requests in that step, including retries, share one minimum launch interval. Once an action wins, the runtime cancels the remaining requests. Prefill lets other replicas prepare the next history while the phone carries out the action.

Our local deployment uses two independent `qwen4-35b-a3b` replicas to limit the impact of concurrent requests on single-request latency. In step 2 below, B is already processing the newer frame F7 when A’s candidate fails validation. The retry is already underway.

![In SF-S1, A wins step 1. B cancels its request and prefills H2. In step 2, A’s candidate fails, B wins, and A prefills H3.](docs/figures/sf-s1-flow.svg)

#### SF-S2 for ample concurrency

SF-S2 shares one launch clock across steps and user instructions in a live session. After an ordinary action wins, outstanding requests keep running. By default the scheduler discards their late results. A new instruction cancels previous predictions and retains committed history. The executor stays idle between instructions.

The diagram shows four replicas sharing a global launch interval Δt. Each prediction takes d = 4Δt. The first four requests start at 0, Δt, 2Δt, and 3Δt. From time d onward, a candidate arrives every Δt and a ready replica can immediately start another request.

![Four SF-S2 streams continuously sample frames and return candidates A0 through A7. Accepting an action leaves other streams running.](docs/figures/sf-s2-flow.svg)

## 3. Coordination and history in long tasks

### 3.1 An asynchronous Helper

We chose `qwen4-35b-a3b` for its low inference latency. Its speed makes it a good fit for the **executor** role, where it can act quickly on the current screen. For tasks that exceed its capabilities, we can pair it with a slower, more capable **Helper**. Waiting for the Helper to produce a plan at every step would erode the executor’s speed advantage, so the two models work asynchronously.

### 3.2 Compact earlier steps with a summary

Screenshots, extracted text, and action records accumulate over a long task. A Helper summary can replace the part of the trajectory it covers while preserving recent steps in full. For example, after 24 steps, a summary through step 20 leaves steps 21–24 intact.

## Quick start

From the repository root on Linux with Python 3.11 or newer, run a simulated session without a phone, API key, model or GPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
specuframe replay --config configs/sf-s1.toml
specuframe replay --config configs/sf-s2.toml
```

Each replay prints JSON with two simulated clicks, a final reply and a session ID. Run `python examples/continuous_ab.py` to compare how the scheduler handles the same late candidate with cross-step reuse enabled and disabled. See the [running guide](docs/running.md#running-specuframe) for device setup and log analysis.

**Data and privacy**

Live operation can send instructions, screenshots and extracted text to model providers. The Helper can upload images and use web tools. Check service endpoints and permissions before enabling live control. Keep credentials, screenshots and session logs private.

## Configuration

| Setting | [SF-S1](configs/sf-s1.toml) | [SF-S2](configs/sf-s2.toml) |
| --- | --- | --- |
| `executor.request_interval_ms` | 100 ms across all replicas, reset each step | 100 ms across all replicas in a live session |
| `executor.prefill` | Warm other replicas | Off |
| `device.swipe_gesture` | `"f80"` | `"f80"` |
| `executor.reuse_cross_step` | Off | Off by default, optional revalidation of previous-step clicks |
| History compaction | Rotate groups | Switch history without waiting for all replicas |
| Helper review interval / parallel limit | 4 steps / 1 | 2 steps / 2 |

For live runs, set `executor.instances` and supply a distinct endpoint for each instance. Set `helper.enabled = false` for executor-only operation. Set `device.video_ocr = false` if you have no OCR engine. The [serial profile](configs/serial.toml) uses one executor with the Helper disabled. To compare scheduling strategies in isolation, keep the other settings the same.

## Code map

| Module | Responsibility |
| --- | --- |
| [Runtime](src/specuframe/runtime.py) and [session](src/specuframe/session.py) | Instructions, interruptions and history |
| [Scheduler](src/specuframe/executor/scheduler.py) and [context](src/specuframe/context.py) | Replica selection, prefill and history compaction |
| [Observations](src/specuframe/observation/) and [screen checks](src/specuframe/validation/screen.py) | Frame preparation and visual validation |
| [Candidates](src/specuframe/candidates.py) and [dispatcher](src/specuframe/action/dispatcher.py) | Acceptance rules and device receipts |
| [Helper](src/specuframe/helper/) and [executor model](src/specuframe/models/qwen.py) | Model adapters and review flow |
| [Examples](examples/) and [tests](tests/) | Offline simulations and regression tests |

## Acknowledgements and license

SpecuFrame uses components adapted from MobileAgent and DeepSeek Harness. See the [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and license terms.

SpecuFrame is available under the [MIT License](LICENSE). For research use, see [CITATION.cff](CITATION.cff).
