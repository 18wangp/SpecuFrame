# SpecuFrame quickstart

SpecuFrame is a Python runtime for an Android GUI agent. Independent model instances read a shared action history and sample the current screen when each request starts. The runtime rechecks each proposed action before it can reach the device. An optional asynchronous Helper reviews progress and writes the user-facing response when an executor asks to finish or hand off.

## Replay a short session

On Linux, run these commands from the project root with Python 3.11 or newer. The built-in simulation does not use a phone, GPU, API key or inference server.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
specuframe replay --config configs/sf-s1.toml
specuframe replay --config configs/sf-s2.toml
python examples/continuous_ab.py
python examples/scheduler_matrix.py
python -m unittest discover -s tests -v
```

The replay simulates two clicks and a final answer. Its JSON output includes the session ID, submitted actions and timing statistics. Open `runs/<session_id>/trace.jsonl` for the event sequence, or run `specuframe report runs/<session_id>` with the returned ID. Simulated latencies are for debugging only. Some adapter tests require optional packages.

## Choose a scheduler

| Mode | Launches | What happens after a device action wins |
|---|---|---|
| [SF-S1](../configs/sf-s1.toml) | Staggered within each step | Cancel remaining predictions. Prepare the committed prefix on other replicas when prefill is enabled. |
| [SF-S2](../configs/sf-s2.toml) | Stagger the first launches, then let each instance request fresh observations independently | Keep predictions in flight. The default Android validator allows a narrowly defined subset of late clicks from the immediately preceding step to compete again. |

Use SF-S1 first when replicas are scarce. SF-S2 is experimental. Set `executor.reuse_cross_step = false` to discard all previous-step candidates without changing the continuous schedule. A valid action can still miss the user's intended target, so use a supervised device and inspect the trace.

## Live deployments

Install the optional client dependencies with `python -m pip install -e '.[live]'`. A complete live setup also requires compatible model endpoints and an Android bridge with the expected video and gesture components. These binaries, the mobile app, OCR engine and model weights are not included. The [deployment guide in Chinese](running.md) lists the expected files and configuration. The [architecture notes](architecture.md) describe the event and memory policies.

Both SF-S1 and SF-S2 default to F80 swipes. In ADB mode, place a compatible `glide.jar` in `$SPECUFRAME_PHONE_DIR/glide/` (default `~/.local/share/specuframe/phone/glide/`). The F80 handshake is `READY 2 F80`. For a legacy D JAR, set `swipe_gesture = "d"` under `[device]`. Without a JAR, set `swipe_gesture = "adb"` to use Android system swipes. The bridge and video components are still required. Direct connections rely on the app for gestures.

Review your endpoints and preferences before enabling live operation. The model providers may receive instructions, screenshots and extracted screen text. Helper uploads can create remote copies of historical images. Keep pairing material, credentials and session traces private. The default output directory is excluded from Git.
