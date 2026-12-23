"""Thin front ends over a single session runtime."""

import argparse
import asyncio
from contextlib import asynccontextmanager, AsyncExitStack
import json
from pathlib import Path
from .config import Settings
from .session import Session
from .runtime import Runtime


def emit(data):
    print(json.dumps(data, ensure_ascii=False), flush=True)


@asynccontextmanager
async def live(cfg, device, key=None, sample=None):
    from .models.qwen import Qwen
    from .validation.screen import Screen

    session = Session(cfg.output, key)
    async with AsyncExitStack() as stack:
        apps = device.apps + "\n"
        model = Qwen(cfg, session, apps)
        stack.push_async_callback(model.close)
        await model.check()
        helper = None
        if cfg.helper.enabled:
            from .common.task_instructions import with_helper_app_note
            from .helper.deepseek import DeepSeek

            if sample:
                apps = with_helper_app_note(
                    apps, app_name=sample.get("app_name", ""), app_name_chn=sample.get("app_name_CHN", "")
                )
            helper = DeepSeek(cfg, session, apps)
            stack.push_async_callback(helper.close)
        runtime = Runtime(cfg, session, device, model, Screen(), helper)
        stack.push_async_callback(runtime.close)
        yield runtime


async def chat(cfg, device, key=None, inbox=None):
    if inbox:
        from .device.direct_device import NewConversation
    while True:
        async with live(cfg, device, key) as rt:
            session = rt.session
            print("session", session.key, flush=True)
            if inbox:
                await asyncio.to_thread(inbox.sync_chat, session.key, session.turns)
            job = None
            read = None
            try:
                while True:
                    if read is None:
                        read = asyncio.create_task(
                            asyncio.to_thread(inbox.next_event if inbox else input)
                        )
                    done, _ = await asyncio.wait(
                        [read, job] if job else [read], return_when=asyncio.FIRST_COMPLETED
                    )
                    if job in done:
                        if not job.cancelled():
                            if job.exception():
                                print("Error:", type(job.exception()).__name__, flush=True)
                            if inbox:
                                await asyncio.to_thread(inbox.sync_chat, session.key, session.turns)
                            else:
                                emit(session.turns[-1])
                        job = None
                    if read not in done:
                        continue
                    try:
                        text = read.result()
                    except EOFError:
                        return
                    read = None
                    if inbox and isinstance(text, NewConversation):
                        key = text.key
                        break
                    if text is None or (not inbox and text == "/stop"):
                        rt.stop()
                    elif not inbox and text == "/exit":
                        return
                    elif not inbox and text == "/new":
                        key = None
                        break
                    elif not inbox and text.startswith("/resume "):
                        key = text.split(maxsplit=1)[1]
                        break
                    elif text.strip():
                        new = rt.start(text, inbox.active_id if inbox else None)
                        if new:
                            job = new
                        elif inbox:
                            await asyncio.to_thread(inbox.sync_chat, session.key, session.turns)
            finally:
                if read:
                    read.cancel()


async def main_async(args, cfg):
    if args.mode in ("evaluate", "evaluate-report"):
        from .evaluation.cli import main as evaluate

        return await evaluate(args, cfg, emit)
    if args.mode == "replay":
        from .replay import run, trajectory

        session = Session(cfg.output)
        emit(
            await trajectory(cfg, session, args.trajectory)
            if args.trajectory
            else await run(cfg, session)
        )
        return
    if args.mode == "report":
        from .telemetry import Trace

        trace = Trace()
        path = Path(args.directory) / "trace.jsonl"
        trace.rows = [json.loads(line) for line in path.read_text().splitlines()]
        emit(trace.report())
        return
    from .device.adapter import Android

    directory = Path(cfg.output) / "device"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.mode == "direct":
        from .device.direct_device import VoiceServer, paired

        with VoiceServer(directory / "credentials") as server:
            while True:
                with paired(
                    args.host, args.port, Path(args.ticket), args.timeout, "voice", server=server
                ) as link:
                    async with Android(cfg.device, directory, link) as device:
                        await chat(cfg, device, link.conversation, link.voice)
                if args.once:
                    return
    async with Android(cfg.device, directory) as device:
        if args.mode == "chat":
            await chat(cfg, device, args.session)
        else:
            raw = Path(args.file).read_text(encoding="utf-8")
            rows = (
                json.loads(raw)
                if raw.lstrip().startswith("[")
                else [json.loads(line) for line in raw.splitlines() if line.strip()]
            )
            for item in rows:
                async with live(cfg, device, sample=item) as rt:
                    turn = await rt.start(item["task_name"])
                    emit(
                        dict(
                            task_id=item["task_id"],
                            session=rt.session.key,
                            result=turn,
                            timing=rt.session.trace.report(),
                        )
                    )


def main():
    parser = argparse.ArgumentParser(prog="specuframe")
    commands = parser.add_subparsers(dest="mode", required=True)
    from .evaluation.cli import add_commands

    add_commands(commands)
    for name in ("replay", "chat", "benchmark", "direct", "report"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--config")
        if name == "replay":
            cmd.add_argument("--trajectory")
        elif name == "chat":
            cmd.add_argument("--session")
        elif name == "benchmark":
            cmd.add_argument("file")
        elif name == "report":
            cmd.add_argument("directory")
        elif name == "direct":
            cmd.add_argument("--host", required=True)
            cmd.add_argument("--port", type=int, required=True)
            cmd.add_argument("--ticket", required=True)
            cmd.add_argument("--timeout", type=float, default=600)
            cmd.add_argument("--once", action="store_true")
    args = parser.parse_args()
    asyncio.run(main_async(args, Settings.load(getattr(args, "config", None))))
