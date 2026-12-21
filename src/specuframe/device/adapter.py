"""Serialize access to the Android transport without blocking the scheduler."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
from time import monotonic
from ..candidates import Observation
from ..observation.frame import Frame
from ..common.actions import pixel_arguments
from .launchers import display_prompt
from .phone_device import PhoneTools


class Android:
    def __init__(self, config, directory, link=None):
        self.config, self.link = config, link
        self.stack = ExitStack()
        self.worker = ThreadPoolExecutor(1)
        self.directory = directory
        self.last_pts = None
        self.sequence = 0

    async def call(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self.worker, fn, *args)

    def _open(self):
        from dataclasses import replace

        cfg = replace(self.config, work_dir=self.directory)
        source = None
        if self.link:
            from .direct_device import AppFeed, AppTools
            from ..observation.video_prefetch import FeedClient

            feed = self.stack.enter_context(closing(AppFeed(self.link, vars(cfg))))
            fd = self.stack.enter_context(feed.executor_fd())
            source = self.stack.enter_context(closing(FeedClient(os.dup(fd))))
            self.phone = AppTools(cfg)
        else:
            root = Path(
                os.getenv("SPECUFRAME_PHONE_DIR", Path.home() / ".local/share/specuframe/phone")
            )
            path = Path(cfg.phone_connection or root / "runtime/connection.json").expanduser()
            cfg = replace(
                cfg,
                phone_connection=str(path),
                device=cfg.device or json.loads(path.read_text())["serial"],
            )
            self.phone = PhoneTools(cfg)
        self.stack.callback(self.phone.close)
        self.phone.preflight(video_source=source)
        self.apps = display_prompt(self.phone.launchers.labels)

    async def __aenter__(self):
        try:
            await self.call(self._open)
        except BaseException:
            await self.__aexit__()
            raise
        return self

    async def __aexit__(self, *args):
        try:
            await self.call(self.stack.close)
        finally:
            self.worker.shutdown()

    def _read(self, confirmed, candidate):
        data, tree = self.phone.observe_video(candidate=candidate)
        metrics = dict(self.phone.last_screenshot)
        pts = metrics.get("frame_pts_us")
        if pts is None or pts != self.last_pts:
            self.sequence += 1
        self.last_pts = pts
        frame = Frame(data, tree, self.phone.screen_size, monotonic(), metrics)
        return Observation(self.sequence, confirmed, frame)

    async def observe(self, confirmed):
        return await self.call(self._read, confirmed, True)

    async def reference(self, request, confirmed):
        from ..observation.video_observation import NoMatch

        try:
            return await self.call(self._read, confirmed, False)
        except NoMatch as exc:
            raise TimeoutError("Reference unavailable") from exc

    async def execute(self, check, current):
        turn = self.link.voice.active if self.link and self.link.voice else None

        def send():
            if not current():
                return dict(state="cancelled", dispatch_started=False)
            if turn is not None:
                self.link.expected_turn = turn
            args = pixel_arguments(
                dict(name="mobile_use", arguments=dict(check.action)), *check.latest.data.size
            )
            return self.phone.execute(args)

        return await self.call(send)

    async def settle(self, check):
        if check.action["action"] == "wait":
            return
        from PIL import ImageChops
        from ..validation.screen import planes
        from ..observation.video_click import ClickSettle
        from ..observation.video_swipe import body_change

        anchor = check.latest.data
        early = None
        click = check.action["action"] == "click"
        stable = click and self.config.stable_click_transition
        if (stable or (click and self.config.early_click_settle)) and anchor.metrics.get("click_luma"):
            early = ClickSettle(check.action["coordinate"], anchor.metrics.get("frame_pts_us"))
        start = monotonic()
        deadline = start + 0.15
        await asyncio.sleep(0.05)
        previous = check.latest.frame_id
        while monotonic() < deadline:
            obs = await self.observe(check.current.step_id)
            if obs.frame_id != previous:
                previous = obs.frame_id
                base, new = planes(anchor, obs.data)
                if base.size != new.size:
                    return "geometry"
                diff = ImageChops.difference(base, new)
                large = body_change(diff) >= 0.02
                if large and not stable:
                    return "changed"
                if not obs.data.metrics.get("click_luma"):
                    early = None
                if early:
                    elapsed = (obs.data.captured_at - start) * 1000
                    if early.ready(obs.data, diff, new, elapsed, large=large):
                        if large or self.config.early_click_settle:
                            return "stable_large" if large else "stable_small"
            await asyncio.sleep(min(0.006, max(0, deadline - monotonic())))
        return "deadline"
