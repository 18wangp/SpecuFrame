from io import BytesIO
from dataclasses import replace
import asyncio
import json
from tempfile import TemporaryDirectory
import unittest

from specuframe.candidates import Observation, Request, Step
from specuframe.config import Settings
from specuframe.session import Session
from specuframe.observation.frame import Frame

try:
    import httpx
    from PIL import Image
    from specuframe.models.qwen import Qwen
    from specuframe.helper.deepseek import DeepSeek
except ModuleNotFoundError as e:
    if e.name not in {"httpx", "PIL", "ada_url", "quickjs", "pyvips"}:
        raise
    LIVE = False
else:
    LIVE = True


def stream(events):
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content="".join("data: " + json.dumps(e) + "\n\n" for e in events),
    )


@unittest.skipUnless(LIVE, "Install specuframe[live] for mocked wire tests")
class WireTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.s = Session(temp.name)
        self.s.user("打开计算器")
        buf = BytesIO()
        Image.new("RGB", (128, 256), "white").save(buf, format="JPEG")
        self.frame = Frame(
            buf.getvalue(), dict(source="ocr", text='V1 "计算器" box=[20,20,300,300]'), (128, 256)
        )
        self.obs = Observation(1, 0, self.frame)
        self.calls = []

    async def test_repeat_feedback_is_a_separate_user_message_for_one_request(self):
        def http(req):
            self.calls.append(json.loads(req.content)["messages"])
            call = dict(function=dict(name="click", arguments='{"point":[111,222]}'))
            choice = dict(delta=dict(tool_calls=[call]), finish_reason="tool_calls")
            return stream([dict(choices=[choice])])

        q = Qwen(Settings(), self.s, transport=httpx.MockTransport(http))
        self.addAsyncCleanup(q.close)
        step = Step("s", 1, 1, self.s.history())
        await q.predict(Request(1, 0, step, self.obs, feedback="hint"))
        await q.predict(Request(2, 0, step, self.obs))
        first, second = self.calls
        self.assertEqual(first[-1], dict(role="user", content="hint"))
        self.assertEqual(first[-2]["role"], "user")
        self.assertIn("OCR for this step", first[-2]["content"][-1]["text"])
        self.assertEqual(first[:-2], second[:-1])
        self.assertEqual(first[-2]["content"][-1], second[-1]["content"][-1])

    async def test_new_instruction_repeated_only_on_first_decision(self):
        def http(req):
            body = json.loads(req.content)
            self.calls.append(body["messages"])
            if body["max_tokens"] == 1:
                return stream([dict(choices=[dict(delta={}, finish_reason="length")],
                                    usage=dict(completion_tokens=1))])
            call = dict(function=dict(name="click", arguments='{"point":[111,222]}'))
            choice = dict(delta=dict(tool_calls=[call]), finish_reason="tool_calls")
            return stream([dict(choices=[choice])])

        q = Qwen(Settings(), self.s, transport=httpx.MockTransport(http))
        self.addAsyncCleanup(q.close)
        # An interruption can arrive before the first instruction commits any action.
        self.s.user("先点曲风")
        self.s.user("改成点歌单")
        self.s.append("review", through=0, text="旧建议")
        step = Step(self.s.key, 3, 1, self.s.history())
        reminder = dict(role="user", content="用户最新指令：改成点歌单")
        for seq, lane in enumerate((0, 1, 0), 1):
            await q.predict(Request(seq, lane, step, self.obs))
            rows = self.calls[-1]
            self.assertEqual(rows.count(reminder), 1)
            self.assertEqual(rows[-1], reminder)
            self.assertIn("OCR for this step", rows[-2]["content"][-1]["text"])
        self.assertEqual(self.s.history(), step.history)
        await q.warm(0, step.history)
        self.assertNotIn(reminder, self.calls[-1])
        # The reminder only belongs to the first step of the turn.
        await q.predict(Request(4, 0, replace(step, step_id=3), self.obs))
        self.assertNotIn(reminder, self.calls[-1])

    async def test_native_stream_and_cache(self):
        def http(req):
            if req.url.path.endswith("/models"):
                return httpx.Response(200, json={"data": [{"id": Settings().executor.model}]})
            body = json.loads(req.content)
            self.calls.append(body)
            if len(self.calls) == 2:
                return httpx.Response(400, json={"error": {"message": "cache miss for image"}})
            return stream(
                [
                    {
                        "choices": [
                            dict(
                                delta={
                                    "tool_calls": [
                                        dict(function=dict(name="click", arguments='{"point":'))
                                    ]
                                }
                            )
                        ]
                    },
                    {
                        "choices": [
                            dict(
                                delta={"tool_calls": [dict(function=dict(arguments="[111,222]}"))]},
                                finish_reason="tool_calls",
                            )
                        ],
                        "usage": {
                            "prompt_tokens": 123,
                            "completion_tokens": body["max_tokens"] if body["max_tokens"] == 1 else 9,
                        },
                    },
                ]
            )

        q = Qwen(Settings(), self.s, transport=httpx.MockTransport(http))
        self.addAsyncCleanup(q.close)
        await q.check()
        step = Step(self.s.key, 1, 1, self.s.history())
        req = Request(1, 0, step, self.obs)
        for lane in [0, 0, 1]:
            action, stats = await q.predict(Request(1, lane, step, self.obs))
            self.assertEqual(action, dict(action="click", coordinate=[111, 222]))
            self.assertEqual(stats["tokens"], 123)
        self.assertEqual(
            [bool(c["messages"][-1]["content"][1]["image_url"]) for c in self.calls],
            [True, False, True, True],
        )
        sampling = dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0,
                        presence_penalty=0.0, repetition_penalty=1.0)
        for body in self.calls:
            self.assertEqual({k: body[k] for k in sampling}, sampling)
            self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual([m["role"] for m in self.calls[0]["messages"]], ["system", "user", "user"])
        self.assertIn("计算器", self.calls[0]["messages"][-1]["content"][-1]["text"])
        self.s.append("step", step=1, frame=self.frame.save(self.s.directory, 1), action=action)
        await q.warm(1, self.s.history())
        self.assertEqual(self.calls[-1]["max_tokens"], 1)
        self.assertEqual(self.calls[-1]["temperature"], 0)
        self.assertEqual(self.calls[-1]["messages"][-1]["role"], "assistant")

    async def test_projected_ack_matches_confirmed_wire_prefix(self):
        from specuframe.context import Context
        from specuframe.models.qwen import messages

        q = Qwen(Settings(), self.s)
        self.addAsyncCleanup(q.close)
        ctx = Context(Settings(), q, self.s)
        self.s.append(
            "step", step=1, frame=self.frame.save(self.s.directory, 1),
            action=dict(action="click", coordinate=[150, 150]),
        )
        self.s.append("review", through=0, text="continue")
        projected = ctx.prediction_history(1)
        q.prefix[0] = projected
        self.assertEqual(messages(q.system, self.s.history())[-2]["content"], "unknown")
        self.assertEqual(messages(q.system, projected)[-2]["content"], "completed")
        self.assertLess(q.score(0, self.s.history()), q.score(0, projected))
        self.s.receipt(1, dict(state="completed", dispatch_started=True, native_total_ms=42))
        self.assertEqual(messages(q.system, projected), messages(q.system, self.s.history()))
        self.assertEqual(q.score(0, self.s.history()), q.score(0, projected))

    def test_phone_preserves_confirmed_refusals(self):
        from unittest.mock import Mock
        from specuframe.device.direct_device import AppTools
        from specuframe.device.phone_device import PhoneTools

        for adapter in (PhoneTools, AppTools):
            with self.subTest(adapter=adapter.__name__):
                transport = Mock()
                refusal = dict(state="failed", dispatch_started=False, native_total_ms=1)
                transport.execute.return_value = transport.request.return_value = refusal
                phone = adapter(Settings().device, transport=transport)
                phone._screen_size = (720, 1280)
                result = phone.execute(dict(action="click", coordinate=[100, 200]))
                self.assertEqual(result["state"], "failed")
                self.assertIs(result["dispatch_started"], False)

    async def test_committed_prefetch_waits_for_id(self):
        await self._check_committed_prefetch(finish_early=True)

    async def test_slow_prefetch_inlines_once_and_keeps_upload_alive(self):
        await self._check_committed_prefetch(finish_early=False)

    async def _check_committed_prefetch(self, finish_early):
        import threading
        from datetime import datetime, timezone

        uploading = threading.Event()
        uploads = []
        release = asyncio.Event()

        async def http(req):
            if req.url.path.endswith("/files"):
                uploads.append(req.url.path)
                uploading.set()
                await release.wait()
                # Single JPEG multipart payload.
                data = req.content.split(b"image/jpeg\r\n\r\n")[1].split(b"\r\n--")[0]
                return httpx.Response(200, json=dict(
                    type="file", id="file-test", filename="step.jpg", mime_type="image/jpeg",
                    size_bytes=len(data), created_at=datetime.now(timezone.utc).isoformat(),
                ))
            self.calls.append(json.loads(req.content))
            return stream([
                dict(type="message_start", message=dict(id="msg", usage=dict(input_tokens=5))),
                dict(type="content_block_start", index=0,
                     content_block=dict(type="text", text='{"summary":"已打开","planning_advice":"继续"}')),
                dict(type="content_block_stop", index=0),
                dict(type="message_delta", delta=dict(stop_reason="end_turn"),
                     usage=dict(output_tokens=7)),
                dict(type="message_stop"),
            ])

        h = DeepSeek(Settings(), self.s, http_client=httpx.AsyncClient(transport=httpx.MockTransport(http)))
        self.addAsyncCleanup(h.close)
        frame = self.frame.save(self.s.directory, 1)
        history = self.s.history() + (
            dict(kind="step", step=1, action=dict(action="open", text="计算器"), frame=frame),
        )
        def sources():
            return [b["source"] for m in self.calls[-1]["messages"]
                    for b in m["content"] if b["type"] == "image"]

        async def drain():
            await asyncio.gather(*h.client._promotions)

        async with asyncio.timeout(5):
            h.prefetch_step(1, frame)
            self.assertTrue(await asyncio.to_thread(uploading.wait, 2))
            h.prefetch_step(1, frame)
            if finish_early:
                h.client.loop.call_soon_threadsafe(h.client.loop.call_later, 0.04, release.set)
            await h.ordinary(history, 1, self.obs, 1)
            expected = "file" if finish_early else "base64"
            self.assertEqual([s["type"] for s in sources()], [expected, "base64"])
            h.client.loop.call_soon_threadsafe(release.set)
            await h._run(drain())
            await h.ordinary(history, 1, self.obs, 1)
            self.assertEqual([s["type"] for s in sources()], ["file", "base64"])
            self.assertEqual(sources()[0]["file_id"], "file-test")
            self.assertEqual(len(uploads), 1)

    async def test_partial_timeout_keeps_ids_and_honors_budget(self):
        from specuframe.helper.native.files import Files

        async with httpx.AsyncClient() as client:
            files = Files(client, self.s.directory, "https://test.invalid/messages", None)
            files.index.available = lambda scope: {"ready": "saved"}
            release = asyncio.Event()
            versions = {k: dict(variantId=k) for k in ("ready", "slow")}

            async def upload(version):
                self.assertEqual(version["variantId"], "slow")
                await release.wait()
                return dict(fileId="new")

            files.upload = upload
            async with asyncio.timeout(2):
                ids = await files.resolve_all(
                    versions, wait_ms=0, can_inline=lambda missing: missing == {"slow"}
                )
                self.assertEqual(ids, {"ready": "saved"})
                self.assertIn("slow", files.inflight)
                asyncio.get_running_loop().call_later(0.01, release.set)
                ids = await files.resolve_all(versions, wait_ms=0, can_inline=lambda _: False)
                self.assertEqual(ids, {"ready": "saved", "slow": "new"})

    async def test_shared_upload_survives_cancelled_waiter(self):
        from specuframe.helper.native.files import Files

        async with httpx.AsyncClient() as client:
            files = Files(client, self.s.directory, "https://test.invalid/messages", None)
            ready, release = asyncio.Event(), asyncio.Event()
            uploads = []

            async def upload(version):
                uploads.append(version)
                ready.set()
                await release.wait()
                return dict(fileId="done")

            files.upload = upload
            version = dict(variantId="test")
            async with asyncio.timeout(2):
                first = asyncio.create_task(files.resolve_all({"image": version}))
                await ready.wait()
                shared = files.inflight["test"]
                first.cancel()
                await asyncio.gather(first, return_exceptions=True)
                self.assertIs(files.inflight["test"], shared)
                self.assertFalse(shared.cancelled())
                # Keep the upload running until the second caller can join.
                asyncio.get_running_loop().call_later(0.01, release.set)
                self.assertEqual(await files.resolve_all({"image": version}), {"image": "done"})
                self.assertFalse(files.inflight)
                self.assertEqual(uploads, [version])

    async def test_inline_budget_counts_repeated_screens(self):
        from types import SimpleNamespace
        from specuframe.helper.native.client import PythonHelperClient

        latest = dict(type="image", source=dict(sha256="last"))
        historical = dict(type="image", source=dict(sha256="old"))
        blocks = [historical, latest]
        stub = SimpleNamespace(
            _inline_image=latest,
            history=[dict(content=blocks)],
        )
        versions = {
            "sha256:old": dict(variantId="old", bytes=1024**2),
            "sha256:last": dict(variantId="last", bytes=1000),
        }
        self.assertTrue(PythonHelperClient._can_inline(stub, versions, {"sha256:old"}))
        blocks.insert(0, historical)
        self.assertFalse(PythonHelperClient._can_inline(stub, versions, {"sha256:old"}))

    async def test_deepseek_stop_snapshot(self):
        response_text = "答|结果是 42"

        def http(req):
            body = json.loads(req.content)
            self.calls.append(body)
            text = (
                response_text
                if "VERIFY_STOP" in str(body["messages"][-1])
                else '{"summary":"已打开","planning_advice":"继续"}'
            )
            return stream(
                [
                    dict(type="message_start", message=dict(id="msg", usage=dict(input_tokens=5))),
                    dict(
                        type="content_block_start", index=0, content_block=dict(type="text", text=text)
                    ),
                    dict(type="content_block_stop", index=0),
                    dict(
                        type="message_delta",
                        delta=dict(stop_reason="end_turn"),
                        usage=dict(output_tokens=7),
                    ),
                    dict(type="message_stop"),
                ]
            )

        h = DeepSeek(Settings(), self.s, http_client=httpx.Client(transport=httpx.MockTransport(http)))
        self.addAsyncCleanup(h.close)
        plan = await h.ordinary(self.s.history(), 0, self.obs, 1)
        self.assertEqual(plan["summary"], "已打开")
        self.s.append(
            "review",
            through=0,
            summary=plan["summary"],
            text=plan["planning_advice"],
            tail=plan["tail"],
        )
        verdict = await h.review(
            self.s.history(),
            dict(action="answer", text="错误答案草稿"),
            self.frame.save(self.s.directory, 1),
            True,
        )
        self.assertEqual(verdict["decision"], "answer")
        metric = next(r for r in self.s.trace.rows if r["event"] == "verification_model")
        self.assertEqual(metric["kind"], "answer")
        self.assertIsNotNone(metric["ttft_ms"])
        self.assertIsNotNone(metric["output_ms"])
        self.assertNotIn("text", metric)
        self.assertIn("42", verdict["text"])
        self.assertFalse(self.calls[-1].get("tools"))

        self.assertNotIn("错误答案草稿", json.dumps(self.calls[-1], ensure_ascii=False))
        legacy = self.s.history() + (
            dict(kind="step", step=1, frame=self.frame.save(self.s.directory, 1),
                 action=dict(action="answer", text="历史私有草稿")),
            dict(kind="reply", text="已公开答复"),
        )
        response_text = "交|请在设备上完成验证"
        verdict = await h.review(
            legacy, dict(action="interact", text="虚假登录请求"),
            self.frame.save(self.s.directory, 2), True,
        )
        self.assertEqual(verdict["decision"], "handoff")
        self.assertEqual(verdict["text"], "请在设备上完成验证")
        payload = json.dumps(self.calls[-1], ensure_ascii=False)
        for excluded in ("历史私有草稿", "虚假登录请求", "交|原文"):
            self.assertNotIn(excluded, payload)
        self.assertIn("已公开答复", payload)
        self.assertFalse(self.calls[-1].get("tools"))

    def test_voice_events_preserve_order_across_conversations(self):
        from specuframe.device.direct_device import NewConversation, VoiceInbox, conversation_hash

        voice = VoiceInbox()
        key = bytes(range(32))
        voice.publish(dict(turn=1, kind="confirmed", text=" first ", client_id="a" * 32))
        voice.publish(dict(turn=2, kind="confirmed", text="second"))
        self.assertEqual(voice.next_event(), "first")
        self.assertEqual(voice.active_id, "a" * 32)
        self.assertEqual(voice.interruption(), "superseded")

        voice.publish(dict(turn=3, kind="cancel"))
        voice.publish(dict(turn=4, kind="new", key=key.hex()))
        voice.publish(dict(turn=5, kind="confirmed", text="third", client_id="b" * 32))
        self.assertEqual(len(voice.events), 4)
        self.assertEqual(voice.next_event(), "second")
        self.assertEqual(voice.interruption(), "cancelled")
        self.assertIsNone(voice.next_event())
        new = voice.next_event()
        self.assertIsInstance(new, NewConversation)
        self.assertEqual(new.key, conversation_hash(key))
        self.assertEqual(voice.next_event(), "third")
        self.assertEqual(voice.active_id, "b" * 32)
        self.assertIsNone(voice.interruption())

    async def test_visual_and_direct_protocol(self):
        from specuframe.candidates import Check
        from specuframe.validation.screen import Screen
        from specuframe.device.direct_device import VoiceInbox, mobile_action
        from specuframe.common.actions import pixel_arguments

        voice = VoiceInbox()
        voice.publish(dict(turn=1, text="abc", kind="confirmed"))
        self.assertEqual(voice.next_event(), "abc")
        voice.publish(dict(turn=2, kind="cancel"))
        self.assertEqual(voice.interruption(), "cancelled")
        step = Step("s", 1, 1, self.s.history())
        action = dict(action="click", coordinate=[150, 150])
        check = Check(
            Request(1, 0, step, self.obs),
            action,
            step,
            self.obs,
            dict(action="click", coordinate=[750, 600]),
        )
        self.assertTrue(Screen().validate(check))
        self.assertTrue(Screen().allow_reuse(check))
        press = dict(action, action="long_press")
        self.assertTrue(Screen().allow_reuse(replace(check, action=press)))
        self.assertTrue(Screen().allow_reuse(replace(
            check, previous_action=dict(check.previous_action, action="long_press"))))
        args = pixel_arguments(dict(name="mobile_use", arguments=action), *self.frame.size)
        self.assertEqual(args["coordinate"], [19, 38])
        self.assertTrue(mobile_action(args))

    async def test_shared_backend_probing_and_counters(self):
        from specuframe.config import CacheConfig

        cfg = Settings(cache=CacheConfig(shared=True))
        supported = False

        def http(req):
            if req.url.path.endswith("/models"):
                return httpx.Response(
                    200,
                    json={"data": [{"id": cfg.executor.model, "root": "qwen", "max_model_len": 8192}]},
                )
            return httpx.Response(
                200, text='vllm:external_prefix_cache_hits_total{engine="0"} 128' if supported else ""
            )

        q = Qwen(cfg, self.s, transport=httpx.MockTransport(http))
        self.addAsyncCleanup(q.close)
        with self.assertRaisesRegex(RuntimeError, "No KV"):
            await q.check()
        supported = True
        await q.check()
        self.assertEqual(q.baseline[0]["vllm:external_prefix_cache_hits_total"], 128)
        self.assertEqual(q.refs[0].namespace, q.refs[1].namespace)

    async def test_swipe_ocr_coordinates_and_reject_changed_patch(self):
        from specuframe.candidates import Check
        from specuframe.observation.video_ocr import screenshot_box
        from specuframe.validation.screen import Screen

        self.assertEqual(
            screenshot_box([30, 60, 60, 120], (300, 600), (160, 320)), [100, 100, 200, 200]
        )
        buf = BytesIO()
        Image.new("RGB", (128, 256), "black").save(buf, format="JPEG")
        step = Step("s", 1, 1, self.s.history())
        action = dict(action="click", coordinate=[150, 150])
        changed = Observation(2, 0, Frame(buf.getvalue(), None, self.frame.size))
        check = Check(Request(1, 0, step, self.obs), action, step, changed, None)
        self.assertFalse(Screen().validate(check))
