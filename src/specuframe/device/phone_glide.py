"""Phone-side two-point swipes. F80 coasts briefly and cancels a second touch."""
from concurrent.futures import ThreadPoolExecutor
import logging
import os
from pathlib import Path
import select
import subprocess
import time
import uuid


JAR = Path(os.getenv("SPECUFRAME_PHONE_DIR", Path.home()/".local/share/specuframe/phone")) / "glide/glide.jar"


class Glide:
    """One bounded request at a time. Discard the pipe after any uncertain reply."""

    def __init__(self, adb_path, serial, *, mode="f80"):
        if mode not in ("f80", "d"):
            raise ValueError("Unknown Glide gesture")
        self.mode = mode
        self.adb = [adb_path, "-s", serial]
        self.process = None
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="glide")
        self.ready = self.worker.submit(self._start)

    def _start(self):
        if not JAR.is_file():
            raise FileNotFoundError(
                f"Missing glide.jar at {JAR}. Provide a compatible JAR under "
                'SPECUFRAME_PHONE_DIR/glide/glide.jar or set swipe_gesture = "adb" '
                'in [device] to use Android system swipes.'
            )
        remote = f"/data/local/tmp/multiagents-glide-{uuid.uuid4().hex}.jar"
        try:
            subprocess.run([*self.adb, "push", str(JAR), remote], capture_output=True,
                           timeout=8, check=True)
            suffix = " F80" if self.mode == "f80" else ""
            self.process = subprocess.Popen(
                [*self.adb, "shell", "-T", f"CLASSPATH={remote} app_process /system/bin Glide{suffix}"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
            expected = b"READY 2 F80" if self.mode == "f80" else b"READY 1"
            if self._line(8) != expected:
                hint = (' For a legacy D JAR, set swipe_gesture = "d" in [device].'
                        if self.mode == "f80" else "")
                raise RuntimeError(
                    f"Glide handshake failed for {self.mode}. Expected {expected.decode()}. "
                    f"Check the installed glide.jar version.{hint}"
                )
        except BaseException:
            self._stop()
            raise
        finally:
            # app_process has loaded the single class by the time READY arrives.
            try:
                subprocess.run([*self.adb, "shell", "rm", "-f", remote], timeout=3,
                               check=True, capture_output=True)
            except (OSError, subprocess.SubprocessError) as exc:
                logging.warning("Glide cleanup failed for %s: %s", remote, exc)

    def _line(self, timeout):
        deadline = time.monotonic() + timeout
        fd = self.process.stdout.fileno()
        data = bytearray()
        while len(data) < 128:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([fd], [], [], left)[0]:
                raise TimeoutError("Glide response timed out")
            chunk = os.read(fd, 128)
            if not chunk:
                raise ConnectionError("Glide disconnected")
            data.extend(chunk)
            if data.endswith(b"\n"):
                return bytes(data).rstrip()
        raise ValueError("Invalid glide response")

    def check(self):
        self.ready.result()
        if self.process is None or self.process.poll() is not None:
            raise ConnectionError("Glide is not running")

    def swipe(self, start, end):
        self.check()
        if len(start) != 2 or len(end) != 2 or any(type(x) is not int for x in (*start, *end)):
            raise ValueError("Glide requires two integer pixel coordinates")
        command = (" ".join(map(str, (*start, *end))) + "\n").encode()
        try:
            if self.process.stdin.write(command) != len(command):
                raise ConnectionError("Incomplete glide command")
            status, move, total, count, *timing = self._line(4).split()
            move, total, count = int(move), int(total), int(count)
            if status != b"OK" or move < 200 or total < move + 100 or count < 5:
                raise ValueError("Invalid glide acknowledgement")
            result = dict(move_ms=move, total_ms=total, move_events=count)
            if self.mode == "f80":
                coast, press = map(int, timing)
                if coast < 80 or press < 20 or total < move + coast + press:
                    raise ValueError("Invalid F80 timing")
                result.update(coast_ms=coast, press_ms=press)
            elif timing:
                raise ValueError("Unexpected timing in D acknowledgement")
            return result
        except BaseException:
            self._stop()
            raise

    def _stop(self):
        proc, self.process = self.process, None
        if proc is not None:
            proc.stdin.close()
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            finally:
                proc.stdout.close()

    def close(self):
        self.worker.shutdown(wait=True)
        self._stop()
