"""One phone's launcher snapshot. Only display names go into model requests."""
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import unicodedata
import uuid

from .packages import normalize_package_name

JAR = Path(os.getenv("SPECUFRAME_PHONE_DIR", Path.home()/".local/share/specuframe/phone")) / "launchers/launchers.jar"
LABEL_FILE = ".launcher-names.json"


def valid_label(label):
    # App labels are untrusted. Keep them single-line and out of chat delimiters.
    return (isinstance(label, str) and 0 < len(label) <= 80 and label.strip() == label
            and not any(c in "<>、" or unicodedata.category(c) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
                        for c in label))


def display_prompt(names):
    labels = sorted({s for s in names if valid_label(s)})
    return "\n\n设备可启动应用：" + "、".join(labels) if labels else ""


class LauncherCatalog:
    def __init__(self, rows=None):
        self.labels = {}
        self.packages = set()
        if isinstance(rows, list):
            for row in rows:
                if not isinstance(row, list) or len(row) != 2:
                    continue
                package, label = row
                if not (isinstance(package, str) and re.fullmatch(
                        r"[a-zA-Z][a-zA-Z0-9_]*(?:\.[a-zA-Z0-9_]+)+", package)
                        and valid_label(label) and label != package):
                    continue
                self.packages.add(package)
                self.labels.setdefault(label, set()).add(package)
        self.normalized = {}
        for name, packages in self.labels.items():
            self.normalized.setdefault(normalize_package_name(name), set()).update(packages)
        self.prompt = display_prompt(self.labels)

    def resolve(self, name):
        """A single package, None for unknown names, or an empty string for ambiguity."""
        name = name.strip()
        if name in self.packages:
            return name
        candidates = self.labels.get(name) or self.normalized.get(normalize_package_name(name))
        if not candidates:
            return None
        return next(iter(candidates)) if len(candidates) == 1 else ""


def adb_catalog(device):
    """Read once during ADB preflight, independently of the foreground activity."""
    remote = f"/data/local/tmp/ma-launchers-{uuid.uuid4().hex}.jar"
    errors = (OSError, ValueError, RuntimeError, subprocess.SubprocessError, StopIteration)
    try:
        device._run(["push", str(JAR), remote], timeout=8)
        output = device._run(["shell", f"chmod 444 {remote} && CLASSPATH={remote} "
                             "app_process /system/bin ReadLaunchers"], timeout=8).stdout
        line = next(line for line in output.splitlines() if line.startswith("LAUNCHERS="))
        return LauncherCatalog(json.loads(line[10:]))
    except errors as exc:
        logging.warning("Launcher query unavailable (%s), using built-in names", type(exc).__name__)
        return LauncherCatalog()
    finally:
        try:
            device._shell(["rm", "-f", remote], timeout=3)
        except errors:
            logging.warning("Unable to remove temporary launcher reader %s", remote)


def publish_names(directory, catalog):
    """Private handoff between batch processes, before the initial observation is published."""
    if catalog and catalog.labels:
        path = directory / LABEL_FILE
        try:
            with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
                json.dump(sorted(catalog.labels), f, ensure_ascii=False)
        except OSError:
            logging.warning("Unable to share launcher labels with Helper")


def take_prompt(directory):
    path = directory / LABEL_FILE
    try:
        with path.open(encoding="utf8") as f:
            path.unlink()
            names = json.load(f)
        return display_prompt(names) if isinstance(names, list) else ""
    except FileNotFoundError:
        return ""
    except (OSError, ValueError):
        logging.warning("Unable to read launcher labels")
        return ""
