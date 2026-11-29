"""Safe, local Windows actions used by Jarvis.

Supports dynamic indexing and natural language launching of every application
installed on this Windows computer, along with safe desktop controls.
"""

from __future__ import annotations

import ctypes
import difflib
import os
import re
import shutil
import subprocess
import webbrowser
import winreg
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import quote_plus

from PIL import ImageGrab


@dataclass
class DesktopAction:
    """An action parsed from a voice command."""

    name: str
    argument: str = ""
    argument_data: tuple[str, str] | None = None
    needs_confirmation: bool = False


# Known website destinations
WEBSITES: dict[str, str] = {
    "google": "https://www.google.com",
    "youtube": "https://www.youtube.com",
    "gmail": "https://mail.google.com",
    "spotify": "https://open.spotify.com",
    "netflix": "https://www.netflix.com",
    "github": "https://github.com",
    "reddit": "https://reddit.com",
    "twitter": "https://x.com",
    "x": "https://x.com",
    "chatgpt": "https://chatgpt.com",
    "amazon": "https://www.amazon.com",
}

# Standard user folders
FOLDERS: dict[str, any] = {
    "desktop": lambda: Path.home() / "Desktop",
    "downloads": lambda: Path.home() / "Downloads",
    "documents": lambda: Path.home() / "Documents",
    "pictures": lambda: Path.home() / "Pictures",
    "music": lambda: Path.home() / "Music",
    "videos": lambda: Path.home() / "Videos",
}

# Virtual Keycodes
VK: dict[str, int] = {
    "enter": 0x0D,
    "escape": 0x1B,
    "tab": 0x09,
    "space": 0x20,
    "up": 0x26,
    "down": 0x28,
    "left": 0x25,
    "right": 0x27,
    "delete": 0x2E,
    "backspace": 0x08,
    "home": 0x24,
    "end": 0x23,
    "page up": 0x21,
    "page down": 0x22,
}

# Windows Hotkeys
HOTKEYS: dict[str, tuple[int, int]] = {
    "copy": (0x11, ord("C")),
    "paste": (0x11, ord("V")),
    "select all": (0x11, ord("A")),
    "undo": (0x11, ord("Z")),
    "redo": (0x11, ord("Y")),
    "save": (0x11, ord("S")),
    "new tab": (0x11, ord("T")),
    "close tab": (0x11, ord("W")),
    "refresh": (0x11, ord("R")),
    "switch window": (0x12, 0x09),
    "show desktop": (0x5B, ord("D")),
    "minimize window": (0x5B, 0x28),
    "maximize window": (0x5B, 0x26),
}


class WindowsAppRegistry:
    """Dynamic indexer for every application installed on this Windows PC."""

    def __init__(self):
        self.apps_raw: dict[str, tuple[str, str]] = {}
        self.norm_map: dict[str, tuple[str, str]] = {}
        self.process_map: dict[str, str] = {
            "notepad": "notepad.exe",
            "calculator": "CalculatorApp.exe",
            "calc": "CalculatorApp.exe",
            "file explorer": "explorer.exe",
            "explorer": "explorer.exe",
            "chrome": "chrome.exe",
            "google chrome": "chrome.exe",
            "edge": "msedge.exe",
            "microsoft edge": "msedge.exe",
            "vs code": "Code.exe",
            "visual studio code": "Code.exe",
            "code": "Code.exe",
            "windows terminal": "WindowsTerminal.exe",
            "terminal": "WindowsTerminal.exe",
            "antigravity": "Antigravity.exe",
            "spotify": "Spotify.exe",
        }
        self.refresh()

    @staticmethod
    def normalize(text: str) -> str:
        """Strip non-alphanumeric characters and lowercase."""
        return re.sub(r"[^a-z0-9]", "", text.lower())

    def refresh(self) -> None:
        """Scan Start Menu, Desktop, WindowsApps, and Registry App Paths."""
        self.apps_raw.clear()
        self.norm_map.clear()

        # 1. Start Menu & Desktop Shortcuts (.lnk)
        shortcut_dirs = [
            os.path.expandvars(r"%ProgramData%\Microsoft\Windows\Start Menu\Programs"),
            os.path.expandvars(r"%APPDATA%\Microsoft\Windows\Start Menu\Programs"),
            os.path.expandvars(r"%USERPROFILE%\Desktop"),
            os.path.expandvars(r"%PUBLIC%\Desktop"),
        ]
        for directory in shortcut_dirs:
            if not os.path.exists(directory):
                continue
            for lnk_path in Path(directory).rglob("*.lnk"):
                name = lnk_path.stem.strip()
                name_lower = name.lower()
                # Skip uninstaller and documentation utilities
                if any(x in name_lower for x in ["uninstall", "readme", "help", "documentation", "license"]):
                    continue
                self._register_entry(name, str(lnk_path))

        # 2. WindowsApps Execution Aliases (%LOCALAPPDATA%\Microsoft\WindowsApps)
        win_apps_dir = os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WindowsApps")
        if os.path.exists(win_apps_dir):
            for exe_path in Path(win_apps_dir).glob("*.exe"):
                stem = exe_path.stem.strip()
                stem_lower = stem.lower()
                if stem_lower not in ["wt", "gamebarelevatedft_alias"] and stem_lower not in self.apps_raw:
                    self._register_entry(stem, str(exe_path))

        # 3. Registry App Paths
        for root in [winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER]:
            for access in [winreg.KEY_READ, winreg.KEY_READ | winreg.KEY_WOW64_64KEY]:
                try:
                    with winreg.OpenKey(root, r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths", 0, access) as key:
                        count = winreg.QueryInfoKey(key)[0]
                        for i in range(count):
                            try:
                                sub = winreg.EnumKey(key, i)
                                with winreg.OpenKey(key, sub, 0, access) as sk:
                                    val, _ = winreg.QueryValue(sk, "")
                                    val = val.strip('"')
                                    if val and os.path.exists(val):
                                        stem = Path(sub).stem
                                        if stem.lower() not in self.apps_raw:
                                            self._register_entry(stem, val)
                            except Exception:
                                pass
                except Exception:
                    pass

        # 4. Standard Windows Built-ins & Common Aliases
        built_ins: dict[str, tuple[str, str]] = {
            "notepad": ("Notepad", "notepad.exe"),
            "calculator": ("Calculator", "calc.exe"),
            "calc": ("Calculator", "calc.exe"),
            "file explorer": ("File Explorer", "explorer.exe"),
            "explorer": ("File Explorer", "explorer.exe"),
            "task manager": ("Task Manager", "taskmgr.exe"),
            "taskmgr": ("Task Manager", "taskmgr.exe"),
            "paint": ("Paint", "mspaint.exe"),
            "mspaint": ("Paint", "mspaint.exe"),
            "snipping tool": ("Snipping Tool", "snippingtool.exe"),
            "cmd": ("Command Prompt", "cmd.exe"),
            "command prompt": ("Command Prompt", "cmd.exe"),
            "powershell": ("PowerShell", "powershell.exe"),
            "windows terminal": ("Windows Terminal", "wt.exe"),
            "terminal": ("Windows Terminal", "wt.exe"),
            "settings": ("Settings", "ms-settings:"),
            "clock": ("Clock", "ms-clock:"),
            "alarm": ("Alarm", "ms-clock:"),
            "camera": ("Camera", "microsoft.windows.camera:"),
            "chrome": ("Google Chrome", "chrome.exe"),
            "google chrome": ("Google Chrome", "chrome.exe"),
            "edge": ("Microsoft Edge", "msedge.exe"),
            "microsoft edge": ("Microsoft Edge", "msedge.exe"),
            "browser": ("Browser", "chrome.exe"),
            "vs code": ("Visual Studio Code", "code"),
            "visual studio code": ("Visual Studio Code", "code"),
            "vscode": ("Visual Studio Code", "code"),
            "code": ("Visual Studio Code", "code"),
            "antigravity": ("Antigravity", self.apps_raw.get("antigravity", ("Antigravity", "antigravity"))[1]),
            "anti gravity": ("Antigravity", self.apps_raw.get("antigravity", ("Antigravity", "antigravity"))[1]),
        }
        for alias, (disp, target) in built_ins.items():
            self._register_entry(disp, target, custom_alias=alias)

    def _register_entry(self, display_name: str, target: str, custom_alias: str | None = None) -> None:
        key = custom_alias.lower() if custom_alias else display_name.lower()
        if key not in self.apps_raw:
            self.apps_raw[key] = (display_name, target)

        norm = self.normalize(key)
        if norm and norm not in self.norm_map:
            self.norm_map[norm] = (display_name, target)

        # Record process name heuristic for closing
        if target.lower().endswith(".exe"):
            proc = Path(target).name
            self.process_map[key] = proc
            if norm:
                self.process_map[norm] = proc

    def resolve(self, query: str) -> tuple[str, str] | None:
        """Resolve a spoken query to (display_name, target_path_or_command)."""
        raw = query.strip().lower()
        norm = self.normalize(raw)
        if not norm:
            return None

        # 1. Exact normalized match
        if norm in self.norm_map:
            return self.norm_map[norm]

        # 2. Exact raw key match
        if raw in self.apps_raw:
            return self.apps_raw[raw]

        # 3. Substring matching (prioritize shortest length difference and prefix)
        candidates: list[tuple[int, str, str]] = []
        for k, (disp, target) in self.norm_map.items():
            if k.startswith(norm) or norm.startswith(k):
                candidates.append((abs(len(k) - len(norm)), disp, target))
            elif norm in k:
                candidates.append((abs(len(k) - len(norm)) + 10, disp, target))

        if candidates:
            candidates.sort(key=lambda x: x[0])
            return (candidates[0][1], candidates[0][2])

        # 4. Fuzzy match
        matches = difflib.get_close_matches(norm, self.norm_map.keys(), n=1, cutoff=0.52)
        if matches:
            return self.norm_map[matches[0]]

        return None

    def get_process_name(self, query: str) -> str | None:
        """Find the process name to terminate for a given application."""
        raw = query.strip().lower()
        norm = self.normalize(raw)
        if raw in self.process_map:
            return self.process_map[raw]
        if norm in self.process_map:
            return self.process_map[norm]

        resolved = self.resolve(query)
        if resolved:
            target = resolved[1]
            if target.lower().endswith(".exe"):
                return Path(target).name
            stem = Path(target).stem
            return f"{stem}.exe"
        return None


# Regex patterns for natural conversational application launching
OPEN_PATTERNS = [
    re.compile(
        r"^(?:(?:hey|hi|hello|ok|okay)[,\s]+)?(?:can|could|would|will)\s+you\s+(?:please\s+)?(?:open|launch|start|run|bring\s+up|fire\s+up)\s+(?:up\s+)?(?:the\s+|this\s+|an\s+|a\s+|my\s+)?(.+?)(?:\s+(?:for\s+me|please|app|application|program))?[.?!]?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:(?:hey|hi|hello|ok|okay)[,\s]+)?(?:please\s+)?(?:open|launch|start|run|bring\s+up|fire\s+up)\s+(?:up\s+)?(?:the\s+|this\s+|an\s+|a\s+|my\s+)?(.+?)(?:\s+(?:for\s+me|please|app|application|program))?[.?!]?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:(?:hey|hi|hello)[,\s]+)?i\s+(?:want|need|would\s+like)\s+(?:you\s+to\s+)?(?:to\s+)?(?:open|launch|start|run)\s+(?:the\s+|this\s+|an\s+|a\s+|my\s+)?(.+?)(?:\s+(?:for\s+me|please|app|application|program))?[.?!]?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:open|launch|start|run|bring\s+up)\s+(?:the\s+|this\s+|an\s+|a\s+|my\s+)?([a-zA-Z0-9_\-\.\s]+?)(?:\s+(?:for\s+me|please|app|application|program)|\s*$|[.?!])",
        re.IGNORECASE,
    ),
]

# Regex patterns for closing applications
CLOSE_PATTERNS = [
    re.compile(
        r"^(?:(?:hey|hi|hello|ok|okay)[,\s]+)?(?:can|could|would|will)\s+you\s+(?:please\s+)?(?:close|quit|shut\s+down|kill|stop|exit)\s+(?:the\s+|this\s+|an\s+|a\s+|my\s+)?(.+?)(?:\s+(?:for\s+me|please|app|application|program))?[.?!]?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:(?:hey|hi|hello|ok|okay)[,\s]+)?(?:please\s+)?(?:close|quit|shut\s+down|kill|stop|exit)\s+(?:up\s+)?(?:the\s+|this\s+|an\s+|a\s+|my\s+)?(.+?)(?:\s+(?:for\s+me|please|app|application|program))?[.?!]?$",
        re.IGNORECASE,
    ),
]


def extract_app_target(text: str) -> str | None:
    """Extract candidate application name from natural spoken sentences."""
    raw = text.strip()
    for pat in OPEN_PATTERNS:
        m = pat.match(raw) if pat != OPEN_PATTERNS[-1] else pat.search(raw)
        if m:
            target = m.group(1).strip()
            # Clean leading noise words
            target = re.sub(r"^(?:the|this|an|a|my)\s+", "", target, flags=re.IGNORECASE).strip()
            # Clean trailing noise phrases
            target = re.sub(r"\s+(?:for\s+me|please|now|right\s+now|app|application|program)[.?!]?$", "", target, flags=re.IGNORECASE).strip()
            target = target.strip(".?! ,:;")
            if target and len(target) > 1:
                return target
    return None


def extract_close_target(text: str) -> str | None:
    """Extract candidate application name to close."""
    raw = text.strip()
    for pat in CLOSE_PATTERNS:
        m = pat.match(raw)
        if m:
            target = m.group(1).strip()
            target = re.sub(r"^(?:the|this|an|a|my)\s+", "", target, flags=re.IGNORECASE).strip()
            target = re.sub(r"\s+(?:for\s+me|please|now|right\s+now|app|application|program)[.?!]?$", "", target, flags=re.IGNORECASE).strip()
            target = target.strip(".?! ,:;")
            if target and len(target) > 1:
                return target
    return None


class DesktopController:
    """Parse and execute Windows actions and dynamically launch any installed app."""

    def __init__(self):
        self.app_registry = WindowsAppRegistry()

    def parse(self, spoken_text: str) -> DesktopAction | None:
        raw = spoken_text.strip()
        command = raw.lower()
        if not raw:
            return None

        # Screenshots
        if command in {"take a screenshot", "take screenshot", "screenshot"}:
            return DesktopAction("screenshot")

        # System clock / alarms
        if command in {"set alarm", "open alarm", "open alarms", "alarms", "alarm", "clock"}:
            return DesktopAction("open_app", "alarm")

        # Web Searches
        for prefix in ("search for ", "google ", "look up "):
            if command.startswith(prefix) and raw[len(prefix):].strip():
                return DesktopAction("search", raw[len(prefix):].strip())

        # Direct Websites
        for prefix in ("open website ", "go to ", "visit "):
            if command.startswith(prefix) and raw[len(prefix):].strip():
                return DesktopAction("website", raw[len(prefix):].strip())

        # Folder Navigation
        for prefix in ("open folder ", "open my "):
            if command.startswith(prefix):
                folder = command[len(prefix):].strip()
                if folder in FOLDERS:
                    return DesktopAction("folder", folder)

        # Dynamic Natural Language Application Opening
        app_target = extract_app_target(raw)
        if app_target:
            clean_target = app_target.lower()
            # 1. Attempt dynamic resolution against all installed applications first
            resolved = self.app_registry.resolve(app_target)
            if resolved:
                return DesktopAction("open_app", app_target, argument_data=resolved)
            # 2. If target is a known website alias (e.g. youtube, netflix, google)
            if clean_target in WEBSITES:
                return DesktopAction("website", WEBSITES[clean_target])
            # 3. If target has a website domain format (e.g. github.com, reddit.com)
            if "." in clean_target and " " not in clean_target:
                return DesktopAction("website", clean_target)
            # 4. Fallback to report not found or try system path
            return DesktopAction("open_app", app_target)

        # Closing Applications
        if command in {"close active window", "close this window"}:
            return DesktopAction("close_active", needs_confirmation=True)

        close_target = extract_close_target(raw)
        if close_target:
            return DesktopAction("close_app", close_target, needs_confirmation=True)

        # System Power Actions
        if command in {"lock computer", "lock my computer", "lock pc"}:
            return DesktopAction("lock", needs_confirmation=True)
        if command in {"shut down computer", "shutdown computer", "turn off computer"}:
            return DesktopAction("shutdown", needs_confirmation=True)
        if command in {"restart computer", "restart pc"}:
            return DesktopAction("restart", needs_confirmation=True)
        if command in {"cancel shutdown", "abort shutdown"}:
            return DesktopAction("abort_shutdown")

        # Volume Controls
        if command in {"mute", "mute volume", "unmute", "unmute volume"}:
            return DesktopAction("mute")
        if command in {"volume up", "increase volume", "louder"}:
            return DesktopAction("volume_up")
        if command in {"volume down", "decrease volume", "quieter"}:
            return DesktopAction("volume_down")

        # Typing & Scrolling
        if command.startswith("type ") and raw[5:].strip():
            return DesktopAction("type", raw[5:].strip())
        if command.startswith("scroll down"):
            return DesktopAction("scroll", "down")
        if command.startswith("scroll up"):
            return DesktopAction("scroll", "up")
        match = re.fullmatch(r"click\s+(\d{1,5})\s*[, ]\s*(\d{1,5})", command)
        if match:
            return DesktopAction("click", f"{match.group(1)},{match.group(2)}")

        # Keystrokes & Hotkeys
        if command.startswith("press "):
            key = command[6:].strip()
            if key in VK:
                return DesktopAction("key", key)
        if command in HOTKEYS:
            return DesktopAction("hotkey", command)

        return None

    @staticmethod
    def is_confirmation(spoken_text: str) -> bool:
        return spoken_text.strip().lower() in {
            "confirm", "yes", "yes confirm", "confirm it", "do it", "sure", "yep",
        }

    @staticmethod
    def is_cancellation(spoken_text: str) -> bool:
        return spoken_text.strip().lower() in {"cancel", "never mind", "no", "stop", "abort"}

    def execute(self, action: DesktopAction) -> str:
        try:
            method = getattr(self, f"_execute_{action.name}")
            if action.argument_data:
                return method(action.argument, action.argument_data)
            return method(action.argument)
        except Exception as error:
            print(f"Desktop action error ({action.name}): {error}")
            return "I couldn't complete that desktop action."

    def _execute_open_app(self, app_query: str, resolved_data: tuple[str, str] | None = None) -> str:
        resolved = resolved_data or self.app_registry.resolve(app_query)
        if not resolved:
            clean_query = app_query.strip().lower()
            if clean_query in WEBSITES:
                return self._execute_website(WEBSITES[clean_query])
            if shutil.which(clean_query):
                try:
                    subprocess.Popen([clean_query], shell=False)
                    return f"I've opened {app_query}."
                except Exception:
                    pass
            return f"I couldn't find {app_query} installed on this computer."

        display_name, target = resolved
        try:
            # URI protocol scheme (e.g. ms-settings:, ms-clock:)
            if target.startswith("ms-") or "://" in target:
                webbrowser.open(target)
                return f"I've opened {display_name}."

            # Direct file path (.lnk shortcut, .exe, etc.)
            if os.path.isabs(target) and os.path.exists(target):
                os.startfile(target)
                return f"I've opened {display_name}."

            # Command in PATH or standard alias
            if shutil.which(target):
                subprocess.Popen([target], shell=True)
                return f"I've opened {display_name}."

            # Fallback to standard startfile
            os.startfile(target)
            return f"I've opened {display_name}."
        except Exception as error:
            print(f"Error launching {display_name} ({target}): {error}")
            try:
                subprocess.Popen(f'start "" "{target}"', shell=True)
                return f"I've opened {display_name}."
            except Exception as e2:
                print(f"Shell launch error: {e2}")
                return f"I tried to open {display_name}, but encountered an error."

    def _execute_close_app(self, app_query: str) -> str:
        proc_name = self.app_registry.get_process_name(app_query)
        if not proc_name:
            proc_name = f"{app_query.strip()}.exe"

        result = subprocess.run(
            ["taskkill", "/IM", proc_name, "/F"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            return f"I've closed {app_query}."
        return f"{app_query} does not appear to be running."

    def _execute_folder(self, folder: str) -> str:
        path = FOLDERS[folder]()
        if not path.exists():
            return f"I couldn't find your {folder} folder."
        subprocess.Popen(["explorer.exe", str(path)], shell=False)
        return f"I've opened your {folder} folder."

    def _execute_search(self, query: str) -> str:
        webbrowser.open(f"https://www.google.com/search?q={quote_plus(query)}")
        return f"Searching the web for {query}."

    def _execute_website(self, target: str) -> str:
        url = target.strip()
        if " " in url or "." not in url:
            webbrowser.open(f"https://www.google.com/search?q={quote_plus(url)}")
            return f"Searching the web for {target}."
        if not url.startswith(("https://", "http://")):
            url = f"https://{url}"
        webbrowser.open(url)
        return f"Opening {target}."

    def _execute_screenshot(self, _: str) -> str:
        destination = Path.home() / "Pictures" / "Jarvis Screenshots"
        destination.mkdir(parents=True, exist_ok=True)
        filename = destination / f"jarvis-{datetime.now():%Y%m%d-%H%M%S}.png"
        ImageGrab.grab().save(filename)
        return f"Screenshot saved as {filename.name} in your Pictures folder."

    def _execute_key(self, key: str) -> str:
        self._tap(VK[key])
        return f"Pressed {key}."

    def _execute_hotkey(self, name: str) -> str:
        self._hotkey(*HOTKEYS[name])
        return f"Done: {name}."

    def _execute_type(self, text: str) -> str:
        self._copy_unicode_to_clipboard(text)
        self._hotkey(0x11, ord("V"))
        return "Typed that into the active window."

    def _execute_scroll(self, direction: str) -> str:
        ctypes.windll.user32.mouse_event(0x0800, 0, 0, 720 if direction == "up" else -720, 0)
        return f"Scrolled {direction}."

    def _execute_click(self, position: str) -> str:
        x, y = (int(value) for value in position.split(","))
        width = ctypes.windll.user32.GetSystemMetrics(0)
        height = ctypes.windll.user32.GetSystemMetrics(1)
        if not (0 <= x < width and 0 <= y < height):
            return "Those coordinates are outside your current screen."
        ctypes.windll.user32.SetCursorPos(x, y)
        ctypes.windll.user32.mouse_event(0x0002, 0, 0, 0, 0)
        ctypes.windll.user32.mouse_event(0x0004, 0, 0, 0, 0)
        return f"Clicked at {x}, {y}."

    def _execute_mute(self, _: str) -> str:
        self._tap(0xAD)
        return "Toggled mute."

    def _execute_volume_up(self, _: str) -> str:
        for _ in range(3):
            self._tap(0xAF)
        return "Turned the volume up."

    def _execute_volume_down(self, _: str) -> str:
        for _ in range(3):
            self._tap(0xAE)
        return "Turned the volume down."

    def _execute_close_active(self, _: str) -> str:
        self._hotkey(0x12, 0x73)
        return "I've closed the active window."

    def _execute_lock(self, _: str) -> str:
        ctypes.windll.user32.LockWorkStation()
        return "I've locked your computer."

    def _execute_shutdown(self, _: str) -> str:
        subprocess.Popen(["shutdown.exe", "/s", "/t", "30"], shell=False)
        return "Shutdown is scheduled in 30 seconds. Say cancel shutdown to stop it."

    def _execute_restart(self, _: str) -> str:
        subprocess.Popen(["shutdown.exe", "/r", "/t", "30"], shell=False)
        return "Restart is scheduled in 30 seconds. Say cancel shutdown to stop it."

    def _execute_abort_shutdown(self, _: str) -> str:
        result = subprocess.run(["shutdown.exe", "/a"], capture_output=True, check=False)
        return "Shutdown cancelled." if result.returncode == 0 else "There was no shutdown to cancel."

    @staticmethod
    def _tap(key: int) -> None:
        user32 = ctypes.windll.user32
        user32.keybd_event(key, 0, 0, 0)
        user32.keybd_event(key, 0, 0x0002, 0)

    @classmethod
    def _hotkey(cls, modifier: int, key: int) -> None:
        user32 = ctypes.windll.user32
        user32.keybd_event(modifier, 0, 0, 0)
        user32.keybd_event(key, 0, 0, 0)
        user32.keybd_event(key, 0, 0x0002, 0)
        user32.keybd_event(modifier, 0, 0x0002, 0)

    @staticmethod
    def _copy_unicode_to_clipboard(text: str) -> None:
        data = (text + "\0").encode("utf-16-le")
        kernel32 = ctypes.windll.kernel32
        user32 = ctypes.windll.user32
        kernel32.GlobalAlloc.restype = ctypes.c_void_p
        kernel32.GlobalLock.restype = ctypes.c_void_p
        handle = kernel32.GlobalAlloc(0x0042, len(data))
        if not handle:
            raise OSError("Could not allocate clipboard memory")
        pointer = kernel32.GlobalLock(handle)
        ctypes.memmove(pointer, data, len(data))
        kernel32.GlobalUnlock(handle)
        if not user32.OpenClipboard(None):
            kernel32.GlobalFree(handle)
            raise OSError("Could not open clipboard")
        try:
            user32.EmptyClipboard()
            if not user32.SetClipboardData(13, handle):  # CF_UNICODETEXT
                kernel32.GlobalFree(handle)
                raise OSError("Could not set clipboard text")
        finally:
            user32.CloseClipboard()
