"""Прозрачное окно с субтитрами поверх всех окон, «прозрачное» для мыши, плюс глобальные горячие клавиши."""
import ctypes
import queue
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
from ctypes import wintypes

user32 = ctypes.windll.user32

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
HWND_TOPMOST = -1
SWP_FLAGS = 0x0001 | 0x0002 | 0x0010  # NOSIZE | NOMOVE | NOACTIVATE

MOD_ALT, MOD_CONTROL, MOD_NOREPEAT = 0x1, 0x2, 0x4000
WM_HOTKEY = 0x0312
HOTKEYS = {
    "toggle": (ord("S"), "Ctrl+Alt+S — скрыть/показать"),
    "up": (0x26, "Ctrl+Alt+↑ — выше"),
    "down": (0x28, "Ctrl+Alt+↓ — ниже"),
    "bigger": (0xBB, "Ctrl+Alt+= — крупнее"),
    "smaller": (0xBD, "Ctrl+Alt+- — мельче"),
    "quit": (ord("Q"), "Ctrl+Alt+Q — выход"),
}


def _hotkey_thread(actions: queue.Queue, log):
    names = list(HOTKEYS)
    for i, name in enumerate(names, start=1):
        if not user32.RegisterHotKey(None, i, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, HOTKEYS[name][0]):
            log(f"Не удалось занять горячую клавишу: {HOTKEYS[name][1]}")
    msg = wintypes.MSG()
    while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
        if msg.message == WM_HOTKEY and 1 <= msg.wParam <= len(names):
            actions.put(names[msg.wParam - 1])


def _key_color(hex_color):
    """Цвет-«ключ» прозрачности: почти совпадает с обводкой, чтобы сглаженные края букв не давали цветной ореол."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    b = b + 1 if b < 255 else b - 1
    return f"#{r:02x}{g:02x}{b:02x}"


class Overlay:
    def __init__(self, cfg, on_quit, save_cfg, log=print):
        self.cfg = cfg
        self.on_quit = on_quit
        self.save_cfg = save_cfg
        self.log = log
        self.updates = queue.Queue()
        self.actions = queue.Queue()

        self.committed = ""
        self.partial = ""
        self.last_text_time = 0.0
        self.visible = True
        self._drawn = None

        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", cfg["window_alpha"])
        self.key = _key_color(cfg["outline_color"])
        self.root.config(bg=self.key)
        self.root.attributes("-transparentcolor", self.key)
        self.canvas = tk.Canvas(self.root, bg=self.key, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)

        self._apply_geometry()
        self.root.update_idletasks()
        self.hwnd = user32.GetParent(self.root.winfo_id())
        style = user32.GetWindowLongW(self.hwnd, GWL_EXSTYLE)
        user32.SetWindowLongW(self.hwnd, GWL_EXSTYLE,
                              style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE)

        threading.Thread(target=_hotkey_thread, args=(self.actions, log), daemon=True).start()
        self.root.after(50, self._tick)
        self.root.after(2000, self._keep_on_top)

    # --- вызывается из потока распознавания ----------------------------------

    def push(self, committed, partial, final):
        self.updates.put((committed, partial, final))

    # --- внутреннее -----------------------------------------------------------

    def _apply_geometry(self):
        c = self.cfg
        self.font = tkfont.Font(family=c["font_family"], size=c["font_size"],
                                weight="bold" if c["bold"] else "normal")
        self.line_h = self.font.metrics("linespace")
        self.pad = c["outline_width"] + 8
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        self.width = int(sw * c["width_percent"] / 100)
        self.height = self.line_h * c["max_lines"] + 2 * self.pad
        x = (sw - self.width) // 2
        y = c["margin"] if c["position"] == "top" else sh - c["margin"] - self.height
        self.root.geometry(f"{self.width}x{self.height}+{x}+{y}")
        self._drawn = None

    def _keep_on_top(self):
        # Полноэкранные плееры иногда перекрывают окно — периодически возвращаем его наверх.
        user32.SetWindowPos(self.hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_FLAGS)
        self.root.after(2000, self._keep_on_top)

    def _tick(self):
        while not self.updates.empty():
            committed, partial, final = self.updates.get_nowait()
            if committed:
                self.committed = (self.committed + " " + committed).strip()[-500:]
            self.partial = partial
            if committed or partial:
                self.last_text_time = time.monotonic()
        while not self.actions.empty():
            self._handle_action(self.actions.get_nowait())

        if (self.committed or self.partial) and time.monotonic() - self.last_text_time > self.cfg["hide_after_seconds"]:
            self.committed = self.partial = ""
        self._render()
        self.root.after(50, self._tick)

    def _handle_action(self, action):
        c = self.cfg
        if action == "quit":
            self.on_quit()
            self.root.destroy()
            return
        if action == "toggle":
            self.visible = not self.visible
            self.root.deiconify() if self.visible else self.root.withdraw()
            return
        step = 20 if c["position"] == "bottom" else -20
        if action == "up":
            c["margin"] = max(0, c["margin"] + step)
        elif action == "down":
            c["margin"] = max(0, c["margin"] - step)
        elif action == "bigger":
            c["font_size"] = min(96, c["font_size"] + 2)
        elif action == "smaller":
            c["font_size"] = max(10, c["font_size"] - 2)
        self._apply_geometry()
        self.save_cfg()

    def _wrap(self):
        words = [(w, False) for w in self.committed.split()] + [(w, True) for w in self.partial.split()]
        lines, cur, cur_w = [], [], 0
        space = self.font.measure(" ")
        for word, is_partial in words:
            ww = self.font.measure(word)
            if cur and cur_w + space + ww > self.width - 2 * self.pad:
                lines.append(cur)
                cur, cur_w = [], 0
            cur_w += (space if cur else 0) + ww
            cur.append((word, is_partial))
        if cur:
            lines.append(cur)
        return lines[-self.cfg["max_lines"]:]

    def _render(self):
        state = (self.committed, self.partial, self.cfg["font_size"])
        if state == self._drawn:
            return
        self._drawn = state
        c = self.cfg
        cv = self.canvas
        cv.delete("all")
        lines = self._wrap()
        ow = c["outline_width"]
        top = self.pad + (c["max_lines"] - len(lines)) * self.line_h  # прижимаем текст к низу
        for i, line in enumerate(lines):
            text = " ".join(w for w, _ in line)
            lw = self.font.measure(text)
            x0 = (self.width - lw) // 2
            y = top + i * self.line_h
            if c["background"] == "box":
                cv.create_rectangle(x0 - 10, y, x0 + lw + 10, y + self.line_h, fill=c["box_color"], width=0)
            elif ow > 0:
                for dx in range(-ow, ow + 1):
                    for dy in range(-ow, ow + 1):
                        if dx or dy:
                            cv.create_text(x0 + dx, y + dy, text=text, anchor="nw",
                                           font=self.font, fill=c["outline_color"])
            x = x0
            for word, is_partial in line:
                cv.create_text(x, y, text=word, anchor="nw", font=self.font,
                               fill=c["partial_color"] if is_partial else c["text_color"])
                x += self.font.measure(word + " ")

    def run(self):
        self.root.mainloop()
