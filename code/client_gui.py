"""Tkinter GUI client (Paper 1: GUI with live status; Paper 2: clickable 3x3 board).

Run:  python client_gui.py

Threading model
  * A background RECEIVER thread blocks on recv() and puts each message into a queue.
  * The Tk main thread polls that queue every 50 ms and updates the screen.
    (Tkinter is not thread-safe, so only the main thread touches widgets.)
"""
import queue
import socket
import threading
import time
import tkinter as tk
from tkinter import ttk

from protocol import DEFAULT_PORT, Connection, client_tls_context

BG, FG, ACCENT, WIN, MUTED = "#1e1f26", "#f2f2f2", "#4f8cff", "#2fbf71", "#8a8d99"
X_COLOR, O_COLOR = "#ff6b6b", "#4fc3f7"
PING_EVERY_MS = 2000


class NetClient:
    def __init__(self, host, port, use_tls, inbox):
        sock = socket.create_connection((host, port), timeout=5)
        sock.settimeout(None)
        if use_tls:
            sock = client_tls_context().wrap_socket(sock, server_hostname=host)
        self.conn = Connection(sock)
        self.inbox = inbox
        self.alive = True
        threading.Thread(target=self._receiver, daemon=True).start()

    def _receiver(self):
        try:
            while True:
                self.inbox.put(self.conn.recv())
        except (ConnectionError, OSError):
            pass
        self.alive = False
        self.inbox.put({"type": "_DISCONNECTED"})

    def send(self, msg_type, **data):
        if not self.alive:
            return
        try:
            self.conn.send(msg_type, **data)
        except OSError:
            self.alive = False
            self.inbox.put({"type": "_DISCONNECTED"})

    def close(self):
        self.send("QUIT")
        self.conn.close()


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Networked Tic-Tac-Toe")
        self.configure(bg=BG)
        self.resizable(False, False)
        self.inbox = queue.Queue()
        self.net = None
        self.my_turn = False
        self.symbol = None
        self.deadline = None
        self.rtts = []
        self._style()
        self._build_login()
        self._build_game()
        self.login_frame.pack(padx=24, pady=24)
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(50, self.poll)

    # ------------------------------------------------------------------ UI
    def _style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=BG, foreground=FG, fieldbackground="#2a2c36", font=("Segoe UI", 10))
        s.configure("TButton", background="#2a2c36", foreground=FG, padding=6)
        s.map("TButton", background=[("active", ACCENT)])
        s.configure("TRadiobutton", background=BG, foreground=FG)
        s.configure("TCheckbutton", background=BG, foreground=FG)
        s.configure("Title.TLabel", font=("Segoe UI", 18, "bold"))
        s.configure("Status.TLabel", font=("Segoe UI", 13, "bold"))
        s.configure("Muted.TLabel", foreground=MUTED)

    def _build_login(self):
        f = self.login_frame = ttk.Frame(self)
        ttk.Label(f, text="Tic-Tac-Toe over LAN", style="Title.TLabel").grid(row=0, column=0, columnspan=2, pady=(0, 12))
        self.v_host, self.v_port = tk.StringVar(value="127.0.0.1"), tk.StringVar(value=str(DEFAULT_PORT))
        self.v_name, self.v_code = tk.StringVar(), tk.StringVar()
        self.v_mode, self.v_diff, self.v_tls = tk.StringVar(value="pvp"), tk.StringVar(value="hard"), tk.BooleanVar()
        for r, (label, var) in enumerate([("Server IP", self.v_host), ("Port", self.v_port),
                                          ("Your name", self.v_name), ("Session passcode", self.v_code)], 1):
            ttk.Label(f, text=label).grid(row=r, column=0, sticky="w", pady=3)
            ttk.Entry(f, textvariable=var, width=24, show="•" if "passcode" in label else "").grid(row=r, column=1, pady=3)
        ttk.Label(f, text="Opponent").grid(row=5, column=0, sticky="w", pady=(10, 3))
        modes = ttk.Frame(f)
        modes.grid(row=5, column=1, sticky="w", pady=(10, 3))
        ttk.Radiobutton(modes, text="Human (LAN)", variable=self.v_mode, value="pvp").pack(side="left")
        ttk.Radiobutton(modes, text="AI", variable=self.v_mode, value="ai").pack(side="left", padx=6)
        ttk.Label(f, text="AI model").grid(row=6, column=0, sticky="w")
        ttk.Combobox(f, textvariable=self.v_diff, values=["easy", "medium", "hard", "qlearn"], state="readonly",
                     width=21).grid(row=6, column=1, pady=3)
        ttk.Checkbutton(f, text="Use TLS encryption (needs cert.pem)", variable=self.v_tls).grid(
            row=7, column=0, columnspan=2, sticky="w", pady=6)
        ttk.Button(f, text="Connect", command=self.connect).grid(row=8, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        self.login_msg = ttk.Label(f, text="", foreground=X_COLOR, wraplength=300)
        self.login_msg.grid(row=9, column=0, columnspan=2, pady=(8, 0))

    def _build_game(self):
        f = self.game_frame = ttk.Frame(self)
        top = ttk.Frame(f)
        top.grid(row=0, column=0, columnspan=2, sticky="ew")
        self.dot = tk.Label(top, text="●", fg=WIN, bg=BG, font=("Segoe UI", 12))
        self.dot.pack(side="left")
        self.conn_lbl = ttk.Label(top, text="Connected", style="Muted.TLabel")
        self.conn_lbl.pack(side="left", padx=(2, 12))
        self.rtt_lbl = ttk.Label(top, text="RTT: -", style="Muted.TLabel")
        self.rtt_lbl.pack(side="left")
        self.timer_lbl = ttk.Label(top, text="", style="Muted.TLabel")
        self.timer_lbl.pack(side="right")

        self.status = ttk.Label(f, text="", style="Status.TLabel")
        self.status.grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 8))

        board = tk.Frame(f, bg=BG)
        board.grid(row=2, column=0, sticky="n")
        self.cells = []
        for i in range(9):
            b = tk.Button(board, text="", width=4, height=2, font=("Segoe UI", 26, "bold"),
                          bg="#2a2c36", fg=FG, activebackground="#343744", relief="flat",
                          command=lambda i=i: self.click(i))
            b.grid(row=i // 3, column=i % 3, padx=3, pady=3)
            self.cells.append(b)

        self.score_lbl = ttk.Label(f, text="", font=("Segoe UI", 11))
        self.score_lbl.grid(row=3, column=0, pady=(8, 4))
        btns = ttk.Frame(f)
        btns.grid(row=4, column=0)
        self.rematch_btn = ttk.Button(btns, text="Rematch", command=self.rematch, state="disabled")
        self.rematch_btn.pack(side="left", padx=3)
        ttk.Button(btns, text="New opponent", command=self.new_opponent).pack(side="left", padx=3)

        chat = ttk.Frame(f)
        chat.grid(row=2, column=1, rowspan=3, sticky="ns", padx=(16, 0))
        ttk.Label(chat, text="Chat & events", style="Muted.TLabel").pack(anchor="w")
        self.chat_box = tk.Text(chat, width=34, height=17, bg="#2a2c36", fg=FG, relief="flat",
                                wrap="word", state="disabled", font=("Segoe UI", 9))
        self.chat_box.pack(pady=4)
        self.chat_box.tag_config("sys", foreground=MUTED)
        self.chat_box.tag_config("me", foreground=O_COLOR)
        self.chat_entry = ttk.Entry(chat)
        self.chat_entry.pack(fill="x")
        self.chat_entry.bind("<Return>", lambda e: self.send_chat())

    # ------------------------------------------------------------- actions
    def connect(self):
        if self.net and self.net.alive:              # retry login on the same connection
            return self.net.send("LOGIN", name=self.v_name.get().strip(), passcode=self.v_code.get().strip())
        try:
            self.net = NetClient(self.v_host.get().strip(), int(self.v_port.get()), self.v_tls.get(), self.inbox)
        except FileNotFoundError:
            return self.login_msg.config(text="cert.pem not found - copy it from the server")
        except (OSError, ValueError) as e:
            return self.login_msg.config(text=f"Could not connect: {e}")
        self.login_msg.config(text="Connected, logging in...", foreground=MUTED)
        self.net.send("LOGIN", name=self.v_name.get().strip(), passcode=self.v_code.get().strip())

    def click(self, i):
        if self.my_turn and self.cells[i]["text"] == "":
            self.my_turn = False                     # server confirms with BOARD
            self.net.send("MOVE", cell=i)

    def send_chat(self):
        text = self.chat_entry.get().strip()
        if text and self.net:
            self.net.send("CHAT", text=text)
            self.chat_entry.delete(0, "end")

    def rematch(self):
        self.net.send("REMATCH")
        self.rematch_btn.config(state="disabled")

    def new_opponent(self):
        self.net.send("LEAVE_ROOM")
        self.after(100, lambda: self.net.send("FIND_MATCH", mode=self.v_mode.get(), difficulty=self.v_diff.get()))
        self.reset_board()
        self.set_status("Looking for a new opponent...")

    def ping(self):
        if self.net and self.net.alive:
            self.net.send("PING", t=time.perf_counter())
            self.after(PING_EVERY_MS, self.ping)

    def on_close(self):
        if self.net:
            self.net.close()
        self.destroy()

    # ------------------------------------------------------------- helpers
    def log(self, text, tag="sys"):
        self.chat_box.config(state="normal")
        self.chat_box.insert("end", text + "\n", tag)
        self.chat_box.see("end")
        self.chat_box.config(state="disabled")

    def set_status(self, text, color=FG):
        self.status.config(text=text, foreground=color)

    def reset_board(self):
        for b in self.cells:
            b.config(text="", bg="#2a2c36")
        self.timer_lbl.config(text="")
        self.deadline = None

    def show_scores(self, s):
        self.score_lbl.config(text=f"You {s['you']}  –  {s['opponent']} Opponent   ·   Draws {s['draws']}")

    def tick(self):
        if self.deadline and self.my_turn:
            left = max(0, int(self.deadline - time.time()))
            self.timer_lbl.config(text=f"⏱ {left}s left")
            self.after(500, self.tick)
        else:
            self.timer_lbl.config(text="")

    # ------------------------------------------------- incoming messages
    def poll(self):
        try:
            while True:
                self.handle(self.inbox.get_nowait())
        except queue.Empty:
            pass
        self.after(50, self.poll)

    def handle(self, m):
        t = m.get("type")
        if t == "AUTH_FAIL":
            self.login_msg.config(text=f"{m['reason']} ({m.get('attempts_left', 0)} attempts left)", foreground=X_COLOR)
        elif t == "AUTH_OK":
            self.login_frame.pack_forget()
            self.game_frame.pack(padx=20, pady=16)
            self.title(f"Tic-Tac-Toe — {m['name']}" + ("  🔒 TLS" if self.v_tls.get() else ""))
            self.net.send("FIND_MATCH", mode=self.v_mode.get(), difficulty=self.v_diff.get())
            self.set_status("Finding a match...")
            self.ping()
        elif t == "WAITING_FOR_OPPONENT":
            self.set_status(m["msg"], MUTED)
        elif t == "GAME_START":
            self.symbol = m["symbol"]
            self.reset_board()
            self.rematch_btn.config(state="disabled")
            self.show_scores(m["scores"])
            self.log(f"— Game {m['game_no']} vs {m['opponent']}. You are {self.symbol}. X moves first. —")
        elif t == "BOARD":
            for i, v in enumerate(m["board"]):
                self.cells[i].config(text=v.strip(), fg=X_COLOR if v == "X" else O_COLOR)
        elif t == "YOUR_TURN":
            self.my_turn = True
            self.deadline = time.time() + m["timeout"]
            self.set_status(f"Your turn ({self.symbol})", WIN)
            self.tick()
        elif t == "WAIT":
            self.my_turn = False
            self.set_status(m["msg"], MUTED)
        elif t == "INVALID":
            self.log(f"Invalid: {m['reason']}")
            if m["reason"] == "That cell is taken":
                self.my_turn = True
        elif t == "GAME_OVER":
            self.my_turn = False
            self.deadline = None
            for i in m.get("line") or []:
                self.cells[i].config(bg=WIN, fg="#ffffff")
            if m["result"] == "draw":
                self.set_status("It's a draw!", ACCENT)
            elif m["winner"] == self.symbol:
                self.set_status("You win! 🎉", WIN)
            else:
                self.set_status("You lose.", X_COLOR)
            self.log(m["reason"])
            self.show_scores(m["scores"])
            self.rematch_btn.config(state="normal")
        elif t == "CHAT":
            self.log(f"{m['sender']}: {m['text']}", "me")
        elif t in ("INFO", "ANNOUNCE"):
            self.log(("📢 ADMIN: " if t == "ANNOUNCE" else "") + m["msg"])
        elif t == "OPPONENT_LEFT":
            self.my_turn = False
            self.rematch_btn.config(state="disabled")
            self.set_status("Opponent left — press New opponent", X_COLOR)
            self.log(m["msg"])
        elif t == "PONG":
            rtt = (time.perf_counter() - m["t"]) * 1000
            self.rtts = (self.rtts + [rtt])[-10:]
            self.rtt_lbl.config(text=f"RTT: {rtt:.1f} ms (avg {sum(self.rtts) / len(self.rtts):.1f})")
        elif t == "_DISCONNECTED":
            self.dot.config(fg=X_COLOR)
            self.conn_lbl.config(text="Disconnected")
            self.my_turn = False
            self.set_status("Connection to server lost", X_COLOR)
            if self.login_frame.winfo_ismapped():
                self.login_msg.config(text="Server closed the connection", foreground=X_COLOR)


if __name__ == "__main__":
    App().mainloop()
