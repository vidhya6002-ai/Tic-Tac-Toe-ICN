"""Multithreaded Tic-Tac-Toe game server.

Features (and which reference paper they come from)
  * One handler THREAD per client, many games at once ............ Paper 1 (3.5)
  * Dynamic, time-bound session passcode for players ............. Paper 1 (3.1)
  * Static admin password + admin console (stats, broadcast) ..... Paper 1 (2.3, 3.1)
  * In-memory sessions only, no database ......................... Paper 1 (2.3)
  * Chat between players ......................................... Paper 1 (3.3)
  * Inactive-player turn timeout + idle socket timeout ........... Paper 1 (Future scope)
  * Optional TLS encryption (--tls) .............................. Paper 1 (Future scope)
  * 8-line win check, toggle turns, new game / rematch ........... Paper 2
  * AI opponent models: easy / medium / hard (minimax) ........... Our addition (Paper 2 related work)
  * Q-learning AI opponent (reinforcement learning) ............... Our addition (model 1)
  * ML intrusion detection on every connection (ids.py) ........... Our addition (model 2)

Run:
    python server.py                       # port 5555, plain TCP
    python server.py --port 6000 --tls     # TLS (run gen_cert.py first)
    python server.py --ids-block           # IDS kicks and bans attackers (default: alert only)
"""
import argparse
import collections
import csv
import ipaddress
import itertools
import os
import logging
import secrets
import socket
import ssl
import threading
import time

from game_logic import AI_MODELS, available, check_winner, empty_board, is_full
from ids import FEATURES, MODEL_PATH, SCORE_EVERY, ConnStats, IDSModel, IPTracker
from protocol import DEFAULT_PORT, Connection, server_tls_context

log = logging.getLogger("server")


# ======================================================================= players
class Player:
    is_ai = False

    def __init__(self, conn, addr):
        self.conn, self.addr = conn, addr
        self.name = f"{addr[0]}:{addr[1]}"
        self.symbol = None
        self.room = None
        self.stats = None          # ConnStats for the IDS
        self.is_admin = False
        self.alerted = False

    def send(self, msg_type, **data):
        if msg_type == "INVALID" and self.stats:
            self.stats.invalid += 1                   # the IDS counts rejected messages
        try:
            self.conn.send(msg_type, **data)
        except OSError:
            pass                                  # handler thread will notice the dead socket


class AIPlayer:
    is_ai = True

    def __init__(self, difficulty):
        self.difficulty = difficulty
        self.name = f"AI ({difficulty})"
        self.symbol = None
        self.room = None

    def send(self, msg_type, **data):
        pass                                      # the AI lives inside the server


# ===================================================================== passcode
class PasscodeManager:
    """Generates a fresh 6-digit player passcode every `lifetime` seconds (Paper 1, 3.1)."""

    def __init__(self, lifetime):
        self.lifetime = lifetime
        self._lock = threading.Lock()
        self._rotate()

    def _rotate(self):
        self.code = f"{secrets.randbelow(10 ** 6):06d}"
        self.expires_at = time.time() + self.lifetime
        log.info("NEW SESSION PASSCODE: %s  (valid %ds) - share it with players", self.code, self.lifetime)

    def current(self):
        with self._lock:
            if time.time() >= self.expires_at:
                self._rotate()
            return self.code

    def check(self, code):
        return secrets.compare_digest(str(code), self.current())

    def run_rotation_loop(self):
        while True:
            time.sleep(max(1, self.expires_at - time.time()))
            self.current()                        # triggers rotation + log when expired


# ==================================================================== game room
class GameRoom:
    _ids = itertools.count(1)

    def __init__(self, server, p1, p2, turn_timeout):
        self.id = next(self._ids)
        self.server = server
        self.players = [p1, p2]
        self.turn_timeout = turn_timeout
        self.lock = threading.RLock()
        self.wins = [0, 0]
        self.draws = 0
        self.game_no = 0
        self.closed = False
        self.timer = None
        self.rematch_votes = set()
        for p in self.players:
            p.room = self
        log.info("[room %d] created: %s vs %s", self.id, p1.name, p2.name)

    def start(self):
        with self.lock:
            self._start_game()

    # ---------- helpers
    def _humans(self):
        return [p for p in self.players if not p.is_ai]

    def _opponent(self, player):
        return self.players[1] if player is self.players[0] else self.players[0]

    def _broadcast(self, msg_type, **data):
        for p in self.players:
            p.send(msg_type, **data)

    def _scores_for(self, player):
        i = self.players.index(player)
        return {"you": self.wins[i], "opponent": self.wins[1 - i], "draws": self.draws}

    def _current(self):
        return next(p for p in self.players if p.symbol == self.turn)

    def _cancel_timer(self):
        if self.timer:
            self.timer.cancel()
            self.timer = None

    # ---------- game flow
    def _start_game(self):
        # Alternate who plays X (X always moves first) so the start is fair over many games.
        x_index = self.game_no % 2
        self.players[x_index].symbol, self.players[1 - x_index].symbol = "X", "O"
        self.board = empty_board()
        self.turn = "X"
        self.move_no = 0
        self.game_over = False
        self.rematch_votes.clear()
        for p in self.players:
            p.send("GAME_START", symbol=p.symbol, opponent=self._opponent(p).name,
                   room=self.id, game_no=self.game_no + 1, scores=self._scores_for(p))
        self._broadcast("BOARD", board=self.board, last_move=None)
        self._next_turn()

    def _next_turn(self):
        current = self._current()
        waiting = self._opponent(current)
        if current.is_ai:
            waiting.send("WAIT", msg=f"{current.name} is thinking...")
            t = threading.Timer(0.6, self._ai_move, args=(self.game_no, self.move_no))
            t.daemon = True
            t.start()
            return
        current.send("YOUR_TURN", symbol=current.symbol, timeout=self.turn_timeout)
        waiting.send("WAIT", msg=f"Waiting for {current.name} ({current.symbol})...")
        self._cancel_timer()
        self.timer = threading.Timer(self.turn_timeout, self._on_timeout,
                                     args=(self.game_no, self.move_no))
        self.timer.daemon = True
        self.timer.start()

    def _apply_move(self, player, cell):
        self._cancel_timer()
        self.board[cell] = player.symbol
        self.move_no += 1
        log.info("[room %d] %s (%s) -> cell %d", self.id, player.name, player.symbol, cell)
        self._broadcast("BOARD", board=self.board, last_move=cell)

        winner, line = check_winner(self.board)
        if winner:
            self._end_game("win", winner, line=line, reason=f"{player.name} got three in a row")
        elif is_full(self.board):
            self._end_game("draw", None, reason="Board full")
        else:
            self.turn = "O" if self.turn == "X" else "X"
            self._next_turn()

    def _end_game(self, result, winner_symbol, line=None, reason=""):
        self._cancel_timer()
        self.game_over = True
        if winner_symbol:
            idx = 0 if self.players[0].symbol == winner_symbol else 1
            self.wins[idx] += 1
        else:
            self.draws += 1
        self.server.record_result(result)
        log.info("[room %d] game over: %s %s (%s)", self.id, result, winner_symbol or "", reason)
        for p in self.players:
            p.send("GAME_OVER", result=result, winner=winner_symbol, line=line,
                   reason=reason, scores=self._scores_for(p))

    # ---------- events from handler threads / timers
    def handle_move(self, player, cell):
        with self.lock:
            if self.closed or self.game_over:
                return player.send("INVALID", reason="The game is over")
            if player.symbol != self.turn:
                return player.send("INVALID", reason="Not your turn")
            if not isinstance(cell, int) or cell not in range(9):       # never trust the client
                return player.send("INVALID", reason="Cell must be 0-8")
            if self.board[cell] != " ":
                return player.send("INVALID", reason="That cell is taken")
            self._apply_move(player, cell)

    def _ai_move(self, game_no, move_no):
        with self.lock:
            if self.closed or self.game_over or (game_no, move_no) != (self.game_no, self.move_no):
                return
            ai = self._current()
            cell = AI_MODELS[ai.difficulty](self.board[:], ai.symbol)
            assert cell in available(self.board)
            self._apply_move(ai, cell)

    def _on_timeout(self, game_no, move_no):
        with self.lock:
            if self.closed or self.game_over or (game_no, move_no) != (self.game_no, self.move_no):
                return                                    # stale timer: a move was made in time
            slow = self._current()
            self._end_game("timeout", self._opponent(slow).symbol,
                           reason=f"{slow.name} did not move within {self.turn_timeout}s")

    def handle_chat(self, player, text):
        text = str(text).strip()[:200]
        if text:
            with self.lock:
                self._broadcast("CHAT", sender=player.name, text=text)

    def handle_rematch(self, player):
        with self.lock:
            if self.closed or not self.game_over:
                return
            self.rematch_votes.add(player)
            if all(p in self.rematch_votes for p in self._humans()):
                self.game_no += 1
                self._start_game()
            else:
                self._opponent(player).send("INFO", msg=f"{player.name} wants a rematch - press Rematch")
                player.send("INFO", msg="Rematch requested, waiting for opponent...")

    def leave(self, player, reason):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self._cancel_timer()
            for p in self.players:
                p.room = None
            opp = self._opponent(player)
            opp.send("OPPONENT_LEFT", msg=f"{player.name} {reason}")
            log.info("[room %d] closed: %s %s", self.id, player.name, reason)
        self.server.remove_room(self)

    def summary(self):
        return {"id": self.id, "players": [p.name for p in self.players],
                "wins": self.wins, "draws": self.draws, "game_no": self.game_no + 1}


# ======================================================================== server
class GameServer:
    def __init__(self, args):
        self.args = args
        self.passcodes = PasscodeManager(args.passcode_lifetime)
        self.tls_ctx = server_tls_context() if args.tls else None
        self.lock = threading.Lock()       # guards online / waiting / rooms / stats
        self.online = {}                   # Player -> True
        self.waiting = None                # player waiting for a human opponent
        self.rooms = set()
        self.stats = {"games_played": 0, "wins": 0, "draws": 0, "timeouts": 0, "total_connections": 0}
        # ---- intrusion detection
        self.ids = None
        if not args.no_ids:
            if os.path.exists(MODEL_PATH):
                try:
                    self.ids = IDSModel.load()
                except Exception as e:      # e.g. saved with a different scikit-learn version
                    log.warning("could not load ids_model.joblib (%s) - run: python train_ids.py ; IDS is OFF", e)
            else:
                log.warning("ids_model.joblib not found - run train_ids.py; IDS is OFF")
        self.ids_lock = threading.Lock()
        self.ip_tracker = IPTracker()
        self.alerts = collections.deque(maxlen=50)
        self.banned = {}                   # ip -> unban time
        self._csv_lock = threading.Lock()

    # ---------- bookkeeping (never call these while holding a room lock AND then lock a room)
    def record_result(self, result):
        with self.lock:
            self.stats["games_played"] += 1
            key = {"win": "wins", "draw": "draws", "timeout": "timeouts"}[result]
            self.stats[key] += 1

    def remove_room(self, room):
        with self.lock:
            self.rooms.discard(room)

    def find_match(self, player, mode, difficulty):
        if player.room:
            return player.send("INFO", msg="You are already in a game")
        if mode == "ai":
            difficulty = difficulty if difficulty in AI_MODELS else "hard"
            room = GameRoom(self, player, AIPlayer(difficulty), self.args.turn_timeout)
        else:
            with self.lock:
                opp = self.waiting if self.waiting is not player and self.waiting in self.online else None
                if opp is None:
                    self.waiting = player
                    player.send("WAITING_FOR_OPPONENT", msg="Waiting for another player to join...")
                    return
                self.waiting = None
            room = GameRoom(self, opp, player, self.args.turn_timeout)
        with self.lock:
            self.rooms.add(room)
        room.start()

    # ---------- intrusion detection
    def on_message(self, player, msg, size):
        player.stats.record(str(msg.get("type")), size)
        if player.stats.n % SCORE_EVERY == 0:
            self.ids_check(player)

    def ids_check(self, player, final=False):
        if not self.ids or player.is_admin:
            return None
        feats = player.stats.features()
        with self.ids_lock:
            score = self.ids.score(feats)
        flagged = score < self.ids.threshold
        if flagged and not player.alerted:
            player.alerted = True
            reasons = self.ids.reasons(feats)
            blocked = self.args.ids_block and not final
            # Never ban the loopback address: on a one-laptop demo every client (and the admin) is 127.0.0.1.
            ban = blocked and not ipaddress.ip_address(player.addr[0]).is_loopback
            if blocked:
                action = f"kicked + IP banned {self.args.ban_seconds}s" if ban else "kicked"
            else:
                action = "alert (connection already closed)" if final else "alert only"
            alert = {"time": time.strftime("%H:%M:%S"), "ip": player.addr[0], "port": player.addr[1],
                     "name": player.name, "score": round(score, 3), "reasons": reasons, "action": action}
            self.alerts.append(alert)
            log.warning("[IDS] ALERT %s:%d (%s) score %.3f -> %s | %s", player.addr[0], player.addr[1],
                        player.name, score, alert["action"], "; ".join(reasons))
            if ban:
                with self.lock:
                    self.banned[player.addr[0]] = time.time() + self.args.ban_seconds
            if blocked:
                raise ConnectionError("blocked by IDS")
        return score, flagged

    def ids_log(self, player, result):
        """One CSV row per connection - useful for the report and for retraining on real traffic."""
        if not result:
            return
        score, flagged = result
        new = not os.path.exists("ids_log.csv")
        with self._csv_lock, open("ids_log.csv", "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "ip", "name"] + FEATURES + ["score", "flagged"])
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), player.addr[0], player.name]
                       + [round(v, 4) for v in player.stats.features()] + [round(score, 4), int(flagged)])

    def is_banned(self, ip):
        with self.lock:
            until = self.banned.get(ip)
            if until and until < time.time():
                del self.banned[ip]
                return False
            return bool(until)

    # ---------- per-client thread
    def handle_client(self, raw_sock, addr):
        if self.is_banned(addr[0]):
            log.info("rejected %s:%d - IP is banned by the IDS", *addr)
            raw_sock.close()
            return
        try:
            sock = self.tls_ctx.wrap_socket(raw_sock, server_side=True) if self.tls_ctx else raw_sock
        except (ssl.SSLError, OSError) as e:
            log.warning("TLS handshake with %s failed: %s", addr, e)
            raw_sock.close()
            return
        sock.settimeout(self.args.idle_timeout)       # auto-disconnect silent clients
        conn = Connection(sock)
        player = Player(conn, addr)
        player.stats = ConnStats(addr[0], self.ip_tracker.register(addr[0]))
        conn.on_recv = lambda msg, size: self.on_message(player, msg, size)
        try:
            role = self.authenticate(conn, player)
            if role == "admin":
                sock.settimeout(None)                  # admin console may sit idle
                self.admin_loop(conn)
            elif role == "player":
                self.player_loop(player)
        except (ConnectionError, OSError, socket.timeout) as e:
            log.info("%s disconnected (%s)", player.name, e.__class__.__name__)
        finally:
            try:
                self.ids_log(player, self.ids_check(player, final=True))
            except Exception as e:                       # never let logging break cleanup
                log.warning("IDS final check failed: %s", e)
            self.disconnect(player)
            conn.close()

    def authenticate(self, conn, player):
        conn.send("AUTH_REQUIRED", msg="Enter your name and the session passcode shown on the server")
        for attempt in range(1, 4):
            msg = conn.recv()
            if msg.get("type") != "LOGIN":
                player.stats.invalid += 1
                conn.send("AUTH_FAIL", reason="Please log in first", attempts_left=3 - attempt)
                continue
            if msg.get("role") == "admin":
                if secrets.compare_digest(str(msg.get("password", "")), self.args.admin_password):
                    player.is_admin = True                 # admin traffic is not scored
                    log.info("ADMIN logged in from %s", player.addr)
                    conn.send("ADMIN_OK")
                    return "admin"
            elif self.passcodes.check(msg.get("passcode", "")):
                name = str(msg.get("name", "")).strip()[:20] or player.name
                player.name = name
                with self.lock:
                    self.online[player] = True
                    self.stats["total_connections"] += 1
                log.info("%s logged in from %s:%s", name, *player.addr)
                conn.send("AUTH_OK", name=name)
                return "player"
            player.stats.failed_logins += 1
            log.warning("failed login from %s (attempt %d)", player.addr, attempt)
            conn.send("AUTH_FAIL", reason="Wrong passcode/password", attempts_left=3 - attempt)
        conn.send("INFO", msg="Too many failed attempts - disconnecting")
        return None

    def player_loop(self, player):
        while True:
            msg = player.conn.recv()
            t = msg.get("type")
            if t == "PING":
                player.send("PONG", t=msg.get("t"))
            elif t == "FIND_MATCH":
                self.find_match(player, msg.get("mode", "pvp"), msg.get("difficulty", "hard"))
            elif t == "MOVE" and player.room:
                player.room.handle_move(player, msg.get("cell"))
            elif t == "CHAT" and player.room:
                player.room.handle_chat(player, msg.get("text", ""))
            elif t == "REMATCH" and player.room:
                player.room.handle_rematch(player)
            elif t == "LEAVE_ROOM" and player.room:
                player.room.leave(player, "left the game")
            elif t == "QUIT":
                return
            elif t in ("MOVE", "CHAT", "REMATCH", "LEAVE_ROOM"):
                player.send("INVALID", reason="You are not in a game")
            else:
                player.send("INVALID", reason=f"Unknown message type: {t}")

    def admin_loop(self, conn):
        while True:
            msg = conn.recv()
            t = msg.get("type")
            if t == "STATS":
                with self.lock:
                    data = dict(self.stats,
                                online=[p.name for p in self.online],
                                waiting=self.waiting.name if self.waiting else None,
                                rooms=[r.summary() for r in self.rooms])
                    data["ids"] = {"model": self.ids.name if self.ids else "OFF",
                                   "mode": "block" if self.args.ids_block else "alert",
                                   "alerts": list(self.alerts)[-10:],
                                   "banned": [ip for ip, t in self.banned.items() if t > time.time()]}
                data["passcode"] = self.passcodes.current()
                data["passcode_expires_in"] = int(self.passcodes.expires_at - time.time())
                conn.send("STATS", **data)
            elif t == "BROADCAST":
                text = str(msg.get("text", ""))[:200]
                with self.lock:
                    targets = list(self.online)
                for p in targets:
                    p.send("ANNOUNCE", msg=text)
                conn.send("INFO", msg=f"Sent to {len(targets)} player(s)")
            elif t == "QUIT":
                return

    def disconnect(self, player):
        with self.lock:
            self.online.pop(player, None)
            if self.waiting is player:
                self.waiting = None
        if player.room:
            player.room.leave(player, "disconnected")

    # ---------- main accept loop
    def serve_forever(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)        # IPv4 + TCP
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.args.host, self.args.port))
        srv.listen()
        log.info("listening on %s:%d  (TLS %s)", self.args.host, self.args.port,
                 "ON" if self.tls_ctx else "OFF")
        log.info("admin password is set; run admin.py to view stats")
        log.info("IDS: %s (%s mode)", self.ids.name if self.ids else "OFF",
                 "block" if self.args.ids_block else "alert")
        threading.Thread(target=self.passcodes.run_rotation_loop, daemon=True).start()
        try:
            while True:
                client_sock, addr = srv.accept()          # TCP 3-way handshake already completed
                log.info("connection from %s:%d", *addr)
                threading.Thread(target=self.handle_client, args=(client_sock, addr),
                                 daemon=True).start()
        except KeyboardInterrupt:
            log.info("shutting down")
        finally:
            srv.close()


def main():
    ap = argparse.ArgumentParser(description="Networked Tic-Tac-Toe server")
    ap.add_argument("--host", default="0.0.0.0", help="interface to bind (0.0.0.0 = whole LAN)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--tls", action="store_true", help="encrypt traffic (needs cert.pem/key.pem)")
    ap.add_argument("--admin-password", default="admin@123")
    ap.add_argument("--passcode-lifetime", type=int, default=300, help="seconds before passcode rotates")
    ap.add_argument("--turn-timeout", type=int, default=60, help="seconds a player has to move")
    ap.add_argument("--idle-timeout", type=int, default=120, help="drop clients silent this long")
    ap.add_argument("--no-ids", action="store_true", help="turn the intrusion detector off")
    ap.add_argument("--ids-block", action="store_true", help="kick + ban flagged connections (default: alert only)")
    ap.add_argument("--ban-seconds", type=int, default=60)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(), logging.FileHandler("server.log")])
    GameServer(args).serve_forever()


if __name__ == "__main__":
    main()
