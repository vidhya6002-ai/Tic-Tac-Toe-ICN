"""Automated tests (Paper 2, Section IX: unit -> integration -> system testing).

    python tests.py

Unit tests       : win detection on all 8 lines, AI models, Q-learning agent, IDS model.
Integration tests: real server on localhost + scripted TCP clients + live attacks.
"""
import itertools
import socket
import subprocess
import sys
import time
import unittest

from game_logic import AI_MODELS, WIN_LINES, check_winner, empty_board, hard_move, is_full, other
from protocol import Connection

PORT = 5599
SCORE_EVERY_TEST = 20


# =============================================================== unit tests
class TestRules(unittest.TestCase):
    def test_all_8_winning_lines(self):
        for line in WIN_LINES:
            b = empty_board()
            for c in line:
                b[c] = "O"
            self.assertEqual(check_winner(b), ("O", list(line)))

    def test_no_winner_on_draw_board(self):
        b = list("XOXXOOOXX")
        self.assertEqual(check_winner(b), (None, None))
        self.assertTrue(is_full(b))

    def test_ai_models_return_legal_moves(self):
        b = list("XO X O   ")
        for name, model in AI_MODELS.items():
            for _ in range(20):
                self.assertEqual(b[model(b[:], "X")], " ", name)

    def test_medium_wins_and_blocks(self):
        self.assertEqual(AI_MODELS["medium"](list("XX OO    "), "X"), 2)   # take the win
        self.assertEqual(AI_MODELS["medium"](list("OO X     "), "X"), 2)   # block O

    def test_hard_ai_never_loses(self):
        """Exhaustively play every possible opponent strategy against minimax."""
        losses = 0

        def play(board, turn, ai):
            nonlocal losses
            w, _ = check_winner(board)
            if w or is_full(board):
                losses += w == other(ai)
                return
            if turn == ai:
                b = board[:]
                b[hard_move(b[:], ai)] = ai
                play(b, other(turn), ai)
            else:
                for c in [i for i, v in enumerate(board) if v == " "]:
                    b = board[:]
                    b[c] = turn
                    play(b, other(turn), ai)

        play(empty_board(), "X", "X")      # AI moves first
        play(empty_board(), "X", "O")      # AI moves second
        self.assertEqual(losses, 0)


class TestQLearning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from qlearning import QAgent
        cls.agent = QAgent.load()

    def play(self, opponent, games):
        from train_qlearning import evaluate
        return evaluate(self.agent, opponent, games)

    def test_never_loses_to_minimax(self):
        self.assertEqual(self.play("hard", 200)["loss"], 0)

    def test_beats_random_player(self):
        r = self.play("easy", 400)
        self.assertGreater(r["win"], 75)
        self.assertLess(r["loss"], 2)

    def test_encoding_is_player_relative(self):
        from qlearning import encode
        self.assertEqual(encode(list("XO       "), "X"), "MT-------")
        self.assertEqual(encode(list("XO       "), "O"), "TM-------")

    def test_takes_immediate_win(self):
        self.assertEqual(self.agent.move(list("XX OO    "), "X"), 2)


class TestIDS(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import random as _r
        import train_ids
        from ids import IDSModel
        cls.T, cls.model, cls.rng = train_ids, IDSModel.load(), _r.Random(2026)

    def flagged(self, gen):
        rows = self.T.replay(*gen(self.rng))
        return any(self.model.is_anomaly(r) for r in rows)

    def test_feature_extraction(self):
        from ids import ConnStats
        st = ConnStats("1.2.3.4", conns_from_ip=2, t0=0.0)
        for i in range(10):
            st.record("PING", 40, now=i * 0.05)          # 10 messages inside half a second
        st.invalid = 5
        f = st.features(now=2.0)
        self.assertEqual(f[1], 10)                       # max_burst_1s
        self.assertAlmostEqual(f[0], 5.0)                # 10 msgs / 2 s
        self.assertAlmostEqual(f[3], 0.5)                # invalid ratio
        self.assertEqual(f[7], 2)

    def test_every_attack_type_detected(self):
        for name, gen in self.T.ATTACKS.items():
            hits = sum(self.flagged(gen) for _ in range(30))
            self.assertGreaterEqual(hits, 28, name)

    def test_normal_players_rarely_flagged(self):
        false_alarms = sum(self.flagged(self.T.normal_session) for _ in range(200))
        self.assertLessEqual(false_alarms, 10)           # <= 5%

    def test_alert_has_explanation(self):
        rows = self.T.replay(*self.T.flood(self.rng))
        self.assertTrue(self.model.reasons(rows[-1]))


# ======================================================== integration tests
OPEN_BOTS = []


class Bot:
    def __init__(self, name, passcode, password=None):
        self.c = Connection(socket.create_connection(("127.0.0.1", PORT), timeout=5))
        OPEN_BOTS.append(self)
        assert self.c.recv()["type"] == "AUTH_REQUIRED"
        if password:
            self.c.send("LOGIN", role="admin", password=password)
        else:
            self.c.send("LOGIN", name=name, passcode=passcode)

    def until(self, *types):
        while True:
            m = self.c.recv()
            if m["type"] in types:
                return m


def read_passcode():
    for _ in range(50):
        with open("server.log") as f:
            codes = [l.split("PASSCODE:")[1].split()[0] for l in f if "PASSCODE:" in l]
        if codes:
            return codes[-1]
        time.sleep(0.1)
    raise RuntimeError("server did not start")


class TestNetwork(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        open("server.log", "w").close()
        cls.proc = subprocess.Popen([sys.executable, "server.py", "--port", str(PORT), "--turn-timeout", "2"],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        cls.code = read_passcode()
        for _ in range(100):                      # wait until the server is listening (model loading takes ~1 s)
            try:
                socket.create_connection(("127.0.0.1", PORT), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.1)

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        cls.proc.wait()

    def tearDown(self):
        while OPEN_BOTS:                          # close every test client's socket
            OPEN_BOTS.pop().c.close()

    def test_wrong_passcode_rejected(self):
        b = Bot("eve", "000000" if self.code != "000000" else "111111")
        self.assertEqual(b.until("AUTH_FAIL", "AUTH_OK")["type"], "AUTH_FAIL")

    def test_pvp_game_win_chat_rematch(self):
        a, b = Bot("alice", self.code), Bot("bob", self.code)
        a.until("AUTH_OK"); b.until("AUTH_OK")
        a.c.send("FIND_MATCH", mode="pvp"); a.until("WAITING_FOR_OPPONENT")
        b.c.send("FIND_MATCH", mode="pvp")
        self.assertEqual(a.until("GAME_START")["symbol"], "X")
        self.assertEqual(b.until("GAME_START")["symbol"], "O")

        for player, cell in [(a, 0), (b, 3), (a, 1), (b, 4)]:
            player.until("YOUR_TURN"); player.c.send("MOVE", cell=cell)
        b.c.send("MOVE", cell=2)                                     # out of turn
        self.assertEqual(b.until("INVALID")["reason"], "Not your turn")
        a.until("YOUR_TURN"); a.c.send("MOVE", cell=3)              # taken cell
        self.assertEqual(a.until("INVALID")["reason"], "That cell is taken")
        a.c.send("MOVE", cell=2)                                     # wins top row
        over = b.until("GAME_OVER")
        self.assertEqual((over["winner"], over["line"]), ("X", [0, 1, 2]))
        self.assertEqual(over["scores"], {"you": 0, "opponent": 1, "draws": 0})

        b.c.send("CHAT", text="good game")
        self.assertEqual(a.until("CHAT")["text"], "good game")
        a.c.send("REMATCH"); b.c.send("REMATCH")
        self.assertEqual(a.until("GAME_START")["symbol"], "O")      # symbols swap on rematch

    def test_turn_timeout_forfeits(self):
        a, b = Bot("slow", self.code), Bot("fast", self.code)
        a.until("AUTH_OK"); b.until("AUTH_OK")
        a.c.send("FIND_MATCH", mode="pvp"); a.until("WAITING_FOR_OPPONENT")
        b.c.send("FIND_MATCH", mode="pvp")
        over = b.until("GAME_OVER")                                  # X never moves
        self.assertEqual((over["result"], over["winner"]), ("timeout", "O"))

    def test_disconnect_notifies_opponent(self):
        a, b = Bot("p1", self.code), Bot("p2", self.code)
        a.until("AUTH_OK"); b.until("AUTH_OK")
        a.c.send("FIND_MATCH", mode="pvp"); a.until("WAITING_FOR_OPPONENT")
        b.c.send("FIND_MATCH", mode="pvp"); b.until("GAME_START")
        a.c.close()
        self.assertEqual(b.until("OPPONENT_LEFT")["type"], "OPPONENT_LEFT")

    def test_hard_ai_game_and_ping(self):
        h = Bot("human", self.code); h.until("AUTH_OK")
        h.c.send("PING", t=123.0)
        self.assertEqual(h.until("PONG")["t"], 123.0)
        h.c.send("FIND_MATCH", mode="ai", difficulty="hard")
        h.until("GAME_START")
        while True:
            m = h.until("YOUR_TURN", "GAME_OVER", "BOARD")
            if m["type"] == "BOARD":
                board = m["board"]
            elif m["type"] == "YOUR_TURN":
                h.c.send("MOVE", cell=board.index(" "))             # naive human
            else:
                self.assertNotEqual(m["winner"], "X")                 # human (X) can't beat minimax
                break

    def test_qlearn_ai_game(self):
        h = Bot("rl_tester", self.code); h.until("AUTH_OK")
        h.c.send("FIND_MATCH", mode="ai", difficulty="qlearn")
        start = h.until("GAME_START")
        self.assertEqual(start["opponent"], "AI (qlearn)")
        while True:
            m = h.until("YOUR_TURN", "GAME_OVER", "BOARD")
            if m["type"] == "BOARD":
                board = m["board"]
            elif m["type"] == "YOUR_TURN":
                h.c.send("MOVE", cell=board.index(" "))
            else:
                self.assertNotEqual(m["winner"], "X")        # naive play can't beat the trained agent
                break

    def test_live_attack_raises_ids_alert(self):
        atk = Bot("fuzzer", self.code); atk.until("AUTH_OK")
        for _ in range(SCORE_EVERY_TEST):
            atk.c.send("SHELL", arg="x" * 300)              # unknown commands -> rejected
        time.sleep(0.5)
        adm = Bot(None, None, password="admin@123"); adm.until("ADMIN_OK")
        adm.c.send("STATS")
        alerts = adm.until("STATS")["ids"]["alerts"]
        self.assertTrue(any(a["name"] == "fuzzer" for a in alerts))

    def test_admin_stats_and_broadcast(self):
        p = Bot("listener", self.code); p.until("AUTH_OK")
        adm = Bot(None, None, password="admin@123"); adm.until("ADMIN_OK")
        adm.c.send("STATS")
        s = adm.until("STATS")
        self.assertIn("listener", s["online"])
        self.assertEqual(s["passcode"], self.code)
        adm.c.send("BROADCAST", text="server restarts in 5 min")
        self.assertEqual(p.until("ANNOUNCE")["msg"], "server restarts in 5 min")


if __name__ == "__main__":
    unittest.main(verbosity=2)
