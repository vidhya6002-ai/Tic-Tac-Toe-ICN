"""Q-learning Tic-Tac-Toe agent (tabular reinforcement learning).

IDEA (analogy): a student who has never been taught the rules of strategy plays
thousands of games against itself and keeps a "cheat sheet" (the Q-table):
    Q[state][move] = how good that move turned out to be from that position.
After each move the entry is nudged toward what actually happened next.

Update rule (Q-learning, negamax form for a 2-player zero-sum game):
    Q(s, a) <- Q(s, a) + alpha * (target - Q(s, a))
    target  = +1 if the move wins, 0 if it draws,
              else  -gamma * max_a' Q(s', a')      (s' is the OPPONENT's turn,
                                                    so their best is our worst)

State encoding: the board is written from the point of view of the player to move:
    'M' = my mark, 'T' = their mark, '-' = empty      e.g. "M-T-M----"
so ONE table serves both X and O.

Exploration: epsilon-greedy - with probability epsilon play a random move,
otherwise the best known move. epsilon decays from 1.0 to 0.05 during training.
"""
import json
import os
import random

from game_logic import available, check_winner, is_full, other

QTABLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qtable.json")


def encode(board, me):
    return "".join("M" if c == me else "-" if c == " " else "T" for c in board)


class QAgent:
    _shared = None

    def __init__(self, q=None, alpha=0.5, gamma=0.95):
        self.q = q if q is not None else {}
        self.alpha, self.gamma = alpha, gamma

    # ----------------------------------------------------------- playing
    def values(self, state):
        if state not in self.q:
            self.q[state] = [0.0] * 9
        return self.q[state]

    def best_move(self, board, me):
        state = encode(board, me)
        moves = available(board)
        if state not in self.q:                     # never seen: any legal move
            return random.choice(moves)
        vals = self.q[state]
        top = max(vals[m] for m in moves)
        return random.choice([m for m in moves if vals[m] >= top - 1e-9])

    def move(self, board, me):
        return self.best_move(board, me)

    def choose(self, board, me, epsilon):
        if random.random() < epsilon:
            return random.choice(available(board))
        return self.best_move(board, me)

    # ---------------------------------------------------------- learning
    def learn(self, board_before, mover, cell, board_after):
        """One Q-learning update for the move `cell` played by `mover`."""
        q_sa = self.values(encode(board_before, mover))
        winner, _ = check_winner(board_after)
        if winner:
            target = 1.0
        elif is_full(board_after):
            target = 0.0
        else:
            opp_vals = self.values(encode(board_after, other(mover)))
            target = -self.gamma * max(opp_vals[m] for m in available(board_after))
        q_sa[cell] += self.alpha * (target - q_sa[cell])

    # ------------------------------------------------------- persistence
    def save(self, path=QTABLE_PATH, meta=None):
        data = {"meta": meta or {}, "q": {s: [round(v, 4) for v in vals] for s, vals in self.q.items()}}
        with open(path, "w") as f:
            json.dump(data, f, separators=(",", ":"))

    @classmethod
    def load(cls, path=QTABLE_PATH):
        with open(path) as f:
            data = json.load(f)
        agent = cls(q=data["q"])
        agent.meta = data.get("meta", {})
        return agent

    @classmethod
    def shared(cls):
        """The trained agent used by the server (loaded once)."""
        if cls._shared is None:
            if not os.path.exists(QTABLE_PATH):
                raise FileNotFoundError("qtable.json missing - run: python train_qlearning.py")
            cls._shared = cls.load()
        return cls._shared
