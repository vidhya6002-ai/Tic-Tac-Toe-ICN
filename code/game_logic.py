"""Game rules + three AI opponent models.

Board = list of 9 strings (" ", "X" or "O"), cells numbered:
    0 | 1 | 2
    3 | 4 | 5
    6 | 7 | 8

AI models
---------
easy   : Random model      - picks any empty cell.
medium : Rule-based model  - win > block > centre > corner > side (an "expert system").
hard   : Minimax model     - searches the full game tree with alpha-beta pruning.
                             Plays perfectly: it can never lose.
qlearn : Q-learning model  - reinforcement learning; learned its moves by self-play
                             (see qlearning.py / train_qlearning.py).
"""
import functools
import math
import random

# The 8 winning combinations (3 rows, 3 columns, 2 diagonals)
WIN_LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8),
             (0, 3, 6), (1, 4, 7), (2, 5, 8),
             (0, 4, 8), (2, 4, 6)]

CENTRE, CORNERS, SIDES = 4, (0, 2, 6, 8), (1, 3, 5, 7)


def other(symbol):
    return "O" if symbol == "X" else "X"


def empty_board():
    return [" "] * 9


def available(board):
    return [i for i, c in enumerate(board) if c == " "]


def check_winner(board):
    """Return (symbol, line) if someone has 3 in a row, else (None, None)."""
    for line in WIN_LINES:
        a, b, c = line
        if board[a] != " " and board[a] == board[b] == board[c]:
            return board[a], list(line)
    return None, None


def is_full(board):
    return " " not in board


# ------------------------------------------------------------------ AI models
def easy_move(board, me):
    return random.choice(available(board))


def _winning_cell(board, symbol):
    for cell in available(board):
        board[cell] = symbol
        won = check_winner(board)[0] == symbol
        board[cell] = " "
        if won:
            return cell
    return None


def medium_move(board, me):
    for symbol in (me, other(me)):               # 1) win now, 2) block opponent
        cell = _winning_cell(board, symbol)
        if cell is not None:
            return cell
    if board[CENTRE] == " ":                     # 3) take the centre
        return CENTRE
    for group in (CORNERS, SIDES):               # 4) corner, 5) side
        free = [c for c in group if board[c] == " "]
        if free:
            return random.choice(free)
    raise ValueError("board is full")


def _minimax(board, turn, me, depth, alpha, beta):
    winner, _ = check_winner(board)
    if winner == me:
        return 10 - depth          # prefer faster wins
    if winner:
        return depth - 10          # prefer slower losses
    if is_full(board):
        return 0

    maximizing = turn == me
    best = -math.inf if maximizing else math.inf
    for cell in available(board):
        board[cell] = turn
        score = _minimax(board, other(turn), me, depth + 1, alpha, beta)
        board[cell] = " "
        if maximizing:
            best = max(best, score)
            alpha = max(alpha, best)
        else:
            best = min(best, score)
            beta = min(beta, best)
        if alpha >= beta:          # alpha-beta pruning: this branch can't change the result
            break
    return best


@functools.lru_cache(maxsize=None)
def _best_cells(board_key, me):
    """All equally-best moves for `me` (cached: tic-tac-toe has only ~5,500 positions)."""
    board = list(board_key)
    best_score, best_cells = -math.inf, []
    for cell in available(board):
        board[cell] = me
        score = _minimax(board, other(me), me, 1, -math.inf, math.inf)
        board[cell] = " "
        if score > best_score:
            best_score, best_cells = score, [cell]
        elif score == best_score:
            best_cells.append(cell)
    return tuple(best_cells)


def hard_move(board, me):
    return random.choice(_best_cells("".join(board), me))   # random among equally good moves


def qlearn_move(board, me):
    from qlearning import QAgent          # imported lazily: loads qtable.json once
    return QAgent.shared().move(board, me)


AI_MODELS = {"easy": easy_move, "medium": medium_move, "hard": hard_move, "qlearn": qlearn_move}
