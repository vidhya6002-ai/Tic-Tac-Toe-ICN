"""Train the Q-learning agent and produce a training-curve chart for the report.

    python train_qlearning.py                 # 60,000 games, about 1 minute
    python train_qlearning.py --episodes 20000

Outputs
  qtable.json                  the learned Q-table (loaded by the server for the "qlearn" AI)
  qlearning_training.png       win/draw/loss curves during training
  qlearning_results.json       final evaluation numbers
"""
import argparse
import json
import random
import time

from game_logic import AI_MODELS, check_winner, empty_board, is_full, other
from qlearning import QAgent

OPPONENT_MIX = [("self", 0.6), ("easy", 0.2), ("medium", 0.2)]   # who the agent trains against


def play_training_game(agent, epsilon):
    """One game. Every move (by either side) is a transition the agent learns from (off-policy)."""
    kind = random.choices([k for k, _ in OPPONENT_MIX], [w for _, w in OPPONENT_MIX])[0]
    agent_symbol = random.choice("XO")
    board, turn = empty_board(), "X"
    while True:
        if kind == "self" or turn == agent_symbol:
            cell = agent.choose(board, turn, epsilon)
        else:
            cell = AI_MODELS[kind](board[:], turn)
        before = board[:]
        board[cell] = turn
        agent.learn(before, turn, cell, board)
        if check_winner(board)[0] or is_full(board):
            return
        turn = other(turn)


def evaluate(agent, opponent, games):
    """Greedy agent vs an opponent model; half the games as X, half as O. Returns win/draw/loss %."""
    w = d = l = 0
    for g in range(games):
        me = "X" if g % 2 == 0 else "O"
        board, turn = empty_board(), "X"
        while True:
            cell = agent.best_move(board, turn) if turn == me else AI_MODELS[opponent](board[:], turn)
            board[cell] = turn
            winner, _ = check_winner(board)
            if winner or is_full(board):
                w += winner == me
                l += bool(winner) and winner != me
                d += not winner
                break
            turn = other(turn)
    return {"win": 100 * w / games, "draw": 100 * d / games, "loss": 100 * l / games}


def plot(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#191919", "#666666", "#e6e6e6"
    colors = {"win": "#257de0", "draw": "#f47230", "loss": "#00b894"}
    x = [h["episode"] / 1000 for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, opp, title, keys in [(axes[0], "easy", "vs Random player (easy)", ("win", "draw", "loss")),
                                 (axes[1], "hard", "vs Minimax (perfect player - cannot be beaten)", ("draw", "loss"))]:
        for key in keys:
            y = [h[opp][key] for h in history]
            ax.plot(x, y, color=colors[key], linewidth=2, label=key.capitalize())
            ax.annotate(f"{key.capitalize()} {y[-1]:.0f}%", (x[-1], y[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=9, color=ink)
        ax.set_title(title, fontsize=11, color=ink, loc="left")
        ax.set_xlabel("Training games (thousands)", color=muted)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_ylim(0, 100)
        ax.set_xlim(0, x[-1] * 1.18)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(grid)
        ax.spines["bottom"].set_color(grid)
        ax.tick_params(colors=muted)
    axes[0].set_ylabel("% of evaluation games", color=muted)
    axes[0].legend(frameon=False, loc="center right")
    fig.suptitle("Q-learning agent: learning curve", x=0.01, ha="left", fontsize=13, color=ink)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=60000)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    random.seed(args.seed)

    agent = QAgent(alpha=0.5, gamma=0.95)
    history, start = [], time.time()
    explore_until = int(args.episodes * 0.8)
    for ep in range(1, args.episodes + 1):
        epsilon = max(0.05, 1.0 - ep / explore_until)          # linear decay 1.0 -> 0.05
        play_training_game(agent, epsilon)
        if ep % args.eval_every == 0:
            row = {"episode": ep, "epsilon": round(epsilon, 3),
                   "easy": evaluate(agent, "easy", 200), "hard": evaluate(agent, "hard", 100)}
            history.append(row)
            print(f"ep {ep:6d}  eps {epsilon:.2f}  vs random W/D/L "
                  f"{row['easy']['win']:.0f}/{row['easy']['draw']:.0f}/{row['easy']['loss']:.0f}  "
                  f"vs minimax W/D/L {row['hard']['win']:.0f}/{row['hard']['draw']:.0f}/{row['hard']['loss']:.0f}"
                  f"  states {len(agent.q)}")

    final = {m: evaluate(agent, m, 1000) for m in ("easy", "medium", "hard")}
    meta = {"episodes": args.episodes, "states": len(agent.q), "seconds": round(time.time() - start, 1),
            "alpha": agent.alpha, "gamma": agent.gamma, "final_eval_1000_games": final}
    agent.save(meta=meta)
    with open("qlearning_results.json", "w") as f:
        json.dump({"meta": meta, "history": history}, f, indent=2)
    plot(history, "qlearning_training.png")
    print("\nFinal evaluation (1000 games each, W/D/L %):")
    for m, r in final.items():
        print(f"  vs {m:6s}: {r['win']:5.1f} / {r['draw']:5.1f} / {r['loss']:5.1f}")
    print(f"Saved qtable.json ({len(agent.q)} states), qlearning_training.png, qlearning_results.json")


if __name__ == "__main__":
    main()
