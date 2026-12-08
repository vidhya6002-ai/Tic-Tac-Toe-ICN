"""Train, compare and evaluate anomaly-detection models for the intrusion detector.

    python train_ids.py

How the data is made
  Recording thousands of real players is not practical for a student project, so a
  TRAFFIC SIMULATOR generates message streams that copy what client_gui.py really
  sends (a PING every 2 s, human thinking time between moves, occasional chat and
  passcode typos). Message sizes are the real JSON sizes from protocol.py.
  Every stream is fed through the SAME ConnStats feature code the live server uses.

  Three models train on NORMAL traffic only (Isolation Forest, One-Class SVM,
  Local Outlier Factor). On a VALIDATION set, models must catch >= 99% of attacks;
  of those, the one with the fewest false alarms is saved. Final numbers
  come from a separate held-out TEST set. Attacks are never used for training:
    brute_force  : guesses passcodes fast and keeps reconnecting
    flood        : DoS - hundreds of PING/CHAT messages per second
    move_spam    : a bot spamming MOVE messages (mostly rejected)
    oversized    : huge / malformed messages (buffer abuse)
    fuzzing      : random unknown message types (protocol probing)

Outputs: ids_model.joblib, ids_evaluation.png, ids_results.json
"""
import json
import random

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from ids import FEATURES, SCORE_EVERY, ConnStats, IDSModel, transform


def size_of(msg_type, **data):
    data["type"] = msg_type
    return len(json.dumps(data)) + 1          # +1 for the '\n' frame delimiter


# ------------------------------------------------------------------ traffic simulator
# An event = (time_s, msg_type, size_bytes, invalid?, failed_login?)
def normal_session(rng):
    ev, t = [], rng.uniform(0.3, 25)                                   # typing the login form
    for _ in range(rng.choices([0, 1, 2], [0.85, 0.12, 0.03])[0]):     # passcode typos
        ev.append((t, "LOGIN", size_of("LOGIN", name="x" * rng.randint(3, 12), passcode="123456"), False, True))
        t += rng.uniform(3, 15)
    ev.append((t, "LOGIN", size_of("LOGIN", name="x" * rng.randint(3, 12), passcode="123456"), False, False))
    t += 0.05
    ev.append((t, "FIND_MATCH", size_of("FIND_MATCH", mode="pvp", difficulty="hard"), False, False))
    end = t + min(max(rng.lognormvariate(5.0, 0.9), 15), 1800)        # session 15 s .. 30 min

    p = t + 2.0                                                        # GUI pings every 2 s
    while p < end:
        ev.append((p, "PING", size_of("PING", t=rng.uniform(1e3, 1e6)), False, False))
        p += rng.uniform(2.0, 2.15)

    vs_ai = rng.random() < 0.5                                         # AI replies in ~0.6 s
    fast = rng.random() < 0.35                                         # quick clickers
    g = t + (rng.uniform(0.5, 1.5) if vs_ai else rng.uniform(0.5, 20))  # games
    while g < end:
        for _ in range(rng.randint(2, 5)):
            g += rng.uniform(0.25, 2.0) if fast else rng.uniform(0.8, 12)  # my thinking time
            ev.append((g, "MOVE", size_of("MOVE", cell=rng.randint(0, 8)), rng.random() < 0.02, False))
            g += rng.uniform(0.6, 0.75) if vs_ai else rng.uniform(0.6, 12)  # opponent's turn
        g += rng.uniform(0.8, 4) if vs_ai else rng.uniform(0.8, 15)    # look at the result, press a button
        r = rng.random()
        if r < 0.5:
            ev.append((g, "REMATCH", size_of("REMATCH"), False, False))
        elif r < 0.8:
            ev.append((g, "LEAVE_ROOM", size_of("LEAVE_ROOM"), rng.random() < 0.3, False))
            ev.append((g + 0.1, "FIND_MATCH", size_of("FIND_MATCH", mode="ai", difficulty="hard"), False, False))
        g += rng.uniform(0.05, 0.5) if vs_ai else rng.uniform(0.5, 20)   # AI rematch starts at once

    rate = rng.choice([0, 0, rng.uniform(0.2, 3)])                     # chats per minute
    c = t
    while rate and c < end:
        c += rng.expovariate(rate / 60)
        ev.append((c, "CHAT", size_of("CHAT", text="y" * rng.randint(2, 150)), False, False))
    return sorted(e for e in ev if e[0] <= end + 1), rng.choices([1, 2, 3, 4, 5], [70, 15, 8, 4, 3])[0]


def brute_force(rng):
    ev, t = [], rng.uniform(0.01, 0.5)
    for _ in range(3):                                                 # server kicks after 3 tries
        ev.append((t, "LOGIN", size_of("LOGIN", name="admin", passcode=f"{rng.randint(0, 999999):06d}"), False, True))
        t += rng.uniform(0.005, 1.5)
    return ev, rng.randint(4, 120)


def flood(rng):
    rate, dur = rng.uniform(30, 1000), rng.uniform(2, 20)
    ev = [(0.2, "LOGIN", size_of("LOGIN", name="bot", passcode="123456"), False, False)]
    kind = rng.choice(["PING", "CHAT"])
    for i in range(int(rate * dur)):
        size = size_of("PING", t=1.0) if kind == "PING" else size_of("CHAT", text="z" * rng.randint(1, 200))
        ev.append((0.3 + i / rate, kind, size, False, False))
    return ev, rng.randint(1, 3)


def move_spam(rng):
    rate, dur = rng.uniform(5, 200), rng.uniform(3, 30)
    ev = [(0.2, "LOGIN", size_of("LOGIN", name="bot", passcode="123456"), False, False),
          (0.25, "FIND_MATCH", size_of("FIND_MATCH", mode="pvp"), False, False)]
    for i in range(int(rate * dur)):
        ev.append((0.3 + i / rate, "MOVE", size_of("MOVE", cell=rng.randint(-5, 15)), rng.random() < 0.85, False))
    return ev, 1


def oversized(rng):
    ev = [(0.2, "LOGIN", size_of("LOGIN", name="bot", passcode="123456"), False, False)]
    t = 0.3
    for _ in range(rng.randint(3, 40)):
        t += rng.uniform(0.01, 2)
        ev.append((t, "MALFORMED", rng.randint(4000, 64000), True, False))
    return ev, 1


def fuzzing(rng):
    ev = [(0.2, "LOGIN", size_of("LOGIN", name="probe", passcode="123456"), False, False)]
    t = 0.3
    for _ in range(rng.randint(10, 200)):
        t += rng.uniform(0.05, 1.0)
        kind = rng.choice(["ADMIN", "SHELL", "GET", "DEBUG", "MALFORMED", "STATS", "KICK"])
        ev.append((t, kind, rng.randint(20, 400), True, False))
    return ev, rng.randint(1, 4)


ATTACKS = {"Brute-force login": brute_force, "DoS flood": flood, "Move-spam bot": move_spam,
           "Oversized / malformed": oversized, "Protocol fuzzing": fuzzing}


def replay(events, conns_from_ip):
    """Feed events through ConnStats exactly like the server; return feature rows at each scoring point."""
    stats, rows = ConnStats("sim", conns_from_ip, t0=0.0), []
    for t, kind, size, invalid, failed in events:
        stats.record(kind, size, now=t)
        if stats.n % SCORE_EVERY == 0:
            rows.append(stats.features(now=t))
        stats.invalid += invalid
        stats.failed_logins += failed
    rows.append(stats.features(now=events[-1][0] + 0.05))              # on disconnect
    return rows


def sessions(gen, n, rng):
    return [replay(*gen(rng)) for _ in range(n)]


# --------------------------------------------------------------------------- main
TRAFFIC = ["Normal players"] + list(ATTACKS)


def candidates():
    return {
        "Isolation Forest": make_pipeline(StandardScaler(), IsolationForest(n_estimators=300, random_state=0)),
        "One-Class SVM": make_pipeline(StandardScaler(), OneClassSVM(nu=0.01, gamma="scale")),
        "Local Outlier Factor": make_pipeline(StandardScaler(), LocalOutlierFactor(n_neighbors=35, novelty=True)),
    }


def session_scores(model, sess):
    """Score every scoring point in one batch; a connection's score = its lowest (most suspicious) point."""
    rows = np.array(transform([r for s in sess for r in s]))
    scores, out, i = model.decision_function(rows), [], 0
    for s in sess:
        out.append(scores[i:i + len(s)].min())
        i += len(s)
    return np.array(out)


def evaluate(model, threshold, normal, attacks):
    fa = float((session_scores(model, normal) < threshold).mean() * 100)
    det = {n: float((session_scores(model, ss) < threshold).mean() * 100) for n, ss in attacks.items()}
    fp = int(round(fa * len(normal) / 100))
    tp = int(round(sum(det[n] * len(attacks[n]) / 100 for n in attacks)))
    fn = sum(len(ss) for ss in attacks.values()) - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"false_alarm_pct": fa, "detection_pct": det, "precision": precision, "recall": recall, "f1": f1,
            "confusion_matrix": {"TP": tp, "FN": fn, "FP": fp, "TN": len(normal) - fp}}


def plot(test_results, best, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#191919", "#666666", "#e6e6e6"
    colors = ["#257de0", "#f47230", "#00b894"]
    names = list(test_results)
    fig, ax = plt.subplots(figsize=(11, 4.6))
    width, x = 0.26, np.arange(len(TRAFFIC))
    for k, name in enumerate(names):
        r = test_results[name]
        vals = [r["false_alarm_pct"]] + [r["detection_pct"][a] for a in ATTACKS]
        label = name + ("  (chosen)" if name == best else "")
        bars = ax.bar(x + (k - 1) * width, vals, width - 0.03, color=colors[k], label=label)
        for b, v in zip(bars, vals):
            if v < 99.5:                                   # label only the bars that are not ~100%
                ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}" if v < 10 else f"{v:.0f}", ha="center", fontsize=8, color=ink)
    ax.set_xticks(x, ["Normal players\n(false alarms, lower = better)"] +
                  [a.replace(" / ", " /\n") for a in ATTACKS], fontsize=9, color=ink)
    ax.set_ylabel("% of connections flagged", color=muted)
    ax.set_ylim(0, 110)
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(grid)
    ax.spines["bottom"].set_color(grid)
    ax.tick_params(colors=muted)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.set_title("Intrusion detection on held-out test traffic: which model catches which attack",
                 loc="left", fontsize=12, color=ink)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    rng = random.Random(42)
    print("Simulating traffic (train / validation / test)...")
    train = sessions(normal_session, 3000, rng)
    val_normal = sessions(normal_session, 1000, rng)
    val_attacks = {n: sessions(g, 150, rng) for n, g in ATTACKS.items()}
    test_normal = sessions(normal_session, 1000, rng)
    test_attacks = {n: sessions(g, 300, rng) for n, g in ATTACKS.items()}

    X = np.array(transform([row for s in train for row in s]))
    sub = X[np.random.RandomState(0).choice(len(X), min(8000, len(X)), replace=False)]
    print(f"{len(X)} normal feature vectors from {len(train)} connections\n")

    fitted, val_results, test_results = {}, {}, {}
    for name, model in candidates().items():
        model.fit(X if name == "Isolation Forest" else sub)   # SVM/LOF are O(n^2): use 8k sample
        # Threshold: the score only 1% of NORMAL training connections ever drop below.
        threshold = float(np.percentile(session_scores(model, train), 1))
        fitted[name] = (model, threshold)
        val_results[name] = evaluate(model, threshold, val_normal, val_attacks)
        test_results[name] = evaluate(model, threshold, test_normal, test_attacks)
        r = test_results[name]
        print(f"{name:22s} test: false alarms {r['false_alarm_pct']:4.1f}%  recall {r['recall']:.3f}  "
              f"precision {r['precision']:.3f}  F1 {r['f1']:.3f}   | validation: recall "
              f"{val_results[name]['recall']:.3f}, false alarms {val_results[name]['false_alarm_pct']:.1f}%")

    # Selection (validation only): must catch >= 99% of attacks; then fewest false alarms on real players.
    ok = [n for n in val_results if val_results[n]["recall"] >= 0.99] or list(val_results)
    best = min(ok, key=lambda n: (val_results[n]["false_alarm_pct"], -val_results[n]["f1"]))
    model, threshold = fitted[best]
    raw = np.array([row for s in train for row in s])
    IDSModel(best, model, threshold, np.percentile(raw, 99.5, axis=0).tolist()).save()

    with open("ids_results.json", "w") as f:
        json.dump({"features": FEATURES, "chosen_model": best, "selection": "validation recall >= 99%, then lowest validation false-alarm rate",
                   "validation": val_results, "test": test_results,
                   "train_connections": len(train), "train_vectors": len(X)}, f, indent=2)
    plot(test_results, best, "ids_evaluation.png")
    print(f"\nChosen model: {best}")
    for n, v in test_results[best]["detection_pct"].items():
        print(f"  {n:24s} detected {v:5.1f}%")
    print(f"  confusion matrix {test_results[best]['confusion_matrix']}")
    print("Saved ids_model.joblib, ids_evaluation.png, ids_results.json")


if __name__ == "__main__":
    main()
