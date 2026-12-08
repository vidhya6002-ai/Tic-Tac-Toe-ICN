# Secure Multiplayer Tic-Tac-Toe over LAN (Python Sockets)

A client-server Tic-Tac-Toe game over TCP. It combines the networking and security design of
**Paper 1** (Ahire et al., *Client-Server Communication Using Socket Programming*, IJCRT 2025)
with the game design of **Paper 2** (Thota et al., *Implementation of Tic-Tac-Toe Game in LabVIEW*, IJCTT 2014),
and adds **AI opponent models** plus two **machine-learning models**: a Q-learning opponent
(reinforcement learning) and an ML intrusion detection system that watches every network connection.

## 1. What we took from each paper

| Feature | Source | Where in code |
|---|---|---|
| Client-server model over TCP | Paper 1 §2.2 | `server.py`, `protocol.py` |
| One thread per client, many games at once | Paper 1 §3.5 | `GameServer.handle_client` |
| Dynamic, time-bound session passcode (rotates every 5 min) | Paper 1 §3.1 | `PasscodeManager` |
| Static admin password + admin console | Paper 1 §2.3, §3.1 | `admin.py`, `admin_loop` |
| In-memory sessions, no database | Paper 1 §2.3 | `GameServer.online / rooms` |
| GUI with live status indicators | Paper 1 §3.6 | `client_gui.py` (connection dot, RTT, turn timer) |
| Real-time chat | Paper 1 §3.3 | `CHAT` message |
| 3×3 board, toggling turns, 8-line win check | Paper 2 §VII | `game_logic.py` |
| New game without restarting (rematch) | Paper 2 §IV | `REMATCH` message |
| Unit → integration → system testing | Paper 2 §IX | `tests.py` |
| **Extension:** TLS encryption | Paper 1 future scope | `--tls`, `gen_cert.py` |
| **Extension:** inactive-player timeout | Paper 1 future scope | turn timer + idle socket timeout |
| **Extension:** AI opponent models | Paper 2 related work (AI strategies) | `AI_MODELS` |
| **Extension:** RTT latency measurement | Our addition | `PING`/`PONG` |
| **ML model 1:** Q-learning opponent (reinforcement learning) | Our addition | `qlearning.py`, `train_qlearning.py` |
| **ML model 2:** Intrusion detection on network traffic | Our addition (Paper 1 security focus) | `ids.py`, `train_ids.py` |

## 2. AI opponent models

| Model | Approach | Strength |
|---|---|---|
| Easy | Random legal move | Beatable |
| Medium | Rule-based expert system: win → block → centre → corner → side | Decent; can be beaten by forks |
| Hard | Minimax search with alpha-beta pruning | Perfect play, never loses (proved in `tests.py` by trying every opponent strategy) |
| Q-learning | Reinforcement learning: learned by playing 60,000 games | Never loses (draws 100% vs minimax); see section 3 |

## 3. Machine-learning models

### 3.1 Q-learning opponent (reinforcement learning)

The agent starts knowing nothing but the rules. It plays 60,000 training games (60% against itself,
40% against the easy and medium AIs) and keeps a **Q-table**: for every board position, how good each move turned out to be.

- **Update rule:** `Q(s,a) ← Q(s,a) + α·(target − Q(s,a))`, where the target is +1 for a win, 0 for a draw,
  otherwise `−γ·max Q(s′,·)` (the opponent's best reply is our worst case). α = 0.5, γ = 0.95.
- **Exploration:** epsilon-greedy, with ε decaying from 1.0 to 0.05.
- **State encoding:** the board from the mover's point of view (`M` = mine, `T` = theirs), so one table plays both X and O.
- **Result:** 4,520 positions learned in about 3 seconds of training.

| Evaluation (1,000 games each) | Win | Draw | Loss |
|---|---|---|---|
| vs Random (easy) | 87.7% | 12.3% | 0.0% |
| vs Rule-based (medium) | 11.5% | 88.5% | 0.0% |
| vs Minimax (perfect) | 0.0% | 100% | 0.0% |

Chart: `qlearning_training.png` (the learning curve). Retrain with `python train_qlearning.py`.

### 3.2 Intrusion detection system (anomaly detection on network traffic)

For every TCP connection the server measures 8 features: message rate, biggest 1-second burst,
failed logins, share of rejected messages, mean and max message size, chat rate, and connections
from the same IP in the last 60 s. It scores the connection every 10 messages and when it closes.

- **Unsupervised:** trained on normal traffic only, so it can flag attacks it has never seen.
- **Training data:** a traffic simulator that copies what the real GUI sends (PING every 2 s,
  human think time, AI replies in 0.6 s, typos, chat). It uses real JSON message sizes and the same
  feature code as the server.
- **Model selection:** three models compared. On a validation set, models must catch ≥ 99% of attacks;
  the one with the fewest false alarms wins. Final numbers come from a separate held-out test set
  (1,000 normal + 1,500 attack connections).

| Model (test set) | False alarms | Attacks caught | Precision | F1 |
|---|---|---|---|---|
| Isolation Forest | 1.4% | 70.1% | 0.987 | 0.819 |
| One-Class SVM | 1.4% | 100% | 0.991 | 0.995 |
| **Local Outlier Factor (chosen)** | **1.4%** | **99.9%** | **0.991** | **0.995** |

Isolation Forest misses floods and move-spam bots. Its trees only split inside the range of the
training data, so a point *far* beyond normal looks the same as one at the edge of normal.
SVM and LOF measure distance, so extreme attacks score as extreme. SVM and LOF are effectively tied:
LOF won on validation false alarms (0.5% vs 1.4%) and both reach F1 0.995 on test.

Each alert explains itself, e.g. `invalid_ratio=0.8 (normal <= 0.057); msg_rate=10 (normal <= 1.05)`.
By default the server only raises alerts; with `--ids-block` it kicks the attacker and bans its IP for
60 s (loopback is never banned, so a one-laptop demo keeps working). Every connection is logged to `ids_log.csv`.

Chart: `ids_evaluation.png`. Retrain with `python train_ids.py` (about 30 s).

**Live demo:** start the server, then `python attack_sim.py 127.0.0.1 all --passcode <code>` and open
`admin.py` → option 3. Only run the attack simulator against your own server.

## 4. Files

```
protocol.py          message framing (JSON lines over TCP) + TLS contexts
game_logic.py        rules + AI models (easy, medium, hard, qlearn)
server.py            multithreaded server with intrusion detection
client_gui.py        Tkinter client
admin.py             admin console (stats, broadcast, IDS alerts)
gen_cert.py          makes cert.pem / key.pem for TLS
qlearning.py         Q-learning agent
train_qlearning.py   trains it -> qtable.json, qlearning_training.png
ids.py               connection features + anomaly model wrapper
train_ids.py         traffic simulator + model comparison -> ids_model.joblib, ids_evaluation.png
attack_sim.py        live attacks for the IDS demo
tests.py             21 automated tests
requirements.txt     Python packages
```

## 5. How to run

Requires Python 3.10+. First install the packages: `pip install -r requirements.txt`.
Tkinter comes with Python on Windows and macOS. On Linux, install it with `sudo apt install python3-tk`.
The trained models (`qtable.json`, `ids_model.joblib`) are included, so you don't need to retrain.

**On one laptop (for testing)**
```
python server.py                 # note the SESSION PASSCODE it prints
python client_gui.py             # open twice; IP 127.0.0.1, enter passcode
python admin.py 127.0.0.1        # password: admin@123
python tests.py                  # all tests should say OK
```

**Over the LAN**
1. Put every laptop on the same network (a phone hotspot is the most reliable option).
2. On the server laptop, find its IP with `ipconfig` (Windows) or `ip a` (Linux/macOS), then run `python server.py`.
3. On each player laptop, run `python client_gui.py`, enter the server IP and the passcode, and pick Human or AI.
4. If clients can't connect, allow Python / port 5555 through the server's firewall.

**With TLS encryption**
```
pip install cryptography
python gen_cert.py               # on the server
python server.py --tls
```
Copy `cert.pem` (never `key.pem`) to each client folder, then tick "Use TLS" when logging in.

Useful server options: `--port`, `--turn-timeout 60`, `--passcode-lifetime 300`, `--admin-password`,
`--ids-block` (kick attackers), `--ban-seconds 60`, `--no-ids` (turn the IDS off).

## 6. Wireshark experiments (for the report)

Use the capture filter `tcp.port == 5555`. If you're testing on one laptop, capture on the loopback adapter.

1. **TCP 3-way handshake:** SYN → SYN-ACK → ACK when a client connects.
2. **Application protocol:** right-click a packet → Follow → TCP Stream to see `{"type": "MOVE", "cell": 4}`.
3. **Reliability:** look at the sequence and ACK numbers on each move.
4. **Teardown:** the FIN/ACK exchange when a client closes.
5. **Plain vs TLS (key comparison):** repeat the capture with `--tls`. You will see a TLS 1.3 handshake, and
   the payload becomes unreadable "Application Data". With plain TCP, anyone on the LAN can read the passcode
   and the moves. With TLS, they can't.
6. **Latency:** the client measures RTT every 2 s (PING/PONG). Compare the RTT on localhost, over Wi-Fi, and with TLS on vs off.

## 7. Message protocol

| Direction | Messages |
|---|---|
| Client → Server | LOGIN, FIND_MATCH, MOVE, CHAT, REMATCH, LEAVE_ROOM, PING, QUIT (admin: STATS, BROADCAST) |
| Server → Client | AUTH_REQUIRED, AUTH_OK, AUTH_FAIL, WAITING_FOR_OPPONENT, GAME_START, BOARD, YOUR_TURN, WAIT, INVALID, GAME_OVER, CHAT, INFO, ANNOUNCE, OPPONENT_LEFT, PONG |

Every message is one JSON object followed by `\n`. TCP is a byte stream, so the newline marks where a message ends.

## 8. Security measures
- The passcode rotates and is checked with a constant-time comparison. A client is disconnected after 3 failed attempts.
- The server checks every move (turn order, cell range, occupied cell). It never trusts the client.
- The server refuses oversized and malformed messages.
- A player who doesn't move in time forfeits, and a silent socket is dropped.
- TLS 1.2+ is available as an option, with the server's certificate pinned on the clients.
- An ML intrusion detector scores every connection and can kick and ban attackers (section 3.2).
