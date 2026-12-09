# Secure Multiplayer Tic-Tac-Toe over LAN

**Computer Networks course project.** It uses Python socket programming, adds a reinforcement-learning opponent, and includes machine-learning intrusion detection.

Two players on different laptops play Tic-Tac-Toe over a LAN. A multithreaded TCP server is the single source of truth for the game. It authenticates players with a rotating passcode, matches opponents, validates every move and keeps both boards in sync. Two ML models extend the system: a **Q-learning opponent** and an **anomaly-based intrusion detection system (IDS)** that scores every TCP connection.

![Architecture](screenshots/architecture.png)

## Team

- Marisetty Vidhya
- Devangi Retish
- S G Athmika
- Vaamika Gottam

## What's in this repository

| File | Contents |
|---|---|
| [`ICN_Project_Report.docx`](ICN_Project_Report.docx) | Project report: abstract, introduction, literature survey, proposed method, results, conclusions and future work, references |
| [`ICN_Project_Presentation.pptx`](ICN_Project_Presentation.pptx) | Presentation slides (14 slides), including the Wireshark capture of a live two-laptop game |
| [`code/`](code) | The full Python implementation: server, GUI client, admin console, ML models and 21 tests (technical details in [`code/README.md`](code/README.md)) |
| [`screenshots/`](screenshots) | Architecture diagram, game windows, server and admin output, IDS alerts, test results and Wireshark captures |

## Computer-networks concepts used

| Concept | In this project |
|---|---|
| TCP (reliable, ordered) | `SOCK_STREAM` sockets: every move arrives exactly once and in order |
| IP addressing and ports | The server binds to `0.0.0.0:5555`; clients connect to the server's LAN IP |
| Socket API | Server: `socket → bind → listen → accept`. Client: `socket → connect` |
| Message framing | TCP is a byte stream, so every JSON message ends with `\n` |
| Concurrency | One thread per client, and a lock per game room |
| Security | Rotating 6-digit passcode, server-side move validation, timeouts, optional TLS 1.2+ |
| Latency | PING/PONG every 2 s measures round-trip time (RTT) |

## Results

| Component | Result |
|---|---|
| Q-learning opponent | Learned from 60,000 self-play games; **0 losses** in 3,000 evaluation games, and draws every game against perfect minimax play |
| Intrusion detection (Local Outlier Factor) | **99.9 %** of attacks detected, with **1.4 %** false alarms, on a held-out test set (1,000 normal + 1,500 attack connections) |
| Automated tests | **21 / 21 pass** |

## Wireshark capture (real two-laptop game)

Captured on the server's Wi-Fi with the filter `tcp.port == 5555` (client 10.135.141.4, server 10.135.141.245):

- **Three-way handshake** (SYN, SYN-ACK, ACK) completed in 5.5 ms.
- **Reliable delivery:** sequence and acknowledgement numbers track every byte. When an ACK arrived late on Wi-Fi, TCP retransmitted, and SACK flagged the duplicate.
- **Plain-text JSON** is visible in Follow TCP Stream, which is why the optional TLS mode exists.
- **Clean teardown:** QUIT, then FIN/ACK in both directions.

![Handshake and retransmission](screenshots/wireshark_handshake.jpg)

## Screenshots

| Two-player game over the network | Against the Q-learning AI |
|---|---|
| ![Two-player game](screenshots/02_two_player_game_win.png) | ![Q-learning AI](screenshots/03_vs_qlearning_ai.png) |

**Intrusion detection catching live attacks** (server log):

![IDS alerts](screenshots/07_server_ids_alerts.png)

More in [`screenshots/`](screenshots): the login screen, server log, admin console, attack simulator and test results.

## How to run

```
cd code
pip install -r requirements.txt
python tests.py            # should end with OK (21 tests)
```

1. **Server (one laptop):** run `python server.py` and note the passcode it prints.
2. **Players:** run `python client_gui.py`. Enter the server's IPv4 address (from `ipconfig`), port 5555 and the passcode. On the server laptop itself, use `127.0.0.1`.
3. **Play the AI:** choose Opponent = AI and pick a model: `easy`, `medium`, `hard` or `qlearn`.
4. **Admin console:** `python admin.py <server IP>` (default password `admin@123`).

All laptops must be on the same network. If connections time out, set the network profile to **Private** and allow TCP port 5555 through the server's firewall (run as administrator):

```
netsh advfirewall firewall add rule name="TicTacToe" dir=in action=allow protocol=TCP localport=5555
```

The game window needs only Python. `pip install` is needed only for the server, the tests and retraining the models.

## References

1. P. Ahire, A. Joshi and S. Hajare, "Client-Server Communication Using Socket Programming," *IJCRT*, vol. 13, no. 4, pp. 52–59, 2025.
2. L. S. Thota et al., "Implementation of Tic-Tac-Toe Game in LabVIEW," *IJCTT*, vol. 12, no. 2, pp. 71–77, 2014.

The full reference list is in the report.
