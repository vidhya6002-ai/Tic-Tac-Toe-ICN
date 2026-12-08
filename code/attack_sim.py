"""Attack simulator - run REAL attacks against your own server to demo the IDS.

ONLY use this against the project server you are running yourself.

    python attack_sim.py 127.0.0.1 bruteforce               # needs no passcode
    python attack_sim.py 127.0.0.1 flood     --passcode 123456
    python attack_sim.py 127.0.0.1 movespam  --passcode 123456
    python attack_sim.py 127.0.0.1 oversized --passcode 123456
    python attack_sim.py 127.0.0.1 fuzz      --passcode 123456
    python attack_sim.py 127.0.0.1 all       --passcode 123456

Then open admin.py -> option 3 to see the alerts (or watch the server terminal).
"""
import argparse
import random
import socket
import time

from protocol import DEFAULT_PORT, Connection, client_tls_context


def connect(args):
    sock = socket.create_connection((args.host, args.port), timeout=5)
    if args.tls:
        sock = client_tls_context().wrap_socket(sock, server_hostname=args.host)
    conn = Connection(sock)
    conn.recv()                                             # AUTH_REQUIRED
    return conn


def login(args):
    conn = connect(args)
    conn.send("LOGIN", name="attacker", passcode=args.passcode)
    if conn.recv()["type"] != "AUTH_OK":
        raise SystemExit("Login failed - pass the current passcode with --passcode")
    return conn


def bruteforce(args):
    print("Brute-force: guessing passcodes over many fast connections...")
    for i in range(8):
        try:
            conn = connect(args)
            for _ in range(3):
                conn.send("LOGIN", name="admin", passcode=f"{random.randint(0, 999999):06d}")
                conn.recv()
            conn.close()
        except (OSError, ConnectionError):
            print(f"  connection {i + 1}: refused/closed by server")
        time.sleep(0.05)


def flood(args):
    print("DoS flood: 3000 PING messages as fast as possible...")
    conn = login(args)
    try:
        for i in range(3000):
            conn.send("PING", t=float(i))
    except OSError:
        print("  server closed the connection")
    conn.close()


def movespam(args):
    print("Move-spam bot: 600 random MOVE messages...")
    conn = login(args)
    conn.send("FIND_MATCH", mode="ai", difficulty="easy")
    try:
        for _ in range(600):
            conn.send("MOVE", cell=random.randint(-3, 12))
            time.sleep(0.005)
    except OSError:
        print("  server closed the connection")
    conn.close()


def oversized(args):
    print("Oversized/malformed: sending garbage and 40 KB messages...")
    conn = login(args)
    try:
        for _ in range(12):
            conn.sock.sendall(b"{" + b"A" * 40000 + b"\n")
            time.sleep(0.1)
    except OSError:
        print("  server closed the connection")
    conn.close()


def fuzz(args):
    print("Protocol fuzzing: probing unknown commands...")
    conn = login(args)
    try:
        for _ in range(60):
            conn.send(random.choice(["SHELL", "ADMIN", "GET", "DEBUG", "KICK", "STATS"]), arg="x" * 50)
            time.sleep(0.05)
    except OSError:
        print("  server closed the connection")
    conn.close()


ATTACKS = {"bruteforce": bruteforce, "flood": flood, "movespam": movespam, "oversized": oversized, "fuzz": fuzz}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("attack", choices=list(ATTACKS) + ["all"])
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--passcode", default="000000")
    ap.add_argument("--tls", action="store_true")
    args = ap.parse_args()
    for name in (ATTACKS if args.attack == "all" else [args.attack]):
        try:
            ATTACKS[name](args)
        except (OSError, ConnectionError) as e:
            print(f"  {name}: blocked ({e.__class__.__name__})")
        time.sleep(0.5)
    print("Done. Check admin.py option 3 or the server terminal for [IDS] ALERT lines.")


if __name__ == "__main__":
    main()
