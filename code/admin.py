"""Admin console (Paper 1: admin role with a static password).

Run:  python admin.py 192.168.1.10
      python admin.py 127.0.0.1 --port 6000 --tls --password admin@123
"""
import argparse
import getpass
import json
import socket

from protocol import DEFAULT_PORT, Connection, client_tls_context


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--tls", action="store_true")
    ap.add_argument("--password")
    args = ap.parse_args()

    sock = socket.create_connection((args.host, args.port), timeout=5)
    if args.tls:
        sock = client_tls_context().wrap_socket(sock, server_hostname=args.host)
    conn = Connection(sock)
    conn.recv()                                            # AUTH_REQUIRED
    password = args.password or getpass.getpass("Admin password: ")
    conn.send("LOGIN", role="admin", password=password)
    reply = conn.recv()
    if reply["type"] != "ADMIN_OK":
        print("Login failed:", reply.get("reason"))
        return
    print("Logged in as admin.")

    while True:
        choice = input("\n[1] Server stats  [2] Broadcast message  [3] IDS alerts  [4] Quit > ").strip()
        if choice == "1":
            conn.send("STATS")
            s = conn.recv()
            print(f"Session passcode : {s['passcode']} (rotates in {s['passcode_expires_in']}s)")
            print(f"Online players   : {', '.join(s['online']) or '-'}")
            print(f"Waiting for match: {s['waiting'] or '-'}")
            print(f"Games played     : {s['games_played']}  (wins {s['wins']}, draws {s['draws']}, "
                  f"timeouts {s['timeouts']})  | total logins {s['total_connections']}")
            print(f"IDS              : {s['ids']['model']} ({s['ids']['mode']} mode), "
                  f"{len(s['ids']['alerts'])} alert(s) - option 3 for details")
            print("Active rooms     :")
            for r in s["rooms"]:
                print("   ", json.dumps(r))
            if not s["rooms"]:
                print("    none")
        elif choice == "2":
            conn.send("BROADCAST", text=input("Message: "))
            print(conn.recv().get("msg"))
        elif choice == "3":
            conn.send("STATS")
            ids = conn.recv()["ids"]
            print(f"Intrusion detection: model = {ids['model']}, mode = {ids['mode']}")
            print(f"Banned IPs: {', '.join(ids['banned']) or '-'}")
            if not ids["alerts"]:
                print("No alerts.")
            for a in ids["alerts"]:
                print(f"  [{a['time']}] {a['ip']}:{a['port']} ({a['name']})  score {a['score']}  -> {a['action']}")
                for r in a["reasons"]:
                    print(f"        - {r}")
        elif choice == "4":
            conn.send("QUIT")
            break
    conn.close()


if __name__ == "__main__":
    main()
