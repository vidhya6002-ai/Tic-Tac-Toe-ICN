"""Network Intrusion Detection System (IDS) using unsupervised anomaly detection.

IDEA (analogy): a security guard who has watched thousands of normal players
learns what "normal" looks like - how fast they send messages, how often they
mistype the passcode, how big their messages are. Anyone who behaves very
differently gets flagged, even for an attack the guard has never seen before.

Models compared in train_ids.py (all scikit-learn, all trained on NORMAL traffic only):
  * Isolation Forest     - random trees; points isolated in few splits are anomalies
  * One-Class SVM        - learns a boundary around normal points
  * Local Outlier Factor - compares a point's density with its nearest neighbours
The best one on a validation set is saved to ids_model.joblib and used by the server.

Features are measured PER TCP CONNECTION by the server (see ConnStats):
"""
import collections
import math
import os
import threading
import time

FEATURES = [
    "msg_rate",          # messages per second over the connection's life
    "max_burst_1s",      # most messages seen inside any 1-second window
    "failed_logins",     # wrong passcode / password attempts
    "invalid_ratio",     # share of messages the server rejected (bad move, unknown type, malformed)
    "mean_msg_bytes",    # average message size
    "max_msg_bytes",     # largest message size
    "chat_per_min",      # chat messages per minute
    "conns_from_ip_60s", # TCP connections opened from the same IP in the last 60 s
]

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ids_model.joblib")
SCORE_EVERY = 10                     # score a connection every N messages (and on disconnect)


class ConnStats:
    """Running per-connection statistics -> feature vector."""

    def __init__(self, ip, conns_from_ip, t0=None):
        self.ip = ip
        self.t0 = time.time() if t0 is None else t0
        self.conns_from_ip = conns_from_ip
        self.n = 0
        self.invalid = 0
        self.failed_logins = 0
        self.chats = 0
        self.bytes_total = 0
        self.max_bytes = 0
        self.window = collections.deque()   # timestamps in the last 1 s
        self.max_burst = 0

    def record(self, msg_type, size, now=None):
        now = time.time() if now is None else now
        self.n += 1
        self.bytes_total += size
        self.max_bytes = max(self.max_bytes, size)
        self.chats += msg_type == "CHAT"
        self.window.append(now)
        while self.window and now - self.window[0] > 1.0:
            self.window.popleft()
        self.max_burst = max(self.max_burst, len(self.window))

    def features(self, now=None):
        now = time.time() if now is None else now
        duration = max(now - self.t0, 1.0)
        n = max(self.n, 1)
        return [self.n / duration, self.max_burst, self.failed_logins, self.invalid / n,
                self.bytes_total / n, self.max_bytes, 60 * self.chats / duration, self.conns_from_ip]


class IPTracker:
    """Counts TCP connections per source IP in a sliding 60-second window."""

    def __init__(self, window=60):
        self.window = window
        self.seen = collections.defaultdict(collections.deque)
        self.lock = threading.Lock()

    def register(self, ip, now=None):
        now = time.time() if now is None else now
        with self.lock:
            q = self.seen[ip]
            q.append(now)
            while q and now - q[0] > self.window:
                q.popleft()
            return len(q)


def transform(rows):
    """log(1+x): rates and sizes span orders of magnitude; this spreads them out evenly."""
    return [[math.log1p(max(v, 0.0)) for v in row] for row in rows]


class IDSModel:
    def __init__(self, name, pipeline, threshold, normal_p99):
        self.name, self.pipeline = name, pipeline
        self.threshold, self.normal_p99 = threshold, normal_p99

    def score(self, features):
        """Higher = more normal. Below `threshold` = anomaly."""
        return float(self.pipeline.decision_function(transform([features]))[0])

    def is_anomaly(self, features):
        return self.score(features) < self.threshold

    def reasons(self, features):
        """Explain an alert: which features are far above what normal players ever do."""
        out = []
        for name, value, p99 in zip(FEATURES, features, self.normal_p99):
            if value > 0 and value > p99 and value >= p99 * 1.2:
                out.append((value / p99 if p99 else math.inf, f"{name}={value:.3g} (normal <= {p99:.3g})"))
        return [text for _, text in sorted(out, reverse=True)[:3]] or ["unusual combination of features"]

    def save(self, path=MODEL_PATH):
        import joblib
        joblib.dump({"name": self.name, "pipeline": self.pipeline, "threshold": self.threshold,
                     "normal_p99": self.normal_p99, "features": FEATURES}, path)

    @classmethod
    def load(cls, path=MODEL_PATH):
        import joblib
        d = joblib.load(path)
        if d["features"] != FEATURES:
            raise ValueError("ids_model.joblib was trained with different features - retrain it")
        return cls(d["name"], d["pipeline"], d["threshold"], d["normal_p99"])
