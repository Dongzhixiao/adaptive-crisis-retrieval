import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "6"
import argparse
import csv
import hashlib
import json
import random
import re
import time
import unicodedata
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from transformers import AutoModel, AutoTokenizer
from threadpoolctl import threadpool_limits
from retrieval import candidates

ROOT = Path(__file__).resolve().parent
meta = json.loads((ROOT / "inputs.json").read_text())
PRE = Path(os.getenv("CRISIS_ENCODER", ROOT / "inputs/distilroberta-base"))
K = len(meta["classes"])
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(6)


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


mapping = dict(
    caution_and_advice=0,
    displaced_and_evacuations=1,
    infrastructure_and_utilities_damage=2,
    injured_or_dead_people=3,
    missing_and_found_people=4,
    not_humanitarian=5,
    requests_or_needs=6,
    donation_and_volunteering=7,
)


def canonical(t):
    return re.sub(r"\s+", " ", t).strip().casefold()


def strict(t):
    s = unicodedata.normalize("NFKC", t).casefold()
    s = re.sub(r"https?://\S+|www\.\S+|@\w+|\brt\b", " ", s)
    return " ".join(re.findall(r"[a-z0-9]+", s))


def source():
    out = []
    root = Path(os.environ.get("CRISIS_CORPUS", ROOT / "inputs/English_Corpus"))

    for split in ["train", "dev"]:
        for f in sorted(root.glob("*/" + split + ".jsonl")):
            for line in f.read_text(encoding="utf8").splitlines():
                try:
                    x = json.loads(line)
                except ValueError:
                    continue
                t = (x.get("text") or "").strip()
                if t and x.get("humAID_class") in meta["classes"]:
                    out.append(
                        dict(
                            text=t,
                            y=meta["classes"].index(x["humAID_class"]),
                            event=f.parent.name,
                            split=split,
                            id=str(x.get("tweet_id", "")),
                            hash=hashlib.sha256(canonical(t).encode()).hexdigest(),
                        )
                    )
    assert (
        hashlib.sha256(
            "".join(
                r["hash"] + str(r["y"]) + r["split"] + r["event"] for r in out
            ).encode()
        ).hexdigest()
        == meta["data_sha256"]
    )
    return out


def external(rows):
    file = Path(os.environ.get("CRISISBENCH_TEST", ROOT / "inputs/crisisbench.tsv"))
    if file_hash(file) != meta["external_sha256"]:
        raise ValueError("Unexpected external data")
    ids = {x["id"] for x in rows if x["id"].isdecimal()}
    texts = {canonical(x["text"]) for x in rows}
    keys = {strict(x["text"]) for x in rows}
    out = []
    seen = set()
    with file.open(encoding="utf-8-sig", newline="") as f:
        for x in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if x["source"] not in ("crisisnlp-cf", "crisisnlp-volunteers"):
                continue
            e = x["event"]
            if not re.match("^201[345]_", e) or not re.search(
                "earthquake|floods|typhoon|cyclone|hurricane", e
            ):
                continue
            e = re.sub("-(hagupit|pam)$", "", e)
            label = x["class_label"]
            if label not in mapping:
                continue
            t = x["text"].strip()
            key = strict(t)
            if (
                x["id"] in ids
                or canonical(t) in texts
                or key in keys
                or not key
                or key in seen
            ):
                continue
            seen.add(key)
            out.append(dict(text=t, y=mapping[label], event=e))
    assert len(out) == 4008 and len({r["event"] for r in out}) == 9
    return out


def split(rows, protocol, event):
    if protocol == "loeo" and event not in {r["event"] for r in rows}:
        raise ValueError("LOEO requires an --event matching an audited event name.")
    test = [
        i
        for i, r in enumerate(rows)
        if (r["split"] == "dev" if protocol == "within" else r["event"] == event)
    ]
    candidate = [
        i
        for i, r in enumerate(rows)
        if (r["split"] == "train" if protocol == "within" else r["event"] != event)
    ]
    test_hash = {rows[i]["hash"] for i in test}
    seen = set()
    keep = []
    for i in candidate:
        h = rows[i]["hash"]
        if h in seen or h in test_hash:
            continue
        seen.add(h)
        keep.append(i)
    fit, cal = train_test_split(
        keep, test_size=0.15, random_state=1234, stratify=[rows[i]["y"] for i in keep]
    )
    fs, cs, ts = ({rows[i]["hash"] for i in ix} for ix in [fit, cal, test])
    assert not fs & cs and not fs & ts and not cs & ts
    if protocol == "loeo":
        assert all(rows[i]["event"] != event for i in fit + cal)
    return np.array(fit), np.array(cal), np.array(test), len(candidate) - len(keep)


def model(bitfit=True):
    m = AutoModel.from_pretrained(
        PRE, local_files_only=True, add_pooling_layer=False, attn_implementation="sdpa"
    ).to(DEVICE)
    for n, p in m.named_parameters():
        p.requires_grad = ("bias" in n) if bitfit else True
    return m


class Projection(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 128))

    def forward(self, x):
        return self.net(x)


def supcon(z, y):
    sim = z.float() @ z.float().T / 0.07
    eye = torch.eye(len(z), device=z.device, dtype=torch.bool)
    pos = y[:, None].eq(y[None, :]) & ~eye
    logits = sim.masked_fill(eye, float("-inf"))
    logp = sim - torch.logsumexp(logits, dim=1, keepdim=True)
    valid = pos.sum(1) > 0
    return -((logp * pos).sum(1)[valid] / pos.sum(1)[valid]).mean()


def pooled(m, b):
    h = m(**b).last_hidden_state.float()
    mask = b["attention_mask"].unsqueeze(-1).float()
    return F.normalize((h * mask).sum(1) / mask.sum(1).clamp(min=1), dim=1)


def batch(tokens, ix):
    return {k: v[ix].to(DEVICE) for k, v in tokens.items()}


DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def train(tokens, y, fit, seed, objective):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(seed)
    m = model(bitfit=objective != "full")
    projection = Projection().to(DEVICE) if objective == "projection" else None
    if projection is not None:
        head = nn.Linear(128, K).to(DEVICE)
    else:
        head = (Projection() if objective == "supcon" else nn.Linear(768, K)).to(DEVICE)
    params = (
        [p for p in m.parameters() if p.requires_grad]
        + ([] if projection is None else list(projection.parameters()))
        + list(head.parameters())
    )
    learning_rate = 2e-5 if objective == "full" else 0.0002
    opt = torch.optim.AdamW(params, lr=learning_rate, weight_decay=0.00001)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=DEVICE == "cuda" and DTYPE == torch.float16
    )
    rng = np.random.RandomState(seed)
    pools = [fit[y[fit] == c] for c in range(K)]
    pools = [p for p in pools if len(p)]
    logs = []
    t = time.perf_counter()
    for ep in range(2):
        m.train()
        head.train()
        losses = []
        for step in range(150):
            ix = np.concatenate(
                [
                    rng.choice(p, min(64 // len(pools), len(p)), replace=False)
                    for p in pools
                ]
            )
            rng.shuffle(ix)

            b = batch(tokens, ix)
            length = int(b["attention_mask"].sum(1).max())
            b = {k: v[:, :length] for k, v in b.items()}
            with torch.autocast("cuda", dtype=DTYPE, enabled=DEVICE == "cuda"):
                v = pooled(m, b)
                if projection is not None:
                    v = F.normalize(projection(v).float(), dim=1)
                z = head(v)
                loss = (
                    supcon(
                        F.normalize(z.float(), dim=1),
                        torch.as_tensor(y[ix], device=DEVICE),
                    )
                    if objective == "supcon"
                    else F.cross_entropy(
                        z.float(), torch.as_tensor(y[ix], device=DEVICE)
                    )
                )
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.detach()))
        logs.append(float(np.mean(losses)))
        print(
            f"{objective} seed={seed} epoch={ep + 1} loss={logs[-1]:.5f} sec={time.perf_counter() - t:.1f}",
            flush=True,
        )
    return (
        m,
        projection if projection is not None else head,
        dict(
            parameters=sum(p.numel() for p in params),
            training_seconds=time.perf_counter() - t,
            steps=300,
            learning_rate=learning_rate,
            peak_allocated_bytes=torch.cuda.max_memory_allocated()
            if DEVICE == "cuda"
            else np.nan,
        ),
    )


@torch.inference_mode()
def encode(m, head, tokens, objective="frozen"):
    m.eval()
    if head is not None:
        head.eval()
    out = []
    for start in range(0, len(tokens["input_ids"]), 128):
        ix = np.arange(start, min(start + 128, len(tokens["input_ids"])))
        b = batch(tokens, ix)
        length = int(b["attention_mask"].sum(1).max())
        b = {k: v[:, :length] for k, v in b.items()}
        with torch.autocast("cuda", dtype=DTYPE, enabled=DEVICE == "cuda"):
            v = pooled(m, b)
            if objective in ("supcon", "projection"):
                v = F.normalize(head(v).float(), dim=1)
        out.append(v.cpu().numpy().astype("float32"))
    return np.concatenate(out)


def thresholds(p, y):
    ts = np.ones(K)
    for c in range(K):
        if not np.any(y == c):
            continue
        best = -1
        for t in np.linspace(0.05, 0.98, 40):
            pred = p[:, c] >= t
            tp = np.sum(pred & (y == c))
            fp = np.sum(pred & (y != c))
            fn = np.sum(~pred & (y == c))
            f = 2 * tp / max(1, 2 * tp + fp + fn)
            if f > best:
                best = f
                ts[c] = t
    return ts


def decision(p, ts):
    primary = (p / ts).argmax(1)
    raw = p.copy()
    raw[np.arange(len(p)), primary] = -1
    order = np.argsort(-raw, axis=1, kind="stable")
    level = np.searchsorted(np.arange(101) / 100, raw.max(1), side="right") - 1
    return np.stack([primary, order[:, 0], order[:, 1], level]).astype("uint8")


def calculate(v, y, fit, cal, query, truth, groups, method):
    db = v[fit]
    clf = LogisticRegression(C=4, max_iter=3000, solver="lbfgs").fit(db, y[fit])
    pc = clf.predict_proba(v[cal])
    pq = clf.predict_proba(query)
    ts = thresholds(pc, y[cal])
    result = dict(truth=truth.astype("uint8"), group=groups, query=decision(pq, ts))
    for tag, values, prob in [("cal", v[cal], pc), ("query", query, pq)]:
        if tag == "cal" and method != "supcon":
            continue
        tops = []
        maxima = []
        for j in range(0, len(values), 256):
            chunk = values[j : j + 256]
            if method == "supcon":
                cosine, _, top = candidates(chunk, db, y[fit], K)
                maxima.append(cosine)
            else:
                top = y[fit][np.argsort(-(chunk @ db.T), axis=1, kind="stable")[:, :5]]
            if tag == "cal":
                top = y[fit][np.argpartition(-(chunk @ db.T), 4, axis=1)[:, :5]]
            tops.append(top)
        result[tag + "_top"] = np.vstack(tops).astype("uint8")
        if method == "supcon":
            lp = np.rint(np.log(prob) * 1000)
            assert np.isfinite(lp).all() and lp.min() >= -32768
            result[tag + "_log"] = lp.astype("int16")
            result[tag + "_cos"] = np.rint(
                np.vstack(maxima).astype(float) * 10000
            ).astype("int16")
            result[tag] = decision(prob, ts)
    if method == "supcon":
        result["cal_truth"] = y[cal].astype("uint8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--event", nargs="+")
    parser.add_argument(
        "--seed", nargs="+", type=int, choices=range(3), default=range(3)
    )
    args = parser.parse_args()
    rows = source()
    assert len(rows) == len({r["hash"] for r in rows}) == 16851
    for name, digest in meta["model"].items():
        if file_hash(PRE / name) != digest:
            raise ValueError(name)
    y = np.array([r["y"] for r in rows])
    events = np.array([r["event"] for r in rows])
    names = sorted(set(events)) + ["time", "external"]
    selected = args.event or names
    if not set(selected) <= set(names):
        parser.error(str(names))
    tokenizer = AutoTokenizer.from_pretrained(PRE, local_files_only=True)

    def tokens(items):
        return tokenizer(
            [r["text"] for r in items],
            truncation=True,
            max_length=128,
            padding="max_length",
            return_tensors="pt",
        )

    T = tokens(rows)
    if "external" in selected:
        other = external(rows)
        X = tokens(other)
    dest = ROOT / "runs"
    dest.mkdir(exist_ok=True)
    for name in selected:
        if name == "time":
            q = np.flatnonzero(np.char.endswith(events, "2019"))
            src = np.flatnonzero(~np.char.endswith(events, "2019"))
            fit, cal = train_test_split(
                src, test_size=0.15, random_state=1234, stratify=y[src]
            )
        else:
            fit, cal, q, _ = split(
                rows, "within" if name == "external" else "loeo", name
            )
        if name == "external":
            truth = np.array([r["y"] for r in other])
            groups = np.array([r["event"] for r in other])
        else:
            truth = y[q]
            groups = events[q]
            assert not set(groups) & set(events[np.r_[fit, cal]])
        for seed in args.seed:
            for method in (
                ["supcon"]
                if name in ["time", "external"]
                else ["supcon", "ce", "projection", "full"]
            ):
                file = dest / f"{name}.{seed}.{method}.npz"
                if file.exists():
                    continue
                print(file.name, flush=True)
                if DEVICE == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                m, h, stats = train(T, y, fit, seed, method)
                v = encode(m, h, T, method)
                query = encode(m, h, X, method) if name == "external" else v[q]
                del m, h
                with threadpool_limits(limits=1, user_api="blas"):
                    result = calculate(v, y, fit, cal, query, truth, groups, method)
                if name == "external":
                    result["source_labels"] = y[np.r_[fit, cal]].astype("uint8")
                tmp = file.with_suffix(".partial")
                with tmp.open("wb") as f:
                    np.savez_compressed(f, **result, **stats)
                tmp.replace(file)


if __name__ == "__main__":
    main()
