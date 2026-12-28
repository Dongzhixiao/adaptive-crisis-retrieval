import argparse
import io
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from retrieval import alternatives, learn, threshold

ROOT = Path(__file__).resolve().parent
METRICS = ["P", "Hit", "R"]
MODELS = ["supcon", "ce", "projection", "full"]
CONTROLS = ["global", "quota", "prob"]


def score(truth, primary, returned, backup):
    failed = truth != primary
    outside = failed & (truth != backup)
    match = returned == truth[:, None]
    cumulative = np.maximum.accumulate(match[failed], axis=1)
    hit = match.any(1)
    ranks = cumulative.mean(0) if failed.any() else np.full(5, np.nan)
    return dict(
        P=match.mean(),
        Hit=hit.mean(),
        R=ranks[-1],
        n=len(truth),
        errors=failed.sum(),
        recovered=hit[failed].sum(),
        outside=outside.sum(),
        recovered_outside=hit[outside].sum(),
        fifth=(cumulative[:, 4] & ~cumulative[:, 3]).sum(),
        yieldE=match[failed].sum() / failed.sum() if failed.any() else np.nan,
        breadth=(
            np.sum(np.diff(np.sort(returned, axis=1), axis=1) != 0, axis=1) > 1
        ).mean(),
        **{f"R{i + 1}": r for i, r in enumerate(ranks)},
    )


def macro(truth, pred):
    return np.mean(
        [
            2
            * ((truth == k) & (pred == k)).sum()
            / ((truth == k).sum() + (pred == k).sum())
            for k in np.unique(truth)
        ]
    )


def quota(choice, t, nearest):
    primary, backup, _, v = choice

    def tail(x):
        return np.bincount(x, minlength=101)[::-1].cumsum()[::-1]

    correct = primary == t
    gain = tail(v[backup == t])
    matches = 5 * correct.sum() + gain - tail(v[correct])
    hits = correct.sum() + gain
    feasible = matches >= (nearest == t[:, None]).sum()
    keys = (
        (-matches, -hits, -feasible.astype(int))
        if feasible.any()
        else (-hits, -matches)
    )
    return np.lexsort((np.arange(101), *keys))[0]


def assignments(t, split):
    ids = np.arange(len(t))
    yield 0, ids, ids
    if split:
        for i in range(5):
            rng = np.random.default_rng(4101 + i)
            ids = np.concatenate(
                [rng.permutation(np.flatnonzero(t == c)) for c in np.unique(t)]
            )
            a, b = np.sort(ids[::2]), np.sort(ids[1::2])
            assert not np.intersect1d(a, b).size
            yield 2 * i + 1, a, b
            yield 2 * i + 2, b, a


def allocate(a, split):
    def matrix(tag):
        return np.stack([a[tag + "_log"] / 1000, a[tag + "_cos"] / 700], axis=2)

    C, Q = matrix("cal"), matrix("query")
    t = a["cal_truth"]
    p, b, third, v = a["query"]
    for rep, A, B in assignments(t, split):
        w = learn(C[A], t[A])
        nearest = a["cal_top"][B]
        primary = a["cal"][0, B]
        k = quota(a["cal"][:, B], t[B], nearest)
        base = np.repeat(p[:, None], 5, axis=1)
        raw = base.copy()
        raw[v >= k, 4] = b[v >= k]
        yield rep, "global", a["query_top"], [np.nan] * 3
        yield rep, "quota", raw, [np.nan, np.nan, k / 100]
        specs = [
            ("fusion", w, 4),
            ("single", w, 1),
            ("prob", [1.0, 0.0], 4),
            ("equal", [1.0, 1.0], 4),
        ]
        if rep == 0:
            fixed = base.copy()
            fixed[:, 3], fixed[:, 4] = b, third
            yield rep, "three", fixed, [np.nan] * 3
            specs.append(("sim", [0.0, 1.0], 4))
        for name, W, limit in specs:
            cut = threshold(C[B] @ W, primary, t[B], nearest, limit)
            cats, z = alternatives(Q @ W, p)
            mask = z[:, :limit] >= cut
            i, j = np.nonzero(mask)
            labels = base.copy()
            labels[i, 5 - mask.sum(1)[i] + j] = cats[i, j]
            yield rep, name, labels, [*W, cut]


def compare(x, seed=721):
    x = np.asarray(x, dtype=float)
    draw = np.random.default_rng(seed).choice(x, (50000, len(x))).mean(1)
    vals = x[np.abs(x) >= 1e-12]
    ranks = np.rint(2 * rankdata(np.abs(vals))).astype(int)
    counts = np.zeros(ranks.sum() + 1, dtype=np.int64)
    counts[0] = 1
    for rank in ranks:
        counts[rank:] += counts[:-rank].copy()
    tail = min(ranks[vals > 0].sum(), ranks[vals < 0].sum())
    return dict(
        diff=x.mean(),
        low=np.quantile(draw, 0.025),
        high=np.quantile(draw, 0.975),
        win=(x > 1e-12).sum(),
        tie=(abs(x) < 1e-12).sum(),
        n=len(vals),
        W=tail / 2,
        p=min(1.0, 2 * counts[: tail + 1].sum() / 2 ** len(ranks)),
    )


def summarize(enc, runs, params, out):
    def save(name, df):
        df.to_csv(out / (name + ".csv"))

    e = pd.DataFrame(enc)
    save("training", e)
    measures = ["F", "P", "Hit"]
    em = e.groupby(["model", "event"])[measures].mean()
    costs = e.groupby("model")[["parameters", "seconds", "GiB", "dimension"]].median()
    models = costs.join(em.groupby(level=0).mean())
    save("encoders", models)
    save("reductions", 100 * (1 - costs.loc["supcon"] / costs.loc["full"]))
    print(models.round(5))
    r = pd.DataFrame(runs)
    save("runs", r)
    save("settings", pd.DataFrame(params))
    by_event = r.groupby(["domain", "design", "rule", "event"]).mean(numeric_only=True)
    save("events", by_event)
    mean = by_event.groupby(level=[0, 1, 2]).mean()
    save("means", mean)
    print(mean[METRICS].round(5).to_string())
    assignments = (
        r.groupby(["domain", "design", "rule", "rep", "event"])[METRICS]
        .mean()
        .groupby(level=[0, 1, 2, 3])
        .mean()
    )
    save("assignments", assignments)
    base = by_event.loc["loeo", "shared"]
    tests = []
    for ctrl in CONTROLS:
        for metric in METRICS:
            tests.append(
                dict(
                    control=ctrl,
                    metric=metric,
                    **compare(base.loc["fusion", metric] - base.loc[ctrl, metric]),
                )
            )
    tests = pd.DataFrame(tests).sort_values("p")
    tests["holm"] = (tests.p * np.arange(len(tests), 0, -1)).cummax().clip(upper=1)
    save("tests", tests)
    contrasts = []
    for design in ("shared", "split"):
        g = by_event.loc["loeo", design]
        for ctrl in ("quota", "single", "prob", "equal"):
            for metric in METRICS:
                contrasts.append(
                    dict(
                        design=design,
                        control=ctrl,
                        metric=metric,
                        **compare(
                            g.loc["fusion", metric] - g.loc[ctrl, metric],
                            27 if ctrl == "single" and design == "shared" else 721,
                        ),
                    )
                )
    contrasts.append(
        dict(
            design="encoder",
            control="projection",
            metric="P",
            **compare(em.loc["supcon", "P"] - em.loc["projection", "P"], 971),
        )
    )
    save("contrasts", pd.DataFrame(contrasts).drop(columns=["p", "W"]))
    pooled = (
        r.query("design=='shared'")
        .groupby(["domain", "rule"])[
            ["n", "errors", "recovered", "outside", "recovered_outside", "fifth"]
        ]
        .sum()
    )
    pooled["accuracy"] = 1 - pooled.errors / pooled.n
    pooled["pooled_R"] = pooled.recovered / pooled.errors
    save("pooled", pooled)


def evaluate(files, load, out):
    enc = []
    runs = []
    params = []
    events = {f.split(".")[0] for f in files} - {"time", "external"}
    expected = {
        f"{name}.{seed}.{model}.npz"
        for name in events | {"time", "external"}
        for seed in range(3)
        for model in (MODELS if name in events else ["supcon"])
    }
    if len(events) != 19 or set(files) != expected:
        raise ValueError(f"Incomplete run set: {len(files)} of 234")
    out.mkdir(exist_ok=True, parents=True)
    for file in sorted(files):
        name, seed, model, _ = file.split(".")
        domain = name if name in ["external", "time"] else "loeo"
        a = load(file)
        truth = a["truth"]
        pred = a["query"][0]
        if domain == "loeo":
            match = a["query_top"] == truth[:, None]
            enc.append(
                dict(
                    event=name,
                    seed=int(seed),
                    model=model,
                    parameters=int(a["parameters"]),
                    seconds=float(a["training_seconds"]),
                    GiB=float(a["peak_allocated_bytes"]) / 2**30,
                    dimension=128 if model in ["supcon", "projection"] else 768,
                    F=macro(truth, pred),
                    P=match.mean(),
                    Hit=match.any(1).mean(),
                )
            )
        if model != "supcon":
            continue
        if domain == "external" and seed == "0":
            print(
                "Non-humanitarian fractions:",
                (a["source_labels"] == 5).mean(),
                (truth == 5).mean(),
            )
        groups = [(g, a["group"] == g) for g in np.unique(a["group"])]
        for rep, rule, returned, settings in allocate(a, domain == "loeo"):
            info = dict(
                domain=domain,
                seed=int(seed),
                design="split" if rep else "shared",
                rep=rep,
                rule=rule,
            )
            params.append(
                dict(
                    **info,
                    fold=name,
                    alpha=settings[0],
                    beta=settings[1],
                    cutoff=settings[2],
                )
            )
            for group, keep in groups:
                runs.append(
                    dict(
                        **info,
                        event=group,
                        **score(
                            truth[keep], pred[keep], returned[keep], a["query"][1, keep]
                        ),
                    )
                )
    summarize(enc, runs, params, out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.fresh:
            folder = ROOT / "runs"

            def read(path):
                with np.load(folder / path, allow_pickle=False) as f:
                    return dict(f)

            evaluate(
                [f.name for f in folder.glob("*.npz")], read, ROOT / "results/fresh"
            )
        else:
            with ZipFile(ROOT / "records.zip") as z:

                def read_record(path):
                    with np.load(io.BytesIO(z.read(path)), allow_pickle=False) as f:
                        return dict(f)

                evaluate(z.namelist(), read_record, ROOT / "results/reference")


if __name__ == "__main__":
    main()
