"""D6 addendum: the frozen v2 model (M6, what the live site serves) on the reserved test split.

Usage: uv run --frozen python scripts/final_test_v2.py
Reads  pipeline_v2.joblib (fit on train + val, settings chosen on validation only, scripts/compare_v2.py),
       pipeline.joblib (frozen M5, for the head-to-head), data/processed/{tracks_clean,test}.parquet.
Writes reports/d6_v2_summary.json, reports/d6_v2_results.csv.

DISCLOSED REUSE: the test split was first opened Nov 22 for M5 (scripts/final_test.py). This is its second
and last use, after v2's settings were fixed on validation (Nov 23-25). Nothing is tuned or selected here.
Same D3 protocol, same listeners (same seed), so M5's numbers reproduce d6_summary.json.

v2 uses each song's real genre tags. Same-artist held-out songs share those tags, so Recall@50 is inflated
for any tag model. To keep the claim honest we add B2 = "genre tags only" (cosine on tags + the same
popularity boost, no audio): if M6 beats B2, the audio features still add value on top of the tags.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_v2 import KIDS  # noqa: E402
from evaluate import (K, N_SEED, REP, SEED, CentroidRec, Data, PopularityRec, boot_ci,  # noqa: E402
                      make_song_episodes, paired, run_song, top_k)
from final_test import FrozenM5  # noqa: E402
from swipetape.model import taste_scores, unit  # noqa: E402


class FrozenV2:
    """pipeline_v2.joblib used as-is: its fitted SongEmbedder (labels) + tau/lam/pop_w."""
    complexity = 7

    def __init__(self, bundle):
        self.pipe, self.meta = bundle["pipeline"], bundle["metadata"]
        self.name = "M6 v2 (frozen, live)"
        rec = self.pipe.named_steps["rec"]
        self.tau, self.lam, self.pop_w = rec.tau, rec.lam, rec.pop_w

    def fit(self, tr):
        return self

    def prepare(self, d):
        return self.pipe.named_steps["embed"].transform(d.df), d.pop / 100

    def score(self, R, ep):
        E, pop = R
        return taste_scores(E, ep["like"], ep["dislike"], self.tau, self.lam) + self.pop_w * pop


class TagsOnly:
    """B2: cosine on multi-hot genre tags (max over likes) + the same popularity boost. No audio."""
    complexity = 2

    def __init__(self, pop_w):
        self.name, self.pop_w = "B2 Genre tags only", pop_w

    def fit(self, tr):
        self.vocab = sorted(set().union(*tr.df.genres.map(set)))
        return self

    def prepare(self, d):
        ix = {g: j for j, g in enumerate(self.vocab)}
        T = np.zeros((d.n, len(ix)))
        for i, gs in enumerate(d.df.genres):
            for g in gs:
                if g in ix:
                    T[i, ix[g]] = 1.0
        return unit(T), d.pop / 100

    def score(self, R, ep):
        T, pop = R
        return (T @ T[ep["like"]].T).max(1) + self.pop_w * pop


def main():
    v2b, m5b = joblib.load("pipeline_v2.joblib"), joblib.load("pipeline.joblib")
    v2, m5 = FrozenV2(v2b), FrozenM5(m5b)
    fit_df = pd.read_parquet("data/processed/tracks_clean.parquet")
    test_df = pd.read_parquet("data/processed/test.parquet")
    assert set(fit_df.split) == {"train", "val"} and set(test_df.split) == {"test"}
    assert not set(fit_df.primary_artist) & set(test_df.primary_artist), "artist leak into test"
    served = set(v2b["pipeline"].named_steps["rec"].meta_.track_id)
    assert not served & set(test_df.track_id), "a test track is in the v2 catalog"

    fit, te = Data(fit_df, "train+val"), Data(test_df, "test")
    models = [PopularityRec(), CentroidRec("M1 Cosine centroid (app)", 1), m5, TagsOnly(v2.pop_w), v2]
    for m in models:
        m.fit(fit)
    names = [m.name for m in models]

    eps = make_song_episodes(te, N_SEED, SEED, n_mixed=400)
    print(f"Test: {len(eps)} listeners, {te.n} tracks", flush=True)
    res = run_song(models, te, eps)
    by = {m: g.sort_values("episode") for m, g in res.groupby("model")}
    rng = np.random.default_rng(SEED)

    # playlist quality = what the app shows: top 10, seed artists excluded, max 2 per artist
    tags = te.df.genres.map(set).to_numpy()
    pop_med = float(np.median(te.pop))
    play = {}
    for m in models:
        R = m.prepare(te)
        agree, kids, ngen, cross, recs = [], [], [], [], []
        for ep in eps:
            pool = ~np.isin(te.artist, te.artist[np.concatenate([ep["like"], ep["dislike"]])])
            pk = top_k(m.score(R, ep), pool, te, K)
            liked = set().union(*tags[ep["like"]])
            agree.append(np.mean([bool(tags[i] & liked) for i in pk]))
            if not liked & KIDS:
                kids.append(np.mean([bool(tags[i] & KIDS) for i in pk]))
            ngen.append(len(set().union(*tags[pk])))
            cross.append(1 - np.isin(te.family[pk], ep["family"].split(" + ")).mean())
            recs.append(pk)
        recs = np.concatenate(recs)
        play[m.name] = dict(genre_agree=round(float(np.mean(agree)), 4), kids_rate=round(float(np.mean(kids)), 4),
                            n_genres_top10=round(float(np.mean(ngen)), 2),
                            cross_family_share=round(float(np.mean(cross)), 4),
                            rec_pop_median=float(np.median(te.pop[recs])),
                            share_below_catalog_median=round(float((te.pop[recs] < pop_med).mean()), 4),
                            coverage=round(len(np.unique(recs)) / te.n, 4))

    def summ(g):
        return dict(r50=round(g.r50.mean(), 4), r50_ci95=boot_ci(g.r50.to_numpy(), rng),
                    r10=round(g.r10.mean(), 4), hit10=round(g.hit10.mean(), 4),
                    r50_single=round(g[g.kind == "single"].r50.mean(), 4),
                    r50_mixed=round(g[g.kind == "mixed"].r50.mean(), 4),
                    r50_other_album=round(g.r50_other_album.mean(), 4),
                    both_tastes_served50=round(g[g.kind == "mixed"].both_served50.mean(), 4))

    test = {n: summ(by[n]) for n in names}
    r50 = lambda n: by[n].r50.to_numpy()
    comp = {"M6_vs_popularity": paired(r50(v2.name), r50("B1 Popularity"), rng),
            "M6_vs_M5": paired(r50(v2.name), r50(m5.name), rng),
            "M6_vs_tags_only": paired(r50(v2.name), r50("B2 Genre tags only"), rng),
            "M6_vs_app_centroid": paired(r50(v2.name), r50("M1 Cosine centroid (app)"), rng)}
    fam = {}
    for f, g in res[(res.kind == "single") & (res.model == v2.name)].groupby("family"):
        fam[f] = dict(n=len(g), r50=round(g.r50.mean(), 4), ci95=boot_ci(g.r50.to_numpy(), rng),
                      m5_r50=round(res[(res.kind == "single") & (res.model == m5.name) & (res.family == f)].r50.mean(), 4))

    d6 = json.loads((REP / "d6_summary.json").read_text())
    assert abs(test[m5.name]["r50"] - d6["test"][m5.name]["r50"]) < 1e-4, "M5 did not reproduce d6_summary.json"
    out = dict(note="Second (final) use of the test split; v2 settings fixed on validation beforehand.",
               artifact=dict(model=v2b["metadata"]["model"], built_at=v2b["metadata"]["built_at"],
                             git_commit=v2b["metadata"]["git_commit"], params=v2b["metadata"]["params"]),
               n_users=len(eps), test_tracks=te.n, catalog_pop_median=pop_med, test=test, paired=comp,
               playlist_top10=play, v2_by_family=fam,
               validation_v2=v2b["metadata"].get("v2_validation"))
    (REP / "d6_v2_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    res.round(5).to_csv(REP / "d6_v2_results.csv", index=False)
    for n in names:
        print(f"{n:<26} R@50={test[n]['r50']:.4f} {test[n]['r50_ci95']} otherAlbum={test[n]['r50_other_album']:.4f} | {play[n]}")
    for k, v in comp.items():
        print(" ", k, v)


if __name__ == "__main__":
    main()
