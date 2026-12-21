"""Tables for the comparison page from compare_branching.py's data.json.

    .venv/Scripts/python.exe scripts/comparison_tables.py output/vergleich_alle \
        --plausibility output/plausibility/plausibility.json

Writes <dir>/tables/*.json, each {rows, meta}: the rows a chart draws, plus the
code of the scripts and the run settings, so every number can be traced back.
Columns ``history``/``frequency``/``random``/``bpic`` hold the runs with the
history model, the frequency model, the uniform stub and the historical log
(a mode that was not simulated is left out). With ``--plausibility`` the
results of scripts/probe_branching.py are added (plausi_*.json).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent
ALL_SOURCES = {"history": "history", "frequency": "frequency", "random": "random",
               "bpic": "BPIC 2017"}
MODELS = ("history", "frequency", "random")
METRICS = [  # id, label, key in data.json summary
    ("activity_tvd", "Abweichung der Aktivitätsverteilung vom echten Log (TVD)",
     "activity TVD vs BPIC 2017"),
    ("events_per_case", "Abgeschlossene Ereignisse pro Fall", "events/case"),
    ("variants_per_case", "Verschiedene Abläufe pro Fall", "variants/case"),
    ("variants", "Verschiedene Abläufe", "variants"),
    ("ends_pending", "Endet bewilligt (A_Pending)", "ends A_Pending"),
    ("ends_denied", "Endet abgelehnt (A_Denied)", "ends A_Denied"),
    ("ends_cancelled", "Endet storniert (A_Cancelled)", "ends A_Cancelled"),
    ("offers_per_case", "Angebote pro Fall (O_Create Offer)", "offers/case (O_Create Offer)"),
    ("multi_offer", "Fälle mit mehr als einem Angebot", "cases with >1 offer"),
    ("validate_per_case", "W_Validate application pro Fall", "W_Validate application/case"),
    ("incomplete_per_case", "A_Incomplete pro Fall", "A_Incomplete/case"),
    ("returned_share", "Fälle mit O_Returned", "cases with O_Returned"),
    ("call_incomplete_share", "Fälle mit W_Call incomplete files",
     "cases with W_Call incomplete files"),
    ("duration_median", "Falldauer Median (Tage)", "duration median (days)"),
    ("cases", "Fälle", "cases"),
]


def plausibility_tables(path: Path) -> tuple[dict, list]:
    d = json.loads(path.read_text(encoding="utf-8"))
    m = d["meta"]
    meta = [
        {"label": "probe_branching.py", "type": "code", "lang": "python",
         "value": (HERE / "probe_branching.py").read_text(encoding="utf-8")},
        {"label": "comparison_tables.py", "type": "code", "lang": "python",
         "value": Path(__file__).read_text(encoding="utf-8")},
        {"label": "Aufruf", "value": "scripts/probe_branching.py"},
        {"label": "Modelle", "value": f"trainiert auf {m['train_cases']} Trainingsfällen "
                                      f"(Split-Seed {m['split_seed']}), {m['config']}"},
        {"label": "Vergleich", "value": f"echte Fälle: {m['reference']} "
                                        f"({m['reference_cases']} Fälle), mindestens "
                                        f"{m['min_support']} Fälle je Verlauf"},
        {"label": "Input", "value": f"{m['bpmn']} (sha256 {m['bpmn_sha256'][:12]}), "
                                    f"{m['log']} (sha256 {m['log_sha256'][:12]})"},
        {"label": "Erzeugt", "value": m["created"]},
    ]
    scen, branches = [], []
    for i, s in enumerate(d["scenarios"], 1):
        sid = f"S{i:02d}"
        closest = min(MODELS, key=s["tvd"].get)
        scen.append({"scenario": sid, "gateway": s["gateway"], "pick": s["pick"],
                     "history_text": s["history_text"], "history_length": s["history_length"],
                     "last": s["history"][-1] if s["history"] else "(Start)",
                     "real_cases": s["real_cases"], "closest": closest,
                     **{f"tvd_{m}": s["tvd"][m] for m in MODELS}})
        for b in s["branches"]:
            branches.append({"scenario": sid, "gateway": s["gateway"], "branch": b["name"],
                             "key": b["key"], "real": b["real"], "real_n": b["real_n"],
                             **{m: b[m] for m in MODELS}})
    overall = [{"gateway": g, **r} for g, r in d["overall"].items()]
    return {"plausi_szenarien": scen, "plausi_zweige": branches, "plausi_gesamt": overall}, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default="output/vergleich_alle")
    ap.add_argument("--plausibility", help="plausibility.json from scripts/probe_branching.py")
    args = ap.parse_args()
    folder = Path(args.folder)
    d = json.loads((folder / "data.json").read_text(encoding="utf-8"))
    m = d["meta"]
    SOURCES = {c: src for c, src in ALL_SOURCES.items() if src in d["summary"]}
    meta = [
        {"label": "compare_branching.py", "type": "code", "lang": "python",
         "value": (HERE / "compare_branching.py").read_text(encoding="utf-8")},
        {"label": "comparison_tables.py", "type": "code", "lang": "python",
         "value": Path(__file__).read_text(encoding="utf-8")},
        {"label": "Aufruf", "value": f"scripts/compare_branching.py --modes {' '.join(m['modes'])} "
                                     f"--cases {m['cases']} --seed {m['seed']}"},
        {"label": "Input", "value": f"{m['bpmn']} (sha256 {m['bpmn_sha256'][:12]}), "
                                    f"{m['log']} (sha256 {m['log_sha256'][:12]})"},
        {"label": "Simulationsstart", "value": m["start"]},
        {"label": "Erzeugt", "value": m["created"]},
    ]
    s = d["summary"]
    tables = {
        "kennzahlen": [{"metric": i, "label": label,
                        **{c: s[src].get(key) for c, src in SOURCES.items()}}
                       for i, label, key in METRICS],
        "aktivitaeten": sorted(
            ({"activity": a, **{c: d["activities"][src].get(a, 0.0)
                                for c, src in SOURCES.items()}}
             for a in d["activities"]["BPIC 2017"]),
            key=lambda r: -r["bpic"]),
    }
    rows = []
    for g, t in d["gateways"].items():
        totals = {c: sum(t["counts"][src].values()) for c, src in SOURCES.items()}
        for b in t["branches"]:
            row = {"gateway": g, "branch": b["name"], "key": b["key"]}
            for c, src in SOURCES.items():
                n = t["counts"][src][b["key"]]
                row[f"{c}_n"] = n
                row[c] = n / totals[c] if totals[c] else None
                row[f"{c}_per_case"] = n / t["cases"][src]
            rows.append(row)
    tables["zweige"] = rows
    lengths = {c: {int(k): v for k, v in d["details"][src]["trace_length"].items()}
               for c, src in SOURCES.items()}
    cases = {c: sum(v.values()) for c, v in lengths.items()}
    top = max(max(v) for v in lengths.values())
    tables["laengen"] = [{"events": n, **{c: lengths[c].get(n, 0) / cases[c] for c in SOURCES}}
                         for n in range(min(min(v) for v in lengths.values()), min(top, 45) + 1)]

    metas = {name: meta for name in tables}
    if args.plausibility:
        extra, pmeta = plausibility_tables(Path(args.plausibility))
        tables.update(extra)
        metas.update({name: pmeta for name in extra})

    out = folder / "tables"
    out.mkdir(exist_ok=True)
    for name, rows in tables.items():
        (out / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": metas[name]},
                                                     ensure_ascii=False), encoding="utf-8")
        print(out / f"{name}.json", len(rows), "rows")


if __name__ == "__main__":
    main()
