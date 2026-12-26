#!/usr/bin/env python3
"""Recompute quota-constrained macro F1 envelopes from the historical HAR_Math archive.

Usage:
    python envelope_audit.py HAR_Math_f2c0bfde.zip --out envelope_summary.csv

Inputs are existing aggregated confusion cells per arm/person/site/model seed, not
raw windows. Outputs contain aggregated summaries only. No network, GPU, training,
archive unpacking, or repository edits. Requires numpy.
"""
import argparse
import collections
import csv
import sys
import zipfile
from pathlib import Path
import numpy as np

ARMS = ("A", "L", "CE", "LS10")
SITES = ("HARTH", "back", "thigh", "MOT", "WISDM")
PAIRS = (("A", "CE"), ("A", "LS10"), ("L", "CE"))
METRICS = ("delta_f1", "delta_U", "minus_delta_R", "delta_tv")

def envelope(M):
    """All metrics in percentage points. Restrict to fixed supported class set."""
    M = np.asarray(M, dtype=int)
    assert M.shape == (5, 5) and np.all(M >= 0)
    n, q = M.sum(1), M.sum(0)
    assert np.all(n > 0), "This historical audit requires all five true classes."
    U = np.mean(200*np.minimum(n,q)/(n+q))
    F = np.mean(200*np.diag(M)/(n+q))
    assert U + 1e-10 >= F
    TV = 50*np.abs(n-q).sum()/n.sum()
    return np.array((F, U, F-U, TV)), (100*n/n.sum(), 100*q/n.sum(), 100*np.diag(M)/n)

def read_archive(path):
    records = {}
    proportions = {}
    with zipfile.ZipFile(path) as z:
        for f in z.namelist():
            if not ("/results/fits/" in f or "/results/wisdm/" in f):
                continue
            if not f.endswith(tuple(f"_{a}.csv" for a in ARMS)):
                continue
            for r in csv.DictReader(z.read(f).decode("utf-8").splitlines()):
                M = [[int(r[f"n{i}{j}"]) for j in range(5)] for i in range(5)]
                v, prop = envelope(M)
                assert abs(v[0]-float(r["F1"])) < 1e-6
                key = tuple(r[k] for k in ("site","outer","seed","person","arm"))
                assert key not in records
                records[key] = v
                proportions[key] = prop
    assert len(records) == 8448, len(records)  # 4 arms × 2112 fit-person-site pairs
    return records, proportions

def site_ok(observed, site):
    return observed in ("back","thigh") if site == "HARTH" else observed == site

def paired_matrix(records, site, a, b):
    grouped = collections.defaultdict(list)
    for key, v in records.items():
        if key[-1] != a or not site_ok(key[0], site):
            continue
        grouped[(key[3],key[2])].append(v-records[(*key[:4],b)])
    people = sorted({p for p,s in grouped})
    seeds = sorted({s for p,s in grouped})
    # Equal-weight outer fitted models and the two paired HARTH placements, within
    # person and seed. MotionSense has exactly one outer test fold/person.
    matrix = np.array([[np.mean(grouped[(p,s)],axis=0) for s in seeds] for p in people])
    assert len(seeds)==6 and np.isfinite(matrix).all()
    assert len(people)=={"HARTH":17,"back":17,"thigh":17,"MOT":24,"WISDM":48}[site]
    return matrix

def summarize(records):
    for site in SITES:
        for a,b in PAIRS:
            r = paired_matrix(records,site,a,b)
            N,S,_ = r.shape
            rng = np.random.default_rng(122626)
            people = rng.multinomial(N,np.ones(N)/N,size=15000)/N
            seeds = rng.multinomial(S,np.ones(S)/S,size=15000)/S
            draws = np.einsum("ip,psk,is->ik",people,r,seeds)
            mu = r.mean((0,1))
            lo,hi = np.quantile(draws,[.025,.975],axis=0)
            assert abs(mu[0]-mu[1]-mu[2]) < 1e-10
            row={"site":site,"comparison":f"{a}-{b}","people":N,"seeds":S}
            for j,name in enumerate(METRICS):
                row[name] = round(float(mu[j]),4)
                row[name+"_lo"] = round(float(lo[j]),4)
                row[name+"_hi"] = round(float(hi[j]),4)
            yield row

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive",type=Path)
    ap.add_argument("--out",type=Path,help="Write aggregate CSV; default stdout.")
    args=ap.parse_args()
    records,props=read_archive(args.archive)
    rows=list(summarize(records))
    # Original exploratory result independently reconstructed from the archived cells.
    assert abs(rows[0]["delta_f1"]-2.5855)<1e-4
    if args.out:
        with args.out.open("x",encoding="utf-8",newline="") as out:
            writer=csv.DictWriter(out,fieldnames=rows[0].keys())
            writer.writeheader();writer.writerows(rows)
    else:
        writer=csv.DictWriter(sys.stdout,fieldnames=rows[0].keys())
        writer.writeheader();writer.writerows(rows)
    for arm in ARMS:
        values=np.array([v for k,v in props.items() if k[-1]==arm and site_ok(k[0],"HARTH")])
        print("HARTH",arm,"true% / pred% / recall%",values.mean(0).round(3).tolist(),file=sys.stderr)

if __name__=="__main__":
    main()
