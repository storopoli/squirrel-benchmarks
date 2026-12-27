#!/usr/bin/env python3
"""Download the Stan programs, data and reference draws from posteriordb.
usage: python3 fetch.py [work dir, default ./work] [index.tsv, default posteriors.tsv]
Files that are already there are not downloaded again, so a run that failed can be repeated."""
import concurrent.futures as cf, io, os, sys, time, urllib.request, urllib.error, zipfile, json
COMMIT = "91027f9cdd13b7e76283fec3f2898f59d4b83ec4"
BASE = f"https://raw.githubusercontent.com/stan-dev/posteriordb/{COMMIT}/posterior_database/"
HERE = os.path.dirname(os.path.abspath(__file__)); WORK = sys.argv[1] if len(sys.argv) > 1 else "work"
INDEX = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "posteriors.tsv")
def get(path):
    for wait in (2, 5, 15, 30, 60, None):                # the server refuses if there are too many requests
        try: return urllib.request.urlopen(BASE + path, timeout=60).read()
        except OSError as e:
            if wait is None or getattr(e, "code", None) == 404: raise
            time.sleep(wait)
def unzip(b): z = zipfile.ZipFile(io.BytesIO(b)); return z.read(z.namelist()[0])
def save(path, content):
    path = os.path.join(WORK, path)
    if os.path.exists(path): return
    b = content()
    with open(path + ".part", "wb") as f: f.write(b)
    os.replace(path + ".part", path)
def one(line):
    name, model, group = line.rstrip("\n").split("\t")
    info = json.loads(get(f"posteriors/{name}.json"))
    save(f"data/{name}.data.json", lambda: unzip(get(f"data/data/{info['data_name']}.json.zip")))
    save(f"models/{model}.stan", lambda: get(f"models/stan/{model}.stan"))
    if group == "main": save(f"reference/{name}.json", lambda: unzip(get(f"reference_posteriors/draws/draws/{info['reference_posterior_name']}.json.zip")))
    return name
if __name__ == "__main__":
    for d in ("data", "models", "reference"): os.makedirs(os.path.join(WORK, d), exist_ok=True)
    with cf.ThreadPoolExecutor(8) as ex: done = list(ex.map(one, open(INDEX)))
    print(f"{len(done)} posteriors in {WORK}")
