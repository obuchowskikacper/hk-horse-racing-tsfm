import re
from datetime import date

import pandas as pd
from bs4 import BeautifulSoup

from src.config import DATA_DIR

PL_DIR = DATA_DIR / "partynice"
RAW_HTML = PL_DIR / "raw" / "results_2026-11-11.html"
RAW_PDF = PL_DIR / "raw" / "programme_2026-11-11.pdf"
OUT_JSON = PL_DIR / "meeting_2026-11-11.json"
MEETING = date(2026, 11, 11)
FRACTIONS = {"¼": 0.25, "½": 0.5, "¾": 0.75}
SHORT_MARGINS = {"nos": 0.05, "kr. łeb": 0.1, "łeb": 0.2, "szy.": 0.3, "szyja": 0.3, "kr. szyja": 0.25}


def clean(t):
    return re.sub(r"\s+", " ", t.replace("\xa0", " ")).strip()


def key(name):
    return re.sub(r"[^a-ząćęłńóśźż]", "", name.lower())


def discipline(conditions, name):
    t = (conditions + " " + name).lower()
    if "przeszkod" in t:
        return "steeplechase"
    if "płot" in t:
        return "hurdle"
    return "flat"


def margin_lengths(tok):
    tok = tok.strip().rstrip(".")
    if tok in SHORT_MARGINS or tok + "." in SHORT_MARGINS:
        return SHORT_MARGINS.get(tok, SHORT_MARGINS.get(tok + "."))
    if tok.startswith("dal") or tok.startswith("daleko"):
        return 30.0  # "daleko" = distanced
    m = re.fullmatch(r"(\d*)([¼½¾]?)", tok)
    if not m or not (m.group(1) or m.group(2)):
        return None
    return float(m.group(1) or 0) + FRACTIONS.get(m.group(2), 0.0)


def parse_form(txt):
    out = []  # oldest first; pos None = did not finish
    m = re.search(r":\s*((?:\d+[ps]?|D)(?:-(?:\d+[ps]?|D))*)(?=\s|\(|$)", txt)
    if not m:
        return out
    for tok in m.group(1).split("-"):
        tok = tok.strip()
        if not tok:
            continue
        disc = "hurdle" if tok.endswith("p") else "steeplechase" if tok.endswith("s") else "flat"
        core = tok.rstrip("ps")
        pos = int(core) if core.isdigit() and int(core) > 0 else None  # 0 = did not finish, D = disqualified
        out.append({"pos": pos, "discipline": disc})
    return out


def parse_past_race(seg_html, horse):
    txt = clean(BeautifulSoup(seg_html, "lxml").get_text(" "))
    if not txt:
        return None
    m = re.match(r"(?P<place>.+?),?\s+(?P<d>\d{1,2})\.(?P<m>\d\d)\.(?P<y>\d\d)\s*\((?P<cat>[^)]*)\),?", txt)
    if not m:
        return None
    when = date(2000 + int(m["y"]), int(m["m"]), int(m["d"]))
    dist = re.search(r"\.\s*(\d{3,4})-(\d)?[’']?(\d\d)?", txt)
    names = re.split(r",\s*", txt[m.end():].split(" zł. ", 1)[-1].split(" Kc. ", 1)[-1])
    field = [n for n in names if re.search(r"\d", n)]  # entries look like "Name 57"
    pos = next((i + 1 for i, n in enumerate(field) if clean(horse).lower().replace("`", "") in n.lower().replace("`", "")), None)
    dnf = pos is not None and re.search(r"nie ukończył|zwolniony", field[pos - 1].lower()) is not None
    cat = m["cat"].lower()
    disc = "hurdle" if "płot" in cat else "steeplechase" if "stipl" in cat or "przesz" in cat else "flat"
    return {"date": when, "track": clean(m["place"]), "category": m["cat"], "discipline": disc,
            "distance": int(dist.group(1)) if dist else None, "pos": None if dnf else pos,
            "field": len(field), "text": txt}


def programme_days(path=RAW_PDF):
    import pdfplumber
    vals = []
    with pdfplumber.open(path) as pdf:
        for pg in pdf.pages:
            ws = pg.extract_words()
            for w in ws:
                if w["text"] == "OS:":  # OS = days since the last start
                    nxt = [v for v in ws if abs(v["top"] - w["top"]) < 2 and 0 < v["x0"] - w["x1"] < 15]
                    vals.append(int(nxt[0]["text"]) if nxt and nxt[0]["text"].isdigit() else None)
    return vals


def parse_results(path=RAW_HTML):
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "lxml")
    for t in soup(["style", "script"]):
        t.decompose()
    races, runners = [], []
    blocks = soup.select("main .race.race-wrapper") or soup.select(".race.race-wrapper")[:8]
    results = soup.select("aside .race-wrapper")[:len(blocks)]
    perf = {int(p["data-o"]): p for p in soup.select(".perfo-data")}
    for no, (blk, res) in enumerate(zip(blocks, results), start=1):
        info = clean(blk.select_one(".race-info-wrapper").get_text(" | "))
        name = clean(blk.select_one(".race-info-wrapper strong:-soup-contains('Nagroda')").get_text()) if blk.select_one(".race-info-wrapper strong:-soup-contains('Nagroda')") else f"Race {no}"
        cond = re.split(r"\(\d+(?:-\d+)+\)", info)[-1].split(" | |")[0].strip(" |")  # race conditions text
        dist = int(re.search(r"Dystans\D*?(\d+) m", info).group(1))
        races.append({"race_no": no, "name": name, "start": re.search(r"Start\D*?(\d\d:\d\d)", info).group(1),
                      "distance": dist, "discipline": discipline(cond, name),
                      "winning_time": re.search(r"Czas: ([0-9:,]+)", info).group(1),
                      "prize": int(re.search(r"(\d+) zł", info).group(1)), "conditions": clean(cond)})
        card, by_name = {}, {}
        for li in res.select(":scope > ul > li"):
            head = clean(li.select_one("h4").get_text(" "))
            num = int(re.search(r"\((\d+)\)\s*$", head).group(1))
            status = "ran"
            if "wycofany" in head or "zwolniony z dyspozycji" in li.get_text(" ").lower():
                status = "non-runner"  # withdrawn: did not start
            elif "nie ukończył" in head:
                status = "dnf"  # started, did not finish
            pos = int(head.split()[0]) if head.split()[0].isdigit() else None
            horse = clean(re.sub(r"^(\d+|\([^)]*\))\s+", "", head).rsplit("(", 2)[0])
            card[num] = {"horse": horse, "finish_pos": pos, "status": status}
            by_name[key(horse)] = num
        for r in blk.select(".rider"):
            col = r.select(".col-1")[-1]
            horse = clean(col.select_one("h4").get_text())
            num = by_name.get(key(horse))
            if num is None:
                continue
            w = re.search(r"(\d+½?)\s*$", clean(r.select_one(".col-3").get_text(" ")).replace("okulary", "").strip())
            card[num].update({"horse": horse, "info": clean(col.select_one(".info").get_text()),
                              "stars": len(col.select(".stars svg")),
                              "trainer": clean(r.select_one(".col-2 a").get_text()) if r.select_one(".col-2 a") else "",
                              "jockey": clean(r.select(".col-3 a")[-1].get_text()) if r.select(".col-3 a") else "",
                              "weight": float(w.group(1).replace("½", ".5")) if w else None})
        pdat = {int(x.select_one(".performance-number").get_text(strip=True)): x for x in perf[no].select(".perfomance-data")}
        for num, c in sorted(card.items()):
            p = pdat.get(num)
            form = []
            past = []
            if p is not None:
                for cls in ("performance-last-year", "performance-current-year"):
                    e = p.select_one("." + cls)
                    form += parse_form(clean(e.get_text(" "))) if e else []
                segs = str(p.select_one(".performance-text")).split("<hr/>")
                past = [x for x in (parse_past_race(s, c["horse"]) for s in segs) if x]
            last = max((x["date"] for x in past), default=None)
            runners.append({"race_no": no, "number": num, **c, "n_starts": len(form),
                            "days_since_last": (MEETING - last).days if last else None,
                            "form": form, "past_races": past})
    runners = pd.DataFrame(runners).sort_values(["race_no", "number"]).reset_index(drop=True)
    runners["horse"] = runners.horse.map(lambda h: h.title() if h.isupper() else h)  # capitals -> title case
    if RAW_PDF.exists():
        os_days = programme_days()
        if len(os_days) == len(runners):  # programme order: race, saddle number
            runners["days_since_last"] = os_days
    return pd.DataFrame(races), runners


def save_json(races, runners, path=OUT_JSON):
    import json
    rows = runners.assign(past_races=runners.past_races.map(lambda ps: [{**p, "date": str(p["date"])} for p in ps]))
    data = {"meeting": str(MEETING), "track": "Wrocław-Partynice", "races": races.to_dict("records"),
            "runners": json.loads(rows.to_json(orient="records", force_ascii=False))}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    races, runners = parse_results()
    save_json(races, runners)
    print(races.drop(columns="conditions").to_string(index=False))
    show = runners.assign(form=runners.form.map(lambda f: "-".join(str(x["pos"] or 0) + x["discipline"][0].replace("f", "") for x in f)))
    print(show[["race_no", "number", "horse", "stars", "weight", "status", "finish_pos", "n_starts", "days_since_last", "form"]].to_string(index=False))
