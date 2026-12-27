"""Fork-only check: compare sentence ends with human-marked ones. Usage: real_text.py main|fix"""
import json
import sys
from pathlib import Path

from haystack import Document
from haystack.components.preprocessors import DocumentSplitter

FILES = {"ur": "UD_Urdu-UDTB/ur_udtb", "ar": "UD_Arabic-PADT/ar_padt", "fa": "UD_Persian-Seraji/fa_seraji", "en": "UD_English-EWT/en_ewt"}
out = {}
for lang, name in FILES.items():
    raw = Path(f"/tmp/ud/{lang}.conllu").read_text(encoding="utf-8")
    gold = [line[9:].strip() for line in raw.split("\n") if line.startswith("# text = ")]
    text = " ".join(gold)
    ends, pos = set(), 0
    for s in gold:
        pos += len(s)
        ends.add(pos)
        pos += 1
    splitter = DocumentSplitter(split_by="sentence", split_length=1, language=lang)
    splitter.warm_up()
    docs = splitter.run([Document(content=text)])["documents"]
    got, pos = set(), 0
    for d in docs:
        got.add(pos + len(d.content.rstrip()))
        pos += len(d.content)
    ok = len(ends & got)
    last = {c: sum(s.endswith(c) for s in gold) for c in "۔؟.!?"}
    longest = max(len(d.content.split()) for d in docs)
    print(f"{lang} {name}: marked={len(gold)} found={len(docs)} correct={ok} recall={ok / len(ends):.1%} precision={ok / len(got):.1%} longest_words={longest} lossless={''.join(d.content for d in docs) == text} gold_endings={last}")
    out[lang] = {"parts": [d.content for d in docs], "wrong": [[text[max(0, e - 45) : e], text[e : e + 45]] for e in sorted(got - ends)]}
Path(f"/tmp/ud/{sys.argv[1]}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
if sys.argv[1] == "fix":
    old = json.loads(Path("/tmp/ud/main.json").read_text(encoding="utf-8"))
    print("english unchanged:", old["en"]["parts"] == out["en"]["parts"])
    for lang in ("ur", "ar", "fa"):
        new = [w for w in out[lang]["wrong"] if w not in old[lang]["wrong"]]
        marks = [w for w in new if w[0].rstrip("\"'”»)")[-1:] in "۔؟"]
        print("==", lang, "ends not marked by people: all", len(out[lang]["wrong"]), "| new with fix", len(new), "| at the new marks", len(marks))
        for a, b in marks[:12]:
            print("   ", a, "||", b)
