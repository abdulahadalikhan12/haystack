"""Fork-only check: sentence splitting on real Wikipedia articles. Usage: real_text.py fetch|run"""
import json, re, sys, urllib.parse, urllib.request
ARTICLES = {
    "ur": ["پاکستان", "لاہور", "محمد اقبال", "اردو", "مصنوعی ذہانت", "کراچی", "سورج", "پانی"],
    "ar": ["باكستان", "القاهرة", "ذكاء اصطناعي", "اللغة العربية", "الشمس", "ماء"],
    "fa": ["ایران", "تهران", "هوش مصنوعی", "زبان فارسی", "خورشید", "آب"],
    "en": ["Pakistan", "Lahore", "Sun"],
}
if sys.argv[1] == "fetch":
    data = {}
    for lang, titles in ARTICLES.items():
        for title in titles:
            q = urllib.parse.urlencode({"action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1, "format": "json", "titles": title})
            r = urllib.request.Request(f"https://{lang}.wikipedia.org/w/api.php?{q}", headers={"User-Agent": "sentence-splitter-check/1.0"})
            page = next(iter(json.load(urllib.request.urlopen(r, timeout=30))["query"]["pages"].values()))
            if page.get("extract"):
                data.setdefault(lang, {})[title] = page["extract"]
            else:
                print("no text:", lang, title)
    json.dump(data, open("articles.json", "w", encoding="utf-8"), ensure_ascii=False)
    sys.exit()

import statistics
from haystack import Document
from haystack.components.preprocessors import DocumentSplitter, RecursiveDocumentSplitter
data = json.load(open("articles.json", encoding="utf-8"))
out = {}
for lang, docs in data.items():
    text_docs = [Document(content=t, meta={"title": n}) for n, t in docs.items()]
    one = DocumentSplitter(split_by="sentence", split_length=1, language=lang); one.warm_up()
    five = DocumentSplitter(split_by="sentence", split_length=5, language=lang); five.warm_up()
    s = one.run(text_docs)["documents"]; c = five.run(text_docs)["documents"]
    rec = RecursiveDocumentSplitter(split_length=100, split_unit="word", separators=["sentence"], sentence_splitter_params={"language": lang, "use_split_rules": True, "keep_white_spaces": True}); rec.warm_up()
    r = rec.run(text_docs)["documents"]
    lossless = all("".join(d.content for d in s if d.meta["title"] == n) == t for n, t in docs.items())
    joined = "\n".join(docs.values())
    lens = sorted(len(d.content.split()) for d in s)
    print(f"{lang}: articles={len(docs)} words={len(joined.split())} sentences={len(s)} longest_sentence_words={lens[-1]} median={statistics.median(lens)} "
          f"chunks_of_5={len(c)} longest_chunk_words={max(len(d.content.split()) for d in c)} recursive_chunks={len(r)} lossless={lossless} "
          f"| marks: urdu_stop={joined.count('۔')} arabic_q={joined.count('؟')} stop_then_letter={len(re.findall(r'[۔؟](?=[^\W\d_])', joined))}")
    out[lang] = [d.content for d in s]
json.dump(out, open(f"split_{sys.argv[2]}.json", "w", encoding="utf-8"), ensure_ascii=False)
if sys.argv[2] == "fix":
    old = json.load(open("split_main.json", encoding="utf-8"))
    print("english unchanged:", old["en"] == out["en"])
    for lang in ("ur", "ar", "fa"):
        print("==", lang, "sentences ending in the new marks (sample)")
        hits = [i for i, x in enumerate(out[lang][:-1]) if x.rstrip().endswith(("؟", "۔")) and x not in set(old[lang])]
        for i in hits[:: max(1, len(hits) // 12)][:12]:
            print("  A:", out[lang][i].strip()[-70:].replace("\n", " / "), " || B:", out[lang][i + 1].strip()[:50].replace("\n", " / "))
        short = [x.strip() for x in out[lang] if len(x.split()) <= 2 and x not in set(old[lang])]
        print("  very short new pieces:", len(short), short[:25])
        glued = [m.group(0) for x in out[lang] for m in re.finditer(r".{12}[۔؟](?=[^\W\d_]).{12}", x)]
        print("  mark directly followed by a letter:", len(glued), glued[:10])
