"""Run: python -m scripts.eval path/to/Sound.pdf (server not required)"""

import json
import sys
import numpy as np
from app import chunker, config as C, extract, images, llm, rag

if len(sys.argv) < 2:
    print("Usage: python -m scripts.eval path/to/Sound.pdf")
    sys.exit(1)

pdf = sys.argv[1]
pages = extract.extract_pages(pdf)
chunks = chunker.chunk_pages(pages)
vecs = np.vstack(
    [
        llm.embed(["search_document: " + c["text"] for c in chunks[i : i + 16]])
        for i in range(0, len(chunks), 16)
    ]
)

items = images.load_images()
iv = images.build_image_index(items)
ok_ans = ok_img = 0
with open("tests/golden.json", "r", encoding="utf-8") as f:
    gold = json.load(f)

print(f"{'question':55} top   grounded image   status")
for g in gold:
    r = rag.answer(g["q"], chunks, vecs)
    img = images.pick_image(g["q"], r["answer"], items, iv, r["grounded"])
    iid = img["id"] if img else None

    if g.get("expect_refusal"):
        a_ok = not r["grounded"]
    else:
        a_ok = r["grounded"]
        if a_ok and g.get("expect_words"):
            ans_l = r["answer"].lower()
            a_ok = any(w.lower() in ans_l for w in g["expect_words"])

    i_ok = iid == g["expect_image"]
    ok_ans += int(a_ok)
    ok_img += int(i_ok)
    print(
        f"{g['q'][:54]:55} {r['top_score']:.2f}  {str(r['grounded']):8} {str(iid):7} {'OK' if a_ok and i_ok else 'CHECK'}"
    )

print(f"answer-gating {ok_ans}/{len(gold)}  image {ok_img}/{len(gold)}")
