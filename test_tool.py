import sys
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, '.')
from tools.query_product import query_product

tests = [
    ("AI 客服 试点 POC", None),
    ("线索打分 CRM", ["ai_sales"]),
    ("图像识别 人脸", None),
]
for q, cats in tests:
    r = query_product(q, cats)
    print(f"Query: {repr(q)}")
    print(f"  found={r['found']}, matches={len(r['matches'])}, source={r['source']}")
    for m in r["matches"]:
        print(f"  - {m['name']}: {m['price_range']}")
    print()
