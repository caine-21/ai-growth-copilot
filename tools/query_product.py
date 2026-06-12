import json
import re
from pathlib import Path

_CATALOG_PATH = Path(__file__).parent.parent / "assets" / "product_catalog.json"


# What: 关键词 token 重叠计分——把 query 分词，对产品的 name+category+capabilities+keywords 全文匹配，返回 top 3 + 精确 source 路径
# Why: 产品库只有 3 条，向量检索是 over-engineering；关键词检索返回确定性结果，grounding validator 才能做精确路径校验；漏召回 = found=false = human review，比错误召回更安全
# Alternatives: BM25（召回更好但依赖复杂）/ embedding 相似度（语义更强但破坏 grounding 路径校验）/ SQL 精确匹配（无法处理自然语言 query）
def query_product(query: str, categories: list[str] | None = None) -> dict:
    """Keyword search over product_catalog.json. Returns matches with source citation."""
    catalog = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
    tokens = [t.lower() for t in re.findall(r"\w+", query) if len(t) > 1]

    scored: list[tuple[int, int, dict]] = []
    for i, p in enumerate(catalog["products"]):
        if categories and p["category"] not in categories:
            continue
        hay = " ".join(
            [p["name"], p["category"]]
            + p.get("capabilities", [])
            + p.get("keywords", [])
        ).lower()
        score = sum(1 for t in tokens if t in hay)
        if score > 0:
            scored.append((score, i, p))

    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:3]
    matches = [p for _, _, p in top]
    indices = [str(i) for _, i, _ in top]

    return {
        "found": bool(matches),
        "matches": matches,
        "source": (
            f"assets/product_catalog.json#products[{','.join(indices)}]"
            if matches
            else "not_found"
        ),
        "query": query,
    }


if __name__ == "__main__":
    tests = [
        ("AI 客服 试点 POC", None),
        ("线索打分 CRM", ["ai_sales"]),
        ("图像识别 人脸", None),
    ]
    for q, cats in tests:
        result = query_product(q, cats)
        print(f"\nQuery: {q!r}")
        print(f"  found={result['found']}, matches={len(result['matches'])}")
        print(f"  source={result['source']}")
        for m in result["matches"]:
            print(f"  - {m['name']}: {m['price_range']}")
