#!/usr/bin/env python3
"""用表格方式查看 parquet 文件（列摘要 + 前几行）。"""

import argparse
import sys

def main():
    parser = argparse.ArgumentParser(description="表格方式检查 parquet")
    parser.add_argument("path", nargs="?", default="data/fibsem_mini/train.parquet", help="parquet 文件路径")
    parser.add_argument("-n", "--rows", type=int, default=5, help="显示前 N 行")
    parser.add_argument("--no-truncate", action="store_true", help="不截断长列（可能很宽）")
    args = parser.parse_args()

    try:
        import pandas as pd
    except ImportError:
        print("需要 pandas: pip install pandas pyarrow")
        sys.exit(1)

    df = pd.read_parquet(args.path)
    print(f"行数: {len(df)}, 列: {list(df.columns)}\n")

    # 摘要：每列类型 + 首条非空样例
    print("--- 列摘要 ---")
    for c in df.columns:
        d = df[c].iloc[0] if len(df) else None
        try:
            if isinstance(d, (list, dict)) and len(d) > 3:
                preview = f"<{type(d).__name__} len={len(d)}>"
            else:
                preview = repr(d)
        except Exception:
            preview = repr(d)
        if not args.no_truncate and len(preview) > 60:
            preview = preview[:57] + "..."
        print(f"  {c}: {preview}")
    print()

    # 表格：只选可打印列，复杂列用摘要
    display_cols = []
    for c in df.columns:
        if c in ("images", "prompt") and df[c].apply(lambda x: isinstance(x, (list, dict))).all():
            display_cols.append(c)
        else:
            display_cols.append(c)

    sub = df.head(args.rows)
    # 把 list/dict 列转成简短字符串便于表格显示
    for c in sub.columns:
        if sub[c].dtype == object:
            def shorten(v):
                if isinstance(v, (list, dict)):
                    return f"<{type(v).__name__} len={len(v)}>"
                s = str(v)
                return (s[:50] + "…") if len(s) > 50 else s
            sub = sub.copy()
            sub[c] = sub[c].apply(shorten)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 40)
    print("--- 前 {} 行（复杂列已缩写）---".format(args.rows))
    print(sub.to_string(index=True))

if __name__ == "__main__":
    main()
