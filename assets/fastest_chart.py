#!/usr/bin/env python3
"""Draw assets/fastest-light.svg and assets/fastest-dark.svg for the top of the front page.

Paiton against the best other engine on one Radeon AI PRO R9700. Every pair of bars has its own scale
from zero. The numbers are copied from the model guides (BLOCKS names the source); edit BLOCKS and run this file again.
"""
from pathlib import Path

# (model, its line, source, [(test, Paiton, best other engine)]), tokens per second
BLOCKS = [
    ("Qwen4-35B-A3B", "all engines measured by us on the same card", "models/Qwen4-35B-A3B/README.md", [
        ("One request", 369, 312), ("Eight requests at once, total", 843, 536), ("Reading a prompt of 23,600 tokens", 14273, 13010)]),
    ("Muse-Glimmer-1.5-30B", "against the best results others published", "models/Muse-Glimmer-1.5-30B/BENCHMARKS.md", [
        ("One request", 210.3, 159.6), ("Eight requests at once, total", 702.0, 447.9), ("Reading a prompt of 47,000 tokens", 3046, 2732)]),
]
THEMES = {  # orange = Paiton in every chart here, gray = the others
    "light": dict(ink="#0b0b0b", muted="#52514e", bar="#eb6834", on_bar="#0b0b0b", other="#d3d1c9", on_other="#0b0b0b", rule="#d9d7cf"),
    "dark": dict(ink="#f0efec", muted="#c3c2b7", bar="#d95926", on_bar="#0b0b0b", other="#4b4a45", on_other="#f0efec", rule="#3b3a36"),
}
W, COL, GAP, BAR, TOP, STEP = 900, 425, 50, 20, 118, 84
PLOT = COL - 150  # room for the value and the gain behind the longest bar


def num(v):
    return f"{v:,.0f}"


def bar(x, y, length, fill):  # square at the baseline, 4 px rounded at the data end
    return f'<path d="M{x} {y}H{x + length - 4:.1f}a4 4 0 0 1 4 4v{BAR - 8}a4 4 0 0 1 -4 4H{x}z" fill="{fill}"/>'


def draw(theme):
    c = THEMES[theme]
    bottom = TOP + STEP * 3
    height = bottom + 50
    label = "; ".join(f"{m}, {t.lower()}: Paiton {num(p)}, best other engine {num(o)}" for m, _, _, rows in BLOCKS for t, p, o in rows)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" viewBox="0 0 {W} {height}" role="img" '
        f'aria-label="Bar chart, tokens per second on one Radeon AI PRO R9700. {label}">',
        f'<g font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif" font-size="13" fill="{c["ink"]}">',
        '<text x="0" y="22" font-size="20" font-weight="700">Paiton against the best other engine</text>',
        f'<text x="0" y="44" fill="{c["muted"]}">Tokens per second on one Radeon AI PRO R9700. Each pair of bars has its own scale from zero.</text>',
    ]
    for n, (model, line, _, rows) in enumerate(BLOCKS):
        x = n * (COL + GAP)
        out += [f'<text x="{x}" y="76" font-size="16" font-weight="700">{model}</text>',
                f'<text x="{x}" y="94" font-size="12" fill="{c["muted"]}">{line}</text>',
                f'<path d="M{x} 103H{x + COL}" stroke="{c["rule"]}"/>']
        for i, (test, paiton, other) in enumerate(rows):
            y = TOP + i * STEP
            short = PLOT * other / paiton
            out += [
                f'<text x="{x}" y="{y + 11}" fill="{c["muted"]}">{test}</text>',
                bar(x, y + 19, PLOT, c["bar"]),
                f'<text x="{x + 8}" y="{y + 33.5}" font-weight="700" fill="{c["on_bar"]}">Paiton</text>',
                f'<text x="{x + PLOT + 8}" y="{y + 33.5}" font-weight="700">{num(paiton)}</text>',
                bar(x, y + 21 + BAR, short, c["other"]),
                f'<text x="{x + 8}" y="{y + 35.5 + BAR}" fill="{c["on_other"]}">Best other engine</text>',
                f'<text x="{x + short + 8:.1f}" y="{y + 35.5 + BAR}" fill="{c["muted"]}">{num(other)}</text>',
                f'<text x="{x + COL}" y="{y + 49}" text-anchor="end" font-size="26" font-weight="800">+{100 * (paiton / other - 1):.0f} %</text>',
            ]
    out += [
        f'<text x="0" y="{bottom + 22}" font-size="11.5" fill="{c["muted"]}">One request: weighted over code, reasoning, prose, JSON, edits and summaries. Paiton with its 3-bit weights, '
        'every other engine with its own.</text>',
        f'<text x="0" y="{bottom + 38}" font-size="11.5" fill="{c["muted"]}">Qwen4: 13 and 14 December 2026. Muse-Glimmer: our run of 24 December; '
        'the others ran the same test on their own R9700, partly in another version.</text>',
        "</g></svg>",
    ]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    here = Path(__file__).parent
    for theme in THEMES:
        (here / f"fastest-{theme}.svg").write_text(draw(theme), encoding="utf8")
    missing = [b[2] for b in BLOCKS if not Path(here.parent, b[2]).exists()]
    print("wrote fastest-light.svg and fastest-dark.svg" + (f"; source missing: {missing}" if missing else ""))
