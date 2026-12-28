#!/usr/bin/env python3
"""Draw assets/fastest-light.svg and assets/fastest-dark.svg for the top of the front page.

The numbers come from the picture's description (alt text) in README.md: edit them there and run this file again.
Its form: "Bar chart, tokens per second on .... MODEL, OURS against THE OTHER, more: test 1 against 2, test 3 against 4. MODEL, ..."
Every pair of bars has its own scale from zero.
"""
import re
from pathlib import Path


def blocks(readme):  # [(model, its line, our name, the other's name, [(test, ours, other)])]
    alt = re.search(r'src="assets/fastest-light\.svg"[^>]* alt="([^"]*)"', readme)[1]
    out = []
    for part in re.split(r"\. (?=[A-Z])", alt.rstrip("."))[1:]:
        head, tests = part.split(": ", 1)
        model, line = head.split(", ", 1)
        ours, other = line.split(",")[0].split(" against ")
        rows = [re.fullmatch(r"(.+) ([\d,.]+) against ([\d,.]+)", t).groups() for t in re.split(r", (?=[a-z])", tests)]
        out.append((model, line, ours, other.removeprefix("the "), [(t, *(float(v.replace(",", "")) for v in vs)) for t, *vs in rows]))
    return out


THEMES = {  # orange = Paiton in every chart here, gray = the others
    "light": dict(ink="#0b0b0b", muted="#52514e", bar="#eb6834", on_bar="#0b0b0b", other="#d3d1c9", on_other="#0b0b0b", rule="#d9d7cf"),
    "dark": dict(ink="#f0efec", muted="#c3c2b7", bar="#d95926", on_bar="#0b0b0b", other="#4b4a45", on_other="#f0efec", rule="#3b3a36"),
}
W, COL, GAP, BAR, TOP, STEP = 900, 425, 50, 20, 118, 84
PLOT = COL - 150  # room for the value and the gain behind the longest bar


def num(v):
    return f"{v:,.0f}"


def cap(t):
    return t[0].upper() + t[1:]


def bar(x, y, length, fill):  # square at the baseline, 4 px rounded at the data end
    return f'<path d="M{x} {y}H{x + length - 4:.1f}a4 4 0 0 1 4 4v{BAR - 8}a4 4 0 0 1 -4 4H{x}z" fill="{fill}"/>'


def draw(theme, found):
    c = THEMES[theme]
    bottom = TOP + STEP * max(len(b[4]) for b in found)
    height = bottom + 50
    label = "; ".join(f"{m}, {t}: {us} {num(p)}, {them} {num(o)}" for m, _, us, them, rows in found for t, p, o in rows)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" viewBox="0 0 {W} {height}" role="img" '
        f'aria-label="Bar chart, tokens per second on one Radeon AI PRO R9700. {label}">',
        f'<g font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif" font-size="13" fill="{c["ink"]}">',
        '<text x="0" y="22" font-size="20" font-weight="700">Paiton on one Radeon AI PRO R9700</text>',
        f'<text x="0" y="44" fill="{c["muted"]}">Tokens per second. Each pair of bars has its own scale from zero.</text>',
    ]
    for n, (model, line, us, them, rows) in enumerate(found):
        x = n * (COL + GAP)
        out += [f'<text x="{x}" y="76" font-size="16" font-weight="700">{model}</text>',
                f'<text x="{x}" y="94" font-size="12" fill="{c["muted"]}">{cap(line)}</text>',
                f'<path d="M{x} 103H{x + COL}" stroke="{c["rule"]}"/>']
        for i, (test, paiton, other) in enumerate(rows):
            y = TOP + i * STEP
            short = PLOT * other / paiton
            out += [
                f'<text x="{x}" y="{y + 11}" fill="{c["muted"]}">{cap(test)}</text>',
                bar(x, y + 19, PLOT, c["bar"]),
                f'<text x="{x + 8}" y="{y + 33.5}" font-weight="700" fill="{c["on_bar"]}">{cap(us)}</text>',
                f'<text x="{x + PLOT + 8}" y="{y + 33.5}" font-weight="700">{num(paiton)}</text>',
                bar(x, y + 21 + BAR, short, c["other"]),
                f'<text x="{x + 8}" y="{y + 35.5 + BAR}" fill="{c["on_other"]}">{cap(them)}</text>',
                f'<text x="{x + short + 8:.1f}" y="{y + 35.5 + BAR}" fill="{c["muted"]}">{num(other)}</text>',
                f'<text x="{x + COL}" y="{y + 49}" text-anchor="end" font-size="26" font-weight="800">+{100 * (paiton / other - 1):.0f} %</text>',
            ]
    out += [
        f'<text x="0" y="{bottom + 22}" font-size="11.5" fill="{c["muted"]}">One request: weighted over code, reasoning, prose, JSON, edits and summaries. Qwen4: Paiton with its 3-bit weights, </text>',
        f'<text x="0" y="{bottom + 38}" font-size="11.5" fill="{c["muted"]}">every other engine with its own. Where the numbers come from stands below the picture on the front page.</text>',
        "</g></svg>",
    ]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    here = Path(__file__).parent
    found = blocks((here.parent / "README.md").read_text(encoding="utf8"))
    for theme in THEMES:
        (here / f"fastest-{theme}.svg").write_text(draw(theme, found), encoding="utf8")
    print("wrote fastest-light.svg and fastest-dark.svg")
