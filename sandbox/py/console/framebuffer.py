"""The screen as a 1280 x 800 framebuffer image (8 x 16 cells), like a GOP framebuffer capture."""
import io

from .screen import THEMES

FONTS = ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf")
_font = {}


def _load(size, bold=False):
    from PIL import ImageFont
    key = (size, bold)
    if key not in _font:
        for f in ((FONTS[0].replace(".ttf", "-Bold.ttf"),) if bold else ()) + FONTS:
            try:
                _font[key] = ImageFont.truetype(f, size)
                break
            except OSError:
                continue
        else:
            _font[key] = ImageFont.load_default()
    return _font[key]


def png(grid, theme="hacker", cw=8, ch=16):
    from PIL import Image, ImageDraw
    pal = THEMES[theme]
    img = Image.new("RGB", (grid.w * cw, grid.h * ch), pal["bg"])
    d = ImageDraw.Draw(img)
    f, fb = _load(13), _load(13, bold=True)
    color = {" ": pal["fg"], "b": pal["b"], "d": pal["d"], "a": pal["a"], "i": pal["bg"]}
    for y in range(grid.h):
        for x in range(grid.w):
            st, c = grid.st[y][x], grid.ch[y][x]
            if st == "i":
                d.rectangle([x * cw, y * ch, x * cw + cw - 1, y * ch + ch - 1], fill=pal["fg"])
            if c != " ":
                if c in "─│┌┐└┘":          # box lines drawn as lines: exact joins
                    mx, my, col = x * cw + cw // 2, y * ch + ch // 2, color.get(st, pal["fg"])
                    if c in "─┌└":
                        d.line([mx if c != "─" else x * cw, my, x * cw + cw - 1, my], fill=col)
                    if c in "─┐┘":
                        d.line([x * cw, my, mx if c != "─" else x * cw + cw - 1, my], fill=col)
                    if c in "│┌┐":
                        d.line([mx, my if c != "│" else y * ch, mx, y * ch + ch - 1], fill=col)
                    if c in "│└┘":
                        d.line([mx, y * ch, mx, my if c != "│" else y * ch + ch - 1], fill=col)
                    continue
                if c == "━":                # bars: a thick line
                    my = y * ch + ch // 2
                    d.rectangle([x * cw, my - 1, x * cw + cw - 1, my], fill=color.get(st, pal["fg"]))
                    continue
                if c == "█":
                    d.rectangle([x * cw, y * ch + 1, x * cw + cw - 1, y * ch + ch - 2], fill=color.get(st, pal["fg"]))
                    continue
                if "▁" <= c <= "▇":
                    hgt = (ord(c) - 0x2580) * (ch - 2) // 8
                    d.rectangle([x * cw, y * ch + ch - 1 - hgt, x * cw + cw - 1, y * ch + ch - 2], fill=color.get(st, pal["fg"]))
                    continue
                d.text((x * cw, y * ch + 1), c, font=fb if st in "ba" else f, fill=color.get(st, pal["fg"]))
    out = io.BytesIO()
    img.save(out, "PNG")
    return out.getvalue()
