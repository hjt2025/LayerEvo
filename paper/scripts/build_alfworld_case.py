"""Build Figure 4 as editable SVGs and vector PDFs with embedded fonts."""
from base64 import b64encode
from html import escape
import json
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

PAPER = Path(__file__).resolve().parents[1]
OUT = PAPER / "figures" / "out"
FONTS = PAPER / "figures" / "fonts"
WIDTH, HEIGHT = 900, 512
# Figure 1 palette: neutral actors, blue L1, teal L2, emerald evaluation.
INK = "#0f172a"
MUTED = "#64748b"
BLUE = "#2563eb"
TEAL = "#0d9488"
FAILURE = "#dc2626"
BORDER = "#cbd5e1"
SUCCESS = "#059669"
CONTEXT = "#0284c7"


class Figure:
    """Draw a common set of primitives to the SVG and PDF."""

    def __init__(self, stem, chinese, title):
        family = "CaseCJK" if chinese else "CaseSans"
        filenames = (["case_zh_regular.ttf", "case_zh_bold.ttf"] if chinese
                     else ["LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf"])
        self.names = [family, family + "Bold", "CaseMono"]
        for name, file in zip(self.names, filenames + ["LiberationMono-Regular.ttf"]):
            pdfmetrics.registerFont(TTFont(name, str(FONTS / file)))
        self.pdf = canvas.Canvas(str(OUT / (stem + ".pdf")),
                                 pagesize=(WIDTH, HEIGHT), invariant=True)
        self.pdf.setTitle(title)
        self.pdf.setLineCap(1)
        self.pdf.setLineJoin(1)
        self.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
                    f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img">',
                    f"<title>{escape(title)}</title>",
                    "<desc>Without and with L1 plus L2 on the same ALFWorld task; learned rule and "
                    "training cases retrieved at round 3 step 7.</desc>"]
        styles = []
        for weight, file in zip([400, 700], filenames):
            data = b64encode((FONTS / file).read_bytes()).decode("ascii")
            styles.append(f'@font-face{{font-family:{family};font-weight:{weight};'
                          f'src:url(data:font/ttf;base64,{data}) format("truetype");}}')
        self.svg.append("<style>" + "".join(styles) + "</style>")
        self.family = family

    def paint(self, fill, stroke, width):
        self.pdf.setLineWidth(width)
        if fill != "none":
            self.pdf.setFillColor(HexColor(fill))
        if stroke != "none":
            self.pdf.setStrokeColor(HexColor(stroke))

    def rect(self, x, y, w, h, fill, stroke="none", width=1, radius=5):
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" '
                        f'fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>')
        self.paint(fill, stroke, width)
        self.pdf.roundRect(x, HEIGHT-y-h, w, h, radius,
                           fill=fill != "none", stroke=stroke != "none")

    def ellipse(self, x, y, w, h, fill="none", stroke=INK, width=1.5):
        self.svg.append(f'<ellipse cx="{x+w/2}" cy="{y+h/2}" rx="{w/2}" ry="{h/2}" '
                        f'fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>')
        self.paint(fill, stroke, width)
        self.pdf.ellipse(x, HEIGHT-y-h, x+w, HEIGHT-y,
                         fill=fill != "none", stroke=stroke != "none")

    def path(self, commands, stroke=INK, width=1.5, fill="none"):
        data = " ".join(op + " " + " ".join(str(n) for n in args)
                        for op, *args in commands)
        self.svg.append(f'<path d="{data}" fill="{fill}" stroke="{stroke}" '
                        f'stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"/>')
        self.paint(fill, stroke, width)
        p = self.pdf.beginPath()
        for op, *args in commands:
            if op == "M":
                p.moveTo(args[0], HEIGHT-args[1])
            elif op == "L":
                p.lineTo(args[0], HEIGHT-args[1])
            elif op == "C":
                p.curveTo(args[0], HEIGHT-args[1], args[2], HEIGHT-args[3],
                          args[4], HEIGHT-args[5])
            elif op == "Z":
                p.close()
        self.pdf.drawPath(p, fill=fill != "none", stroke=stroke != "none")

    def line(self, x, y, x2, y2, color=BORDER, width=1):
        self.path([("M", x, y), ("L", x2, y2)], color, width)

    def text(self, x, y, value, size=14, color=INK, bold=False, mono=False):
        if not value:
            return
        family = "CaseMono" if mono else self.family
        font = self.names[2] if mono else self.names[int(bold)]
        # Commands also remain text in the SVG, with a standard monospace fallback.
        self.svg.append(f'<text x="{x}" y="{y}" font-family="{family}, '
                        f'{"monospace" if mono else "sans-serif"}" font-size="{size}" '
                        f'font-weight="{700 if bold else 400}" fill="{color}">'
                        f'{escape(value)}</text>')
        self.pdf.setFont(font, size)
        self.pdf.setFillColor(HexColor(color))
        self.pdf.drawString(x, HEIGHT-y, value)

    def arrow(self, x, y, x2, color):
        self.line(x, y, x2-4, y, color, 1.6)
        self.path([("M", x2-8, y-4), ("L", x2-3, y), ("L", x2-8, y+4)], color, 1.6)

    def icon(self, kind, x, y, size=32, color=BLUE):
        """Household objects and document symbols, on a shared 40-unit grid."""
        scale = size / 40
        def rect(a, b, w, h, fill="none", stroke=color, r=3):
            self.rect(x+a*scale, y+b*scale, w*scale, h*scale, fill, stroke,
                      1.65*scale, r*scale)

        def path(cmd, fill="none", stroke=color):
            self.path([(op, *[x+n*scale if i % 2 == 0 else y+n*scale
                             for i, n in enumerate(args)]) for op, *args in cmd],
                      stroke, 1.65*scale, fill)

        def line(a, b, c, d):
            path([("M", a, b), ("L", c, d)])

        def ellipse(a, b, w, h, fill="none", stroke=color):
            self.ellipse(x+a*scale, y+b*scale, w*scale, h*scale,
                         fill, stroke, 1.65*scale)

        if kind == "potato":
            path([("M", 8, 29), ("C", 1, 19, 8, 7, 23, 6),
                  ("C", 35, 4, 40, 15, 33, 27), ("C", 29, 37, 16, 39, 8, 29),
                  ("Z",)], "#e8c98b", "#866b37")
            for a, b in [(15, 15), (25, 13), (28, 24), (16, 28)]:
                ellipse(a, b, 1.4, 1.4, "#a08147", "none")
        elif kind == "microwave" or kind == "heat":
            rect(2, 9, 36, 26, "#f8fafc")
            rect(6, 13, 23, 17, "#dbeafe", r=2)
            line(32, 15, 34, 15)
            ellipse(32, 21, 2.3, 2.3, color, "none")
            line(7, 37, 10, 37)
            line(30, 37, 33, 37)
            if kind == "heat":
                for a in [13, 20, 27]:
                    path([("M", a, 6), ("C", a-3, 3, a+3, 1, a, -2)],
                         stroke="#cb7a36")
        elif kind == "fridge":
            rect(10, 2, 21, 36, "#ecfdf5")
            line(10, 14, 31, 14)
            line(26, 7, 26, 11)
            line(26, 19, 26, 26)
        elif kind == "bin":
            rect(10, 10, 21, 27, "#ecfdf5")
            line(7, 9, 34, 9)
            rect(16, 4, 9, 4, "#ecfdf5", r=1)
            line(16, 16, 16, 31)
            line(25, 16, 25, 31)
        elif kind == "tomato":
            ellipse(6, 10, 28, 27, "#fef2f2", "#dc2626")
            path([("M", 20, 15), ("L", 15, 7), ("L", 21, 10), ("L", 25, 5),
                  ("L", 25, 12), ("L", 31, 10), ("L", 26, 16)],
                 stroke="#60865d")
        elif kind == "book":
            path([("M", 20, 8), ("C", 13, 2, 7, 3, 3, 5), ("L", 3, 33),
                  ("C", 10, 30, 15, 31, 20, 35), ("C", 26, 30, 32, 30, 37, 33),
                  ("L", 37, 5), ("C", 29, 2, 24, 3, 20, 8), ("L", 20, 35)],
                 "#eff6ff")
            line(8, 12, 15, 13)
            line(8, 18, 15, 19)
            line(26, 12, 32, 11)
            line(26, 18, 32, 17)
        elif kind == "search":
            rect(3, 3, 25, 31, "#ecfdf5")
            line(8, 9, 22, 9)
            line(8, 15, 18, 15)
            ellipse(18, 20, 15, 15, "#ffffff")
            line(31, 33, 38, 40)
        elif kind == "check":
            path([("M", 8, 21), ("L", 16, 29), ("L", 33, 11)])
        elif kind == "cross":
            line(11, 11, 29, 29)
            line(11, 29, 29, 11)

    def finish(self, stem):
        self.svg.append("</svg>")
        (OUT / (stem + ".svg")).write_text("\n".join(self.svg) + "\n", encoding="utf-8")
        self.pdf.showPage()
        self.pdf.save()


def render(evidence, chinese):
    def tr(en, zh):
        return zh if chinese else en

    second = evidence["test_episodes"]["round_2"]
    third = evidence["test_episodes"]["round_3"]
    assert second["actions"][7]["action"] == "move potato 1 to microwave 1"
    assert third["actions"][6]["action"] == "heat potato 1 with microwave 1"
    assert third["actions"][8]["action"] == "move potato 1 to garbagecan 1"
    assert second["env_steps"] == 50 and not second["passed"]
    assert third["env_steps"] == 9 and third["passed"]
    assert third["selected_turn"]["step"] == 7
    stem = "alfworld_case_zh" if chinese else "alfworld_case"
    title = tr("Heat a potato and put it in the garbage can", "把土豆加热后放进垃圾桶")
    f = Figure(stem, chinese, title)

    f.rect(0, 0, WIDTH, HEIGHT, "#ffffff", radius=0)
    f.icon("potato", 17, 7, 29)
    f.text(55, 28, title, 20, bold=True)
    f.text(810, 27, "ALFWorld", 13, MUTED)

    baseline = evidence["no_adaptation_baseline"]
    assert baseline["injected_skill"] is None and baseline["retrieved_cases"] == []
    assert baseline["actions"][21]["action"] == "take potato 1 from countertop 1"
    assert baseline["actions"][24]["action"] == "move potato 1 to microwave 1"
    assert baseline["actions"][27]["action"] == "heat potato 1 with microwave 1"
    assert not baseline["result"]["passed"] and baseline["result"]["env_steps"] == 50

    # Each trace has the same columns, node widths, and action positions.
    f.icon("potato", 119, 45, 18)
    f.text(146, 62, tr("Prepare the object", "准备物体"), 13.4, MUTED, True)
    f.icon("microwave", 390, 45, 18)
    f.text(417, 62, tr("Heat", "加热"), 13.4, MUTED, True)
    f.icon("bin", 659, 45, 18)
    f.text(686, 62, tr("Deliver", "投放"), 13.4, MUTED, True)

    f.rect(12, 75, 877, 131, "#f8fafc", BORDER, radius=7)
    f.rect(12, 218, 877, 282, "#f0f9ff", "#7dd3fc", radius=7)
    f.text(25, 130, tr("Without", "无 L1+L2"), 14.5, MUTED, True)
    f.text(25, 151, tr("L1 + L2", "无技能与检索"), 14.2, MUTED, not chinese)
    f.text(25, 277, tr("With", "有 L1+L2"), 14.5, CONTEXT, True)
    f.text(25, 298, tr("L1 + L2", "技能与案例"), 14.2, CONTEXT, not chinese)
    f.text(25, 319, tr("Round 3", "第 3 轮"), 12.4, MUTED)

    # No learned skill and no case retrieval.
    f.rect(118, 91, 247, 99, "#ffffff", BORDER)
    f.icon("potato", 129, 95, 27)
    f.text(169, 112, tr("Steps 22-23", "第 22-23 步"), 13, MUTED)
    f.text(132, 138, tr("Pick up potato 1", "拿起 1 号土豆"), 14.2, bold=True)
    f.text(132, 159, tr("Go to microwave 1", "走到 1 号微波炉前"), 13.8)
    f.text(132, 181, tr("Potato still held", "此时仍拿着土豆"), 12.4, MUTED)
    f.arrow(373, 142, 386, FAILURE)

    f.rect(390, 91, 247, 99, "#fef2f2", "#fca5a5")
    f.icon("microwave", 400, 95, 27, FAILURE)
    f.text(440, 112, tr("Steps 25, 28", "第 25、28 步"), 13, MUTED)
    f.text(404, 138, tr("Put potato inside", "先把土豆放进炉内"), 14.2, bold=True)
    f.text(404, 159, tr("Then try to heat it", "再尝试加热"), 13.8)
    f.text(404, 181, "Nothing happens.", 12.8, FAILURE)
    f.arrow(645, 142, 658, FAILURE)

    f.rect(662, 91, 212, 99, "#ffffff", BORDER)
    f.icon("bin", 674, 95, 27, MUTED)
    f.text(713, 112, tr("Goal unmet", "未完成目标"), 13, MUTED)
    f.text(676, 138, tr("No hot potato delivered", "未投放加热后的土豆"), 13.8)
    f.icon("cross", 673, 153, 23, FAILURE)
    f.text(704, 176, tr("Failed at 50-step cap", "50 步后失败"), 13.6, FAILURE, True)

    # With L1 and L2: the same task stages and equally sized nodes.
    f.rect(118, 234, 247, 99, "#ffffff", BORDER)
    f.icon("potato", 129, 238, 27)
    f.text(169, 255, tr("Steps 4-6", "第 4-6 步"), 13, MUTED)
    f.text(132, 281, tr("Pick up potato 1", "拿起 1 号土豆"), 14.2, bold=True)
    f.text(132, 302, tr("Go to microwave 1", "走到 1 号微波炉前"), 13.8)
    f.text(132, 324, tr("Potato still held", "此时仍拿着土豆"), 12.4, MUTED)
    f.arrow(373, 285, 386, TEAL)

    f.rect(390, 234, 247, 99, "#f0fdfa", "#5eead4", width=1.35)
    f.icon("heat", 400, 238, 27, TEAL)
    f.text(440, 255, tr("Step 7", "第 7 步"), 13, MUTED)
    f.text(404, 281, "heat potato 1", 13.2, mono=True)
    f.text(404, 302, "with microwave 1", 13.2, mono=True)
    f.text(404, 324, tr("Potato heated", "土豆已加热"), 12.8, TEAL)
    f.arrow(645, 285, 658, SUCCESS)

    f.rect(662, 234, 212, 99, "#ecfdf5", "#6ee7b7")
    f.icon("bin", 674, 238, 27, SUCCESS)
    f.text(713, 255, tr("Steps 8-9", "第 8-9 步"), 13, MUTED)
    f.text(676, 281, tr("Go to garbagecan 1", "走到 1 号垃圾桶前"), 13.8)
    f.text(676, 302, tr("Place the hot potato", "放入加热后的土豆"), 13.8)
    f.icon("check", 673, 308, 23, SUCCESS)
    f.text(704, 329, tr("Completed in 9 steps", "9 步完成"), 13.6, SUCCESS, True)

    # The colored lines identify the context supplied to the adapted agent at step 7.
    f.path([("M", 242, 373), ("L", 242, 352), ("L", 462, 352), ("L", 462, 337)], BLUE, 1.6)
    f.path([("M", 458, 343), ("L", 462, 337), ("L", 466, 343)], BLUE, 1.6)
    f.path([("M", 713, 373), ("L", 713, 352), ("L", 568, 352), ("L", 568, 337)], TEAL, 1.6)
    f.path([("M", 564, 343), ("L", 568, 337), ("L", 572, 343)], TEAL, 1.6)

    f.rect(118, 373, 247, 113, "#eff6ff", "#93c5fd")
    f.icon("book", 130, 381, 23, BLUE)
    f.text(164, 399, tr("L1  Learned skill", "L1  自研技能"), 14.9, BLUE, True)
    f.text(132, 421, tr("L1 rule", "技能规则"), 12.6, BLUE, True)
    f.text(132, 446, tr("Check the microwave interlock", "操作微波炉前"), 13.4)
    f.text(132, 467, tr("before using the appliance.", "检查安全联锁状态。"), 13.4)

    f.rect(390, 373, 484, 113, "#f0fdfa", "#5eead4")
    f.icon("search", 401, 381, 23, TEAL)
    f.text(434, 399, tr("L2  Cases recalled before step 7", "L2  第 7 步前检索到的案例"), 14.9, TEAL, True)
    f.line(631, 410, 631, 477, "#ccfbf1")
    f.icon("fridge", 401, 409, 19, TEAL)
    f.text(429, 424, tr("Potato to fridge", "热土豆放进冰箱"), 13.6, bold=True)
    f.icon("check", 605, 412, 17, SUCCESS)
    f.text(404, 446, tr("Hold potato during heating.", "手持土豆加热。"), 13.3)
    f.text(404, 467, tr("Then deliver to the fridge.", "随后送进冰箱。"), 13.3)
    f.icon("tomato", 642, 409, 19, FAILURE)
    f.text(669, 424, tr("Tomato to counter", "热番茄放到操作台"), 13.6, bold=True)
    f.icon("cross", 850, 412, 17, FAILURE)
    f.text(645, 446, tr("Card: heating failed.", "卡片称加热失败。"), 13.3)
    f.text(645, 467, tr("Log: tomato put down first.", "日志显示番茄先放进炉内。"), 13.3)
    f.finish(stem)


if __name__ == "__main__":
    evidence = json.loads((OUT / "alfworld_case_evidence.json").read_text())
    for chinese in (False, True):
        render(evidence, chinese)
