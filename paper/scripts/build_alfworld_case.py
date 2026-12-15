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
WIDTH, HEIGHT = 900, 411
INK = "#203247"
MUTED = "#66768a"
BLUE = "#3263ad"
TEAL = "#168374"
WARM = "#ab5c39"
BORDER = "#d6e1e9"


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
                    "<desc>Two logged ALFWorld attempts, the learned rule cited, and the "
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
            rect(2, 9, 36, 26, "#f7fafc")
            rect(6, 13, 23, 17, "#e8eef6", r=2)
            line(32, 15, 34, 15)
            ellipse(32, 21, 2.3, 2.3, color, "none")
            line(7, 37, 10, 37)
            line(30, 37, 33, 37)
            if kind == "heat":
                for a in [13, 20, 27]:
                    path([("M", a, 6), ("C", a-3, 3, a+3, 1, a, -2)],
                         stroke="#cb7a36")
        elif kind == "fridge":
            rect(10, 2, 21, 36, "#eaf5f1")
            line(10, 14, 31, 14)
            line(26, 7, 26, 11)
            line(26, 19, 26, 26)
        elif kind == "bin":
            rect(10, 10, 21, 27, "#eaf5f1")
            line(7, 9, 34, 9)
            rect(16, 4, 9, 4, "#eaf5f1", r=1)
            line(16, 16, 16, 31)
            line(25, 16, 25, 31)
        elif kind == "tomato":
            ellipse(6, 10, 28, 27, "#f5ded4", "#a9664b")
            path([("M", 20, 15), ("L", 15, 7), ("L", 21, 10), ("L", 25, 5),
                  ("L", 25, 12), ("L", 31, 10), ("L", 26, 16)],
                 stroke="#60865d")
        elif kind == "book":
            path([("M", 20, 8), ("C", 13, 2, 7, 3, 3, 5), ("L", 3, 33),
                  ("C", 10, 30, 15, 31, 20, 35), ("C", 26, 30, 32, 30, 37, 33),
                  ("L", 37, 5), ("C", 29, 2, 24, 3, 20, 8), ("L", 20, 35)],
                 "#eaf0fb")
            line(8, 12, 15, 13)
            line(8, 18, 15, 19)
            line(26, 12, 32, 11)
            line(26, 18, 32, 17)
        elif kind == "search":
            rect(3, 3, 25, 31, "#eaf5f1")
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

    # Failed attempt: the position of the agent is the condition that matters.
    f.text(17, 78, tr("Round 2", "第 2 轮"), 15, WARM, True)
    f.text(17, 99, tr("50-step limit", "耗尽 50 步"), 12.2, MUTED)
    f.rect(111, 52, 218, 77, "#f8fafc", BORDER)
    f.icon("potato", 121, 74, 28)
    f.text(162, 72, tr("Steps 5-6", "第 5-6 步"), 12.2, MUTED)
    f.text(162, 92, tr("Pick up potato", "拿起土豆"), 14.5, bold=True)
    f.text(162, 113, tr("At countertop 1", "仍在 1 号操作台"), 12.7, MUTED)
    f.arrow(339, 91, 351, WARM)
    f.rect(355, 52, 302, 77, "#fcf7f3", "#e4c8b6")
    f.icon("microwave", 365, 73, 29, WARM)
    f.text(410, 72, tr("Step 8", "第 8 步"), 12.2, MUTED)
    f.text(410, 91, "move potato 1", 13.3, mono=True)
    f.text(410, 109, "to microwave 1", 13.3, mono=True)
    f.arrow(667, 91, 680, WARM)
    f.icon("cross", 690, 68, 28, WARM)
    f.text(726, 86, "Nothing happens.", 14.2, WARM, True)
    f.text(695, 111, tr("Failed at the step limit", "到步数上限仍未完成"), 12.7, MUTED)

    # Only the information present immediately before round 3 step 7 is shown.
    f.icon("book", 18, 145, 24, BLUE)
    f.text(50, 163, tr("L1  Learned skill", "L1  自研技能"), 15, BLUE, True)
    f.icon("search", 283, 144, 24, TEAL)
    f.text(317, 163, tr("L2  Cases recalled at step 7", "L2  第 7 步检索到的案例"), 15, TEAL, True)
    f.rect(16, 175, 253, 94, "#f0f5fc", "#c8d7ed")
    f.text(29, 199, "r029", 12.8, BLUE, True)
    f.text(29, 223, tr("Check the microwave interlock", "操作微波炉前"), 14.2)
    f.text(29, 243, tr("before using the appliance.", "检查安全联锁状态。"), 14.2)
    f.rect(282, 175, 294, 94, "#f1f8f5", "#c6ded4")
    f.icon("fridge", 291, 184, 27, TEAL)
    f.text(328, 198, tr("Hot potato to fridge", "热土豆放进冰箱"), 14.2, bold=True)
    f.icon("check", 548, 184, 23, TEAL)
    f.text(296, 224, tr("Hold potato. Heat at microwave.", "拿着土豆，在微波炉前加热。"), 13.6)
    f.text(296, 245, tr("Then place it in the fridge.", "随后将土豆放进冰箱。"), 13.6)
    f.rect(590, 175, 294, 94, "#fcf6f2", "#e5d4c9")
    f.icon("tomato", 599, 184, 27, WARM)
    f.text(636, 198, tr("Tomato to countertop", "热番茄放到操作台"), 14.2, bold=True)
    f.icon("cross", 856, 184, 23, WARM)
    f.text(604, 224, tr("Card: heating command failed.", "卡片称加热失败。"), 13.6)
    f.text(604, 245, tr("Log: tomato had been put down.", "日志显示番茄已先放进炉内。"), 13.6)

    # Successful attempt: move to the appliance, heat in hand, then deliver.
    f.text(17, 322, tr("Round 3", "第 3 轮"), 15, TEAL, True)
    f.text(17, 343, tr("9 steps", "9 步完成"), 12.2, MUTED)
    f.rect(111, 292, 218, 98, "#f8fafc", BORDER)
    f.icon("microwave", 121, 313, 30, BLUE)
    f.text(162, 313, tr("Step 6  At microwave", "第 6 步  走到微波炉前"), 13.8, bold=True)
    f.text(163, 342, "go to microwave 1", 13.2, mono=True)
    f.text(123, 364, tr("Door closed; potato in hand", "炉门已关，土豆仍在手中"), 12.7, MUTED)
    f.arrow(339, 343, 351, TEAL)
    f.rect(355, 292, 302, 98, "#f1f8f5", "#94c2b4", width=1.4)
    f.icon("heat", 366, 312, 32, TEAL)
    f.text(412, 313, tr("Step 7  Heat", "第 7 步  加热"), 14.5, bold=True)
    f.text(412, 336, "heat potato 1", 13.2, mono=True)
    f.text(412, 354, "with microwave 1", 13.2, mono=True)
    f.text(370, 377, tr("Environment: potato heated", "环境确认土豆已加热"), 13.2, TEAL)
    f.arrow(667, 343, 680, TEAL)
    f.rect(684, 292, 200, 98, "#f1f8f5", "#c6ded4")
    f.icon("bin", 694, 309, 29, TEAL)
    f.text(730, 313, tr("Steps 8-9  Deliver", "第 8-9 步  投放"), 13.8, bold=True)
    f.text(730, 337, "move potato 1", 13.2, mono=True)
    f.text(730, 355, "to garbagecan 1", 13.2, mono=True)
    f.icon("check", 695, 365, 18, TEAL)
    f.text(719, 380, tr("Task complete", "任务完成"), 13.7, TEAL, True)
    f.finish(stem)


if __name__ == "__main__":
    evidence = json.loads((OUT / "alfworld_case_evidence.json").read_text())
    for chinese in (False, True):
        render(evidence, chinese)
