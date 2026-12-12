"""Build editable bilingual SVGs and matching vector PDFs for Figure 3 (ReportLab)."""
from base64 import b64encode
from html import escape
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

OUT = Path(__file__).resolve().parents[1] / "figures" / "out"
WIDTH, HEIGHT = 750, 408


def render_svg(evidence, chinese):
    elements = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" width="{WIDTH}" height="{HEIGHT}">']
    def local(english, translated):
        return translated if chinese else english

    def box(x, y, w, h, fill, stroke, radius=7):
        elements.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="{stroke}"/>')

    def text(x, y, value, size=14, color="#24364a", bold=False):
        weight = '700' if bold else '400'
        elements.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(value)}</text>')

    title = local('Put a clean bowl in a cabinet', '把干净的碗放进柜子')
    if chinese:
        styles = []
        for weight, kind in [(400, 'regular'), (700, 'bold')]:
            font = (OUT.parent / 'fonts' / f'case_zh_{kind}.ttf').read_bytes()
            encoded = b64encode(font).decode('ascii')
            styles.append(f'@font-face{{font-family:CaseCJK;font-weight:{weight};'
                          f'src:url(data:font/ttf;base64,{encoded}) format("truetype");}}')
        elements.append('<style>' + ''.join(styles) + '</style>')
    family = 'CaseCJK, Noto Sans CJK SC, sans-serif' if chinese else 'Liberation Sans, Arial, sans-serif'
    elements.extend([f'<title>{title}</title>', f'<g font-family="{family}">'])
    box(1, 1, 748, 406, '#ffffff', '#cbd5e1', 8)
    text(16, 29, title, 21, '#14283e', True)
    text(628, 27, 'ALFWorld', 17, '#52657a', True)
    box(13, 43, 310, 139, '#eff6ff', '#93c5fd')
    box(332, 43, 405, 139, '#f0fdfa', '#73c7b9')
    text(25, 66, local('Distilled skill', '提炼出的技能'), 16, '#174b97', True)
    text(25, 91, 'r028', 14, '#174b97', True)
    text(73, 91, local('Take the object to the sink.', '取出物体，带到水槽。'))
    text(73, 111, local('Clean it with the sink basin.', '用水槽清洗物体。'))
    text(25, 139, 'r021', 14, '#174b97', True)
    text(73, 139, local('Go to the destination.', '走到目标位置。'))
    text(73, 159, local('Then place the object there.', '到达后再放下物体。'))
    text(345, 66, local('Training cases shown to L1 + L2', 'L1 + L2 收到的训练案例'), 16, '#125c52', True)
    text(345, 91, local('Plate / success', '盘子／成功'), 14, '#126153', True)
    text(345, 110, local('Wash the plate, walk to the fridge,', '在水槽洗好盘子，走到冰箱前，'))
    text(345, 126, local('open it, and put the plate inside.', '打开冰箱，放入盘子。'))
    text(345, 145, local('Apple / failure', '苹果／失败'), 14, '#934b33', True)
    text(345, 161, local('The card labels one placement command invalid.', '卡片将一次放置命令标为无效。'))
    text(345, 176, local('The log shows the unwashed apple on the table.', '原始反馈确认苹果已放到桌上，但苹果没有洗过。'), 13, '#74402f')
    text(17, 205, local('Test episode', '测试轨迹'), 16, '#14283e', True)
    text(17, 229, local('Configuration', '配置'), 13, '#42576c', True)
    text(162, 229, local('Cleaning', '清洗'), 13, '#42576c', True)
    text(324, 229, local('Placement attempt', '放置动作'), 13, '#42576c', True)
    text(587, 229, local('Outcome', '结果'), 13, '#42576c', True)
    attempts = evidence["test_attempts"]
    rows = [
        ('base', local('No skill','无技能'), local('Skipped','未清洗'), local('8   Returns the unwashed bowl','8   将未清洗的碗放回柜子')),
        ('l1', 'L1', local('8   Cleans bowl','8   洗碗'), local('10   Tries to place it from the sink','10   在水槽边尝试放入柜子')),
        ('static', 'L1 + L2', local('9   Cleans bowl','9   洗碗'), local('10–11   Goes to cabinet 1 and places it','10–11   走到 1 号柜前，放下碗')),
        ('rl', 'L1 + L3', local('5   Cleans bowl','5   洗碗'), local('7–8   Goes to cabinet 1 and places it','7–8   走到 1 号柜前，放下碗')),
    ]
    for index, (key, label, clean, move) in enumerate(rows):
        y = 237 + 32 * index
        if index % 2 == 0:
            box(13, y, 724, 32, '#f4f7fa', '#f4f7fa', 0)
        result = attempts[key]['result']
        outcome = local('Won', '成功') if result['passed'] else local('Failed', '未完成')
        count = result['env_steps']
        total = local(f'{count} steps', f'{count} 步')
        text(17, y+21, label, 14, '#24364a', True)
        text(162, y+21, clean)
        text(324, y+21, move)
        text(587, y+21, f'{outcome} · {total}', 14, '#126153' if result['passed'] else '#934b33', True)
    text(17, 386, local('L1 + L2 also received the SkillOpt starting instructions, including the clean-and-deliver sequence.',
                         'L1 + L2 还收到 SkillOpt 的初始指令，其中也写明清洗后要走到目标位置再放置。'), 14)
    elements.extend(['</g>', '</svg>'])
    return '\n'.join(elements) + '\n'


def export_pdf(svg, pdf, chinese):
    """Draw the same rectangles and text as the SVG and embed both font weights."""
    font_dir = OUT.parent / 'fonts'
    if chinese:
        fonts = ['case_zh_regular.ttf', 'case_zh_bold.ttf']
    else:
        fonts = ['LiberationSans-Regular.ttf', 'LiberationSans-Bold.ttf']
    for font in fonts:
        pdfmetrics.registerFont(TTFont(font, str(font_dir / font)))
    doc = canvas.Canvas(str(pdf), pagesize=(WIDTH, HEIGHT), invariant=True)
    tree = ET.fromstring(svg)
    doc.setTitle(tree.find('{*}title').text)
    for item in tree.find('{*}g'):
        attrs = item.attrib
        x, y = float(attrs['x']), float(attrs['y'])
        doc.setFillColor(HexColor(attrs['fill']))
        if item.tag.endswith('rect'):
            w, h = float(attrs['width']), float(attrs['height'])
            doc.setStrokeColor(HexColor(attrs['stroke']))
            doc.roundRect(x, HEIGHT-y-h, w, h, float(attrs['rx']), stroke=1, fill=1)
        else:
            font = fonts[1] if attrs['font-weight'] == '700' else fonts[0]
            doc.setFont(font, float(attrs['font-size']))
            doc.drawString(x, HEIGHT-y, item.text)
    doc.showPage()
    doc.save()


if __name__ == '__main__':
    evidence = json.loads((OUT / 'alfworld_case_evidence.json').read_text())
    for lang in ('en', 'zh'):
        stem = 'alfworld_case_zh' if lang == 'zh' else 'alfworld_case'
        svg = render_svg(evidence, lang == 'zh')
        (OUT / (stem + '.svg')).write_text(svg, encoding='utf-8')
        export_pdf(svg, OUT / (stem + '.pdf'), lang == 'zh')
