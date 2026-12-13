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
WIDTH, HEIGHT = 750, 339


def render_svg(evidence, chinese):
    elements = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" width="{WIDTH}" height="{HEIGHT}">']
    def local(english, translated):
        return translated if chinese else english

    def box(x, y, w, h, fill, stroke, radius=7):
        elements.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="{stroke}"/>')

    def text(x, y, value, size=14, color="#24364a", bold=False):
        if not value:
            return
        weight = '700' if bold else '400'
        elements.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(value)}</text>')

    title = local('Heat a potato and put it in the garbage can', '把土豆加热后放进垃圾桶')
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
    episode2 = evidence['test_episodes']['round_2']
    episode3 = evidence['test_episodes']['round_3']
    decision = episode3['selected_turn']
    step = decision['step']
    box(1, 1, WIDTH-2, HEIGHT-2, '#ffffff', '#cbd5e1', 7)
    text(16, 28, title, 20, '#14283e', True)
    text(647, 27, 'ALFWorld', 16, '#52657a', True)

    box(13, 42, 261, 126, '#eff6ff', '#93c5fd')
    text(25, 66, local('L1  |  Learned rule', 'L1  |  自研技能'), 16, '#174b97', True)
    text(25, 91, decision['rule_records']['r029']['id'], 14, '#174b97', True)
    text(25, 113, local('Check the microwave interlock', '操作微波炉前，检查安全联锁状态。'))
    text(25, 132, local('before using the appliance.', ''))
    text(25, 154, local(f'Cited by the agent at step {step}.', f'智能体在第 {step} 步引用了这条规则。'), 13, '#354f69')

    box(282, 42, 455, 126, '#f0fdfa', '#73c7b9')
    text(294, 66, local(f'L2  |  Training cases retrieved at step {step}', f'L2  |  第 {step} 步从演化集中检索到的案例'), 16, '#125c52', True)
    text(294, 89, local('Hot potato to fridge  /  success', '热土豆放入冰箱  /  成功'), 14, '#126153', True)
    text(294, 108, local('Heat the potato while holding it, then deliver it to the fridge.', '拿着土豆在微波炉前加热，再把它送进冰箱。'))
    text(294, 129, local('Hot tomato to counter  /  failure', '热番茄放到操作台  /  失败'), 14, '#934b33', True)
    text(294, 147, local('Card: heating failed. The source log shows the tomato', '卡片称加热无效。回查日志，番茄已放进炉内，'))
    text(294, 163, local('was inside the microwave when the command was issued.', '智能体随后才发出加热命令。'))

    text(16, 192, local('Two attempts on the same test task', '同一测试任务的两次执行'), 16, '#14283e', True)
    text(18, 214, local('Run and step', '演化轮次与步号'), 13, '#42576c', True)
    text(160, 214, local('Command sent to the environment', '实际发出的命令'), 13, '#42576c', True)
    text(451, 214, local('Environment response', '环境反馈'), 13, '#42576c', True)
    rows = [
        (2, 8, episode2, local('Nothing happens.', '没有变化。')),
        (3, 7, episode3, local('Potato heated.', '土豆已加热。')),
        (3, 9, episode3, local('Potato placed. Task complete.', '土豆已放入垃圾桶，任务完成。')),
    ]
    for i, (rnd, turn, episode, result) in enumerate(rows):
        y = 222 + 27 * i
        if i % 2 == 0:
            box(13, y, 724, 26, '#f4f7fa', '#f4f7fa', 0)
        text(18, y+18, local(f'Round {rnd} · Step {turn}', f'第 {rnd} 轮 · 第 {turn} 步'), 14, '#24364a', True)
        text(160, y+18, episode['actions'][turn-1]['action'], 14)
        text(451, y+18, result, 14, '#126153' if rnd==3 else '#934b33')
    cap = episode2['env_steps']
    won = episode3['env_steps']
    text(17, 323, local(f'Round 2 reached the {cap}-step limit. Round 3 completed the task in {won} steps.',
                          f'第二轮耗尽 {cap} 步。第三轮在第 {won} 步完成任务。'), 14)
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
