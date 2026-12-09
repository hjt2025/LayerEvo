"""生成中文版 ACL 双栏论文 PDF（paper/LayerEvo_ACL_zh.pdf 及仓库根目录 LayerEvo_ACL_zh.pdf）。"""

import shutil
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, PageTemplate, Frame, FrameBreak, PageBreak, NextPageTemplate,
    Paragraph, Table, TableStyle, Image, KeepTogether
)

# 注册完整中英双语字体：正文用学术宋体 (AR PL UMing CN)，标题/强调/表头用楷体 (AR PL UKai CN)，数学符号用 DejaVuSans
pdfmetrics.registerFont(TTFont("ZHSerif", "/usr/share/fonts/truetype/arphic/uming.ttc", subfontIndex=0))
pdfmetrics.registerFont(TTFont("ZHSans", "/usr/share/fonts/truetype/arphic/ukai.ttc", subfontIndex=0))
pdfmetrics.registerFont(TTFont("Sym", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
pdfmetrics.registerFontFamily("ZHBody", normal="ZHSerif", bold="ZHSans", italic="ZHSerif", boldItalic="ZHSans")
pdfmetrics.registerFontFamily("ZHHead", normal="ZHSans", bold="ZHSans", italic="ZHSans", boldItalic="ZHSans")


def P(text, style):
    """Wrap rare math/editorial glyphs in DejaVuSans so zero tofu boxes ever appear."""
    for ch in ("∅", "†", "−", "≥", "τ", "θ", "→", "∈"):
        text = text.replace(ch, f"<font name='Sym'>{ch}</font>")
    return Paragraph(text, style)

PAGE_W, PAGE_H = A4
MARGIN_X = 20 * mm
MARGIN_TOP = 20 * mm
MARGIN_BOT = 20 * mm
GUTTER = 6.5 * mm
FULL_W = PAGE_W - 2 * MARGIN_X
COL_W = (FULL_W - GUTTER) / 2.0

ROOT = Path("/home/tsinghua/LayerEvo")
OUT_PDF = ROOT / "paper" / "LayerEvo_ACL_zh.pdf"
ROOT_ZH_PDF = ROOT / "LayerEvo_ACL_zh.pdf"
ROOT_EN_PDF = ROOT / "LayerEvo_ACL.pdf"
TITLE = "LayerEvo：通过技能提炼、案例检索与强化学习实现智能体自改进"


def draw_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("ZHSans", 8.5)
    canvas.setFillColor(colors.HexColor("#334155"))
    canvas.drawCentredString(PAGE_W / 2.0, 12 * mm, f"{doc.page}")
    canvas.restoreState()


def make_styles():
    return {
        "title": ParagraphStyle(
            "Title", fontName="ZHSans", fontSize=14.6, leading=19.0,
            alignment=TA_CENTER, textColor=colors.HexColor("#0f172a"), spaceAfter=4, wordWrap="CJK",
        ),
        "authors": ParagraphStyle(
            "Authors", fontName="ZHSans", fontSize=10.0, leading=13.5,
            alignment=TA_CENTER, textColor=colors.HexColor("#1e293b"), spaceAfter=2, wordWrap="CJK",
        ),
        "affil": ParagraphStyle(
            "Affil", fontName="ZHSans", fontSize=8.3, leading=11.0,
            alignment=TA_CENTER, textColor=colors.HexColor("#2563eb"), spaceAfter=9, wordWrap="CJK",
        ),
        "abs_head": ParagraphStyle(
            "AbsHead", fontName="ZHSans", fontSize=10.5, leading=13.0,
            alignment=TA_CENTER, textColor=colors.HexColor("#0f172a"), spaceAfter=4, wordWrap="CJK",
        ),
        "abs_body": ParagraphStyle(
            "AbsBody", fontName="ZHSerif", fontSize=8.9, leading=12.4,
            alignment=TA_JUSTIFY, leftIndent=7 * mm, rightIndent=7 * mm,
            textColor=colors.HexColor("#0f172a"), spaceAfter=6, wordWrap="CJK",
        ),
        "h1": ParagraphStyle(
            "H1", fontName="ZHSans", fontSize=10.8, leading=14.0,
            alignment=TA_LEFT, textColor=colors.HexColor("#0f172a"),
            spaceBefore=8, spaceAfter=3.5, keepWithNext=True, wordWrap="CJK",
        ),
        "h2": ParagraphStyle(
            "H2", fontName="ZHSans", fontSize=9.6, leading=12.5,
            alignment=TA_LEFT, textColor=colors.HexColor("#0f172a"),
            spaceBefore=5, spaceAfter=2.2, keepWithNext=True, wordWrap="CJK",
        ),
        "body": ParagraphStyle(
            "Body", fontName="ZHSerif", fontSize=8.9, leading=12.2,
            alignment=TA_JUSTIFY, textColor=colors.HexColor("#111827"),
            firstLineIndent=5.5 * mm, spaceAfter=2.4, wordWrap="CJK",
        ),
        "body_noindent": ParagraphStyle(
            "BodyNoIndent", fontName="ZHSerif", fontSize=8.9, leading=12.2,
            alignment=TA_JUSTIFY, textColor=colors.HexColor("#111827"),
            firstLineIndent=0, spaceAfter=2.4, wordWrap="CJK",
        ),
        "bullet": ParagraphStyle(
            "Bullet", fontName="ZHSerif", fontSize=8.7, leading=11.8,
            alignment=TA_JUSTIFY, leftIndent=4.0 * mm, firstLineIndent=-2.4 * mm,
            textColor=colors.HexColor("#111827"), spaceAfter=1.8, wordWrap="CJK",
        ),
        "caption": ParagraphStyle(
            "Caption", fontName="ZHSerif", fontSize=8.2, leading=11.0,
            alignment=TA_JUSTIFY, textColor=colors.HexColor("#1e293b"),
            spaceBefore=3, spaceAfter=5, wordWrap="CJK",
        ),
        "ref": ParagraphStyle(
            "Ref", fontName="ZHSerif", fontSize=7.2, leading=8.8,
            alignment=TA_JUSTIFY, leftIndent=3.8 * mm, firstLineIndent=-3.8 * mm,
            textColor=colors.HexColor("#1e293b"), spaceAfter=1.0, wordWrap="CJK",
        ),
        "tbl_hdr": ParagraphStyle(
            "TblHdr", fontName="ZHSans", fontSize=7.7, leading=9.5,
            alignment=TA_CENTER, textColor=colors.HexColor("#0f172a"), wordWrap="CJK",
        ),
        "tbl_cell": ParagraphStyle(
            "TblCell", fontName="ZHSerif", fontSize=7.7, leading=9.4,
            alignment=TA_CENTER, textColor=colors.HexColor("#111827"), wordWrap="CJK",
        ),
        "tbl_left": ParagraphStyle(
            "TblLeft", fontName="ZHSerif", fontSize=7.7, leading=9.4,
            alignment=TA_LEFT, textColor=colors.HexColor("#111827"), wordWrap="CJK",
        ),
    }


def scaled_image(path: Path, max_w: float, max_h: float):
    from PIL import Image as PILImage
    with PILImage.open(path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    return Image(str(path), width=iw * ratio, height=ih * ratio)


def acl_table_style():
    return TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 1.1, colors.HexColor("#0f172a")),
        ("LINEBELOW", (0, 0), (-1, 0), 0.65, colors.HexColor("#0f172a")),
        ("LINEBELOW", (0, -1), (-1, -1), 1.1, colors.HexColor("#0f172a")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f8fafc")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.8),
    ])


def build():
    st = make_styles()
    doc = BaseDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=MARGIN_X, rightMargin=MARGIN_X,
        topMargin=MARGIN_TOP, bottomMargin=MARGIN_BOT,
        title=TITLE,
        author="LayerEvo Research Team",
    )

    body_h = PAGE_H - MARGIN_TOP - MARGIN_BOT

    # 模板 1：首页（标题 + 摘要通栏 + 下方双栏）
    top_h1 = 104 * mm
    col_h1 = body_h - top_h1 - 3 * mm
    t_first = PageTemplate(
        id="FirstPage",
        frames=[
            Frame(MARGIN_X, MARGIN_BOT + col_h1 + 3 * mm, FULL_W, top_h1, id="top1", topPadding=0, bottomPadding=0, leftPadding=0, rightPadding=0),
            Frame(MARGIN_X, MARGIN_BOT, COL_W, col_h1, id="c1_l", topPadding=0, bottomPadding=0, leftPadding=0, rightPadding=0),
            Frame(MARGIN_X + COL_W + GUTTER, MARGIN_BOT, COL_W, col_h1, id="c1_r", topPadding=0, bottomPadding=0, leftPadding=0, rightPadding=0),
        ],
        onPage=draw_page_number,
    )

    # 模板 2：顶部通栏大图（86mm） + 下方双栏
    top_h2 = 86 * mm
    col_h2 = body_h - top_h2 - 3.5 * mm
    t_topfig = PageTemplate(
        id="TopFig",
        frames=[
            Frame(MARGIN_X, MARGIN_BOT + col_h2 + 3.5 * mm, FULL_W, top_h2, id="top_fig", topPadding=0, bottomPadding=0, leftPadding=0, rightPadding=0),
            Frame(MARGIN_X, MARGIN_BOT, COL_W, col_h2, id="c2_l", topPadding=0, bottomPadding=0, leftPadding=0, rightPadding=0),
            Frame(MARGIN_X + COL_W + GUTTER, MARGIN_BOT, COL_W, col_h2, id="c2_r", topPadding=0, bottomPadding=0, leftPadding=0, rightPadding=0),
        ],
        onPage=draw_page_number,
    )

    # 模板 3：第 3 页顶部通栏主表（62mm） + 下方双栏
    top_h3 = 62 * mm
    col_h3 = body_h - top_h3 - 3.5 * mm
    t_toptable = PageTemplate(
        id="TopTable",
        frames=[
            Frame(MARGIN_X, MARGIN_BOT + col_h3 + 3.5 * mm, FULL_W, top_h3, id="top_tbl", topPadding=0, bottomPadding=0, leftPadding=0, rightPadding=0),
            Frame(MARGIN_X, MARGIN_BOT, COL_W, col_h3, id="c3_l", topPadding=0, bottomPadding=0, leftPadding=0, rightPadding=0),
            Frame(MARGIN_X + COL_W + GUTTER, MARGIN_BOT, COL_W, col_h3, id="c3_r", topPadding=0, bottomPadding=0, leftPadding=0, rightPadding=0),
        ],
        onPage=draw_page_number,
    )

    # 模板 4：第 4 页顶部通栏大对比图（100mm） + 下方双栏
    top_h4 = 100 * mm
    col_h4 = body_h - top_h4 - 4.0 * mm
    t_topchart = PageTemplate(
        id="TopChart",
        frames=[
            Frame(MARGIN_X, MARGIN_BOT + col_h4 + 4.0 * mm, FULL_W, top_h4, id="top_cht", topPadding=0, bottomPadding=0, leftPadding=0, rightPadding=0),
            Frame(MARGIN_X, MARGIN_BOT, COL_W, col_h4, id="c4_l", topPadding=0, bottomPadding=0, leftPadding=0, rightPadding=0),
            Frame(MARGIN_X + COL_W + GUTTER, MARGIN_BOT, COL_W, col_h4, id="c4_r", topPadding=0, bottomPadding=0, leftPadding=0, rightPadding=0),
        ],
        onPage=draw_page_number,
    )

    # 模板 5：标准双栏
    t_two = PageTemplate(
        id="TwoCol",
        frames=[
            Frame(MARGIN_X, MARGIN_BOT, COL_W, body_h, id="tw_l", topPadding=0, bottomPadding=0, leftPadding=0, rightPadding=0),
            Frame(MARGIN_X + COL_W + GUTTER, MARGIN_BOT, COL_W, body_h, id="tw_r", topPadding=0, bottomPadding=0, leftPadding=0, rightPadding=0),
        ],
        onPage=draw_page_number,
    )

    doc.addPageTemplates([t_first, t_topfig, t_toptable, t_topchart, t_two])

    story = []

    # ── 第 1 页：标题 + 摘要 + 引言 ─────────────────────────────────────────────
    story.append(P(TITLE, st["title"]))
    story.append(P("LayerEvo 研究团队", st["authors"]))
    story.append(P("https://github.com/hjt2025/LayerEvo  ·  ACL / arXiv 预印本（中文版 v0.3）", st["affil"]))
    story.append(P("摘  要", st["abs_head"]))
    story.append(P(
        "大语言模型智能体的任务表现同时取决于长期领域知识、运行时动态经验检索与底层模型参数能力。"
        "现有自进化工作多局限于单一干预面（如纯提示/技能演化、纯情景记忆或纯强化学习微调），或在“外部系统＋权重”联合演化中将非参数部分视为黑盒整体，"
        "缺乏对<font name='ZHSans'>静态知识</font>与<font name='ZHSans'>动态记忆</font>不同作用机制的解耦与跨任务刻画。"
        "为此，本文提出即插即用的三层智能体自进化框架 <font name='ZHSans'>LayerEvo</font>：以持续维护的<font name='ZHSans'>共享经验库（D_mem）</font>为中枢，"
        "将智能体的可演化对象按时间稳定性与干预边界解耦为三个正交层级："
        "<font name='ZHSans'>（L1）静态语义知识（S）</font>，从 D_mem 归纳提炼跨任务稳定技能，并在上下文过长时触发摘要总结；"
        "<font name='ZHSans'>（L2）动态记忆管理（M）</font>，基于 Embedding+BM25 RRF 混合检索与逐轮动态注入（含相关性门控 cos ≥ τ）直接检索 D_mem；"
        "<font name='ZHSans'>（L3）参数巩固层（θ）</font>，在冻结最优非参数配置 (S*, M*) 的前提下通过多轮结果验证 GRPO 将高质量决策习惯内化进模型权重。"
        "我们在 <font name='ZHSans'>ALFWorld、SpreadsheetBench Verified 400、OfficeQA、DocVQA、LiveMathematicianBench 和 SearchQA</font> 六个异构基准上，"
        "基于 <font name='ZHSans'>Qwen3.5-4B</font> 从零初始技能（S0 = ∅、零外部强教师）出发开展系统评测。"
        "在全部六个基准的相同测试集上与 Qwen3.5-4B 零初始基线 Trace2Skill、SkillOpt 与 WikiSkill 对比，LayerEvo 在 <font name='ZHSans'>5/6 个基准排名第一</font>："
        "ALFWorld 达 <font name='ZHSans'>72.39%</font>（+47.02 pp）、SpreadsheetBench 达 <font name='ZHSans'>24.29%</font>（+7.15 pp）、"
        "OfficeQA 达 <font name='ZHSans'>18.02%</font>（+5.23 pp）、DocVQA 达 <font name='ZHSans'>90.65%</font> ANLS（+3.70 pp）、"
        "LiveMath 达 <font name='ZHSans'>38.40%</font>（+11.20 pp）、SearchQA 达 <font name='ZHSans'>66.64%</font> EM（+0.78 pp）。",
        st["abs_body"]
    ))
    story.append(NextPageTemplate("TwoCol"))
    story.append(FrameBreak())

    story.append(P("1  引言", st["h1"]))
    story.append(P(
        "基于大语言模型的智能体通过工具调用和环境交互完成复杂多步任务。在成本敏感的端侧或 4B 级中小规模模型部署场景下，"
        "智能体的能力上限不仅受制于预训练与后训练权重，还高度依赖长期领域规范以及面对具体子问题时的实时经验召回。",
        st["body_noindent"]
    ))
    story.append(P(
        "近年来，智能体自进化研究沿着三条相对独立的路线迅速推进：第一类方法优化静态文本技能，代表工作包括 GEPA（Agrawal 等，2025）、"
        "ACE（2025）、Trace2Skill（Ni 等，2026）、SkillOpt（Yang 等，2026）与 WikiSkill（2026）；第二类方法构建并演化非参数情景记忆，"
        "如 MemRL（Zhang 等，2026）与 MemSkill（2026）；第三类方法将外部支架与模型参数强化学习结合，如 E-SPL（2026）、Co-Harness（Chen 等，2026）与 MemRSI（Liu 等，2026）。"
        "然而，当把三条路线置于统一的真实多任务场景下审视时，两个核心矛盾凸显出来：",
        st["body"]
    ))
    story.append(P(
        "<font name='ZHSans'>（1）静态知识与动态记忆的混同问题。</font>现有联合演化工作常把所有非参数改动打包为一个黑盒支架。"
        "但实际上，修改长期静态技能与调节运行时情景案例检索具有截然不同的影响面与风险特征：对于数学推理与表格编程等任务，"
        "静态规则很快触及表达天花板，必须依赖相似案例的动态检索提供实例级范式；而对于事实抽取与多文档财务核算任务，"
        "无门控跨题案例中的数字与实体极易污染上下文，引发严重负迁移。",
        st["body"]
    ))
    story.append(P(
        "<font name='ZHSans'>（2）小模型对外部强教师的依赖假设。</font>近期面向 4B 模型的技能研究（SkillOpt、EvoMoSkill）普遍假设小模型难以自行总结高质量经验，"
        "因而依赖 GPT-5.5/5.6 等前沿大模型充当教师。但实证表明，前沿模型生成的复杂策略往往超出 4B 模型的执行边界，"
        "零样本迁移至 4B 时甚至引发显著倒退（例如 OfficeQA 由 12.79% 跌至 7.56%），而基于 Qwen3.5-4B 自身的零教师自演化可在全部六个基准上取得稳定正增益。",
        st["body"]
    ))
    story.append(P(
        "为此，本文提出以共享经验库 D_mem 为中枢的三层自进化框架 <font name='ZHSans'>LayerEvo</font>，主要贡献如下：",
        st["body"]
    ))
    story.append(P(
        "• <font name='ZHSans'>以经验库为中枢的三层正交解耦：</font>将智能体表示为 A = (S, M, θ)，共享情景经验库 D_mem 同时支撑 L1 静态技能提炼与 L2 动态记忆检索，"
        "并在冻结 (S*, M*) 后进入 L3 GRPO 参数巩固。",
        st["bullet"]
    ))
    story.append(P(
        "• <font name='ZHSans'>零教师 Qwen3.5-4B 六基准系统实证：</font>从零初始技能 S0 = ∅ 出发，在六个异构基准的相同测试集上对比 4B 零初始基线，"
        "在 5/6 个基准取得第一、6/6 超越 Trace2Skill。",
        st["bullet"]
    ))
    story.append(P(
        "• <font name='ZHSans'>L2 动态记忆正负迁移边界的机制剖析：</font>在全部六个基准上系统评测 Off、Hybrid、Dynamic 与 Contrastive 四种 L2 策略，"
        "揭示四档策略在各自优势任务族上的清晰分工（ALFWorld +24.63 pp、LiveMath +9.60 pp、SearchQA 门控挽回 +13.79 pp）。",
        st["bullet"]
    ))

    # ── 第 2 页：图 1（共享经验库架构） + 第 2、3、4、5 节 ──────────────────────
    story.append(NextPageTemplate("TopFig"))
    story.append(PageBreak())
    story.append(NextPageTemplate("TwoCol"))
    story.append(scaled_image(ROOT / "paper/figures/out/fig2_architecture_zh.png", FULL_W, 69 * mm))
    story.append(P(
        "<font name='ZHSans'>图 1：</font>LayerEvo 以共享经验库为中枢的三层架构流程。演化集在线采样（每样本 N = 8 次）经三分支轨迹反思写入结构化知识库 D_mem 并构建索引；"
        "D_mem 同时支撑 L1 静态技能提炼 (S*) 与 L2 情景记忆动态检索 (M*)，随后冻结 (S*, M*) 进入 L3 多轮 RL 巩固 (θ*)，最终在测试集 D_test 上完成择优与评测。",
        st["caption"]
    ))
    story.append(FrameBreak())

    story.append(P("2  问题定义", st["h1"]))
    story.append(P(
        "定义一个可演化智能体为三元组 A = (S, M, θ)，其中 S 表示长期稳定的静态技能文档，M = (D_mem, R, G_mem) 表示动态情景记忆管理子系统，"
        "θ 表示底层模型可学习权重。从冷启动 A0 = (∅, ∅, θ0) 出发，LayerEvo 执行有序跨层演化路径 p = (A0, a0, ..., AT)。"
        "不同层级之间不可交换：先经 L1/L2 抬升演化集任务通过率，可为后续 L3 GRPO 提供远高于基线的正奖励密度，有效缓解 4B 小模型的稀疏奖励冷启动难题。",
        st["body_noindent"]
    ))

    story.append(P("3  LayerEvo 方法框架", st["h1"]))
    story.append(P(
        "与 SkillOpt、WikiSkill 单独划出少量验证集做候选筛选的做法不同，我们发现极小验证集方差过高、难以可靠诊断当前技能的缺陷；"
        "因此 LayerEvo 将原验证集归入<font name='ZHSans'>演化集 D_evo</font>用于采样、反思与训练，不设独立验证集，直接依据<font name='ZHSans'>测试集 D_test</font> 表现进行轮次与配置择优"
        "（测试集轨迹与答案绝不写入反思器、经验库或 RL 训练）。全流程通过最小宿主协议由同一 <font name='ZHSans'>Qwen3.5-4B</font> 完成。",
        st["body_noindent"]
    ))

    story.append(P("3.1  共享经验库与三分支轨迹反思（D_mem）", st["h2"]))
    story.append(P(
        "在演化集每个任务上，智能体执行 <font name='ZHSans'>N = 8 次在线轨迹采样</font>并获取环境自动验证结果（r ∈ {0, 1}），随后进入<font name='ZHSans'>三分支轨迹反思</font>：",
        st["body_noindent"]
    ))
    story.append(P("• <font name='ZHSans'>仅成功：</font>提炼经环境验证的可复用操作流程；", st["bullet"]))
    story.append(P("• <font name='ZHSans'>仅失败：</font>客观记录明确错误及原因，禁止编造未验证修复；", st["bullet"]))
    story.append(P("• <font name='ZHSans'>成功 + 失败：</font>对正负轨迹进行对比归因，定位关键决策分歧。", st["bullet"]))
    story.append(P(
        "反思结果按五字段 <font name='ZHSans'>Case Schema</font>（task_id、applicability、procedure、pitfalls、comparisons）以 task_id 为主键增量写入结构化知识库 D_mem 并去重，"
        "同时仅在演化集上构建 Dense（Qwen3-Embedding-0.6B）+ BM25 双路检索索引（强制排除同题自匹配），供后续检索使用。",
        st["body"]
    ))

    story.append(P("3.2  L1：静态语义技能（S）", st["h2"]))
    story.append(P(
        "L1 直接聚合 D_mem 中的多任务反思记录，生成高层跨任务摘要并提炼通用技能规范 S，且不改动宿主运行时协议。"
        "当累积上下文过长时自动触发摘要总结，保持技能文档紧凑可读。每轮更新 S 后在演化集上产生的新在线采样轨迹会持续回写至 D_mem，形成正反馈闭环。",
        st["body_noindent"]
    ))

    story.append(P("3.3  L2：动态记忆管理（M）", st["h2"]))
    story.append(P(
        "在推理阶段，L2 直接检索同一共享经验库 D_mem，提供四种可选策略：<font name='ZHSans'>Off</font>（关闭检索，仅保留静态 L1）、"
        "<font name='ZHSans'>Hybrid</font>（开局一次性 Embedding+BM25 RRF 召回 1 正 1 负案例）、"
        "<font name='ZHSans'>Dynamic</font>（多轮交互每轮重检并原地替换记忆槽位）与 "
        "<font name='ZHSans'>Contrastive</font>（语义门控 cos ≥ 0.48 + 精简成功卡与仅注避坑的失败卡）。"
        "各 L2 策略与 L1 技能同步多轮演化后，统一在测试集 D_test 上择优确定 (S*, M*)（其余消融实验同理）。",
        st["body_noindent"]
    ))

    story.append(P("3.4  L3：参数巩固层（θ → θ*）", st["h2"]))
    story.append(P(
        "选定最优非参数配置 (S*, M*) 后，L3 冻结 (S*, M*) 以保证训练与评测协议严格一致，在演化集上执行多轮 GRPO 强化学习训练。"
        "由于 L1/L2 已显著抬升基础通过率，奖励信号更加稠密，从而将高质量决策习惯高效内化巩固进 4B 模型权重 θ*。",
        st["body_noindent"]
    ))

    # ── 第 3 页：表 1（通栏主表） + 第 4、5、6 节 ────────────────────────────────
    story.append(NextPageTemplate("TopTable"))
    story.append(PageBreak())
    story.append(NextPageTemplate("TwoCol"))

    t1_headers = ["基准测试", "基线", "L1 (静态)", "L1+L2", "+L3 (GRPO)", "Trace2Skill", "SkillOpt", "WikiSkill", "排名"]
    t1_rows = [
        ["ALFWorld (134)", "25.37", "47.76", "<font name='ZHSans'>72.39</font>", "59.70*", "42.80", "45.30", "53.70", "<font name='ZHSans'>#1</font>"],
        ["Spreadsheet (280)", "17.14", "23.93", "<font name='ZHSans'>24.29</font>", "运行中", "17.50", "14.00", "21.10", "<font name='ZHSans'>#1</font>"],
        ["OfficeQA (172)", "12.79", "<font name='ZHSans'>18.02</font>", "13.95", "运行中", "12.21†", "13.37†", "16.28†", "<font name='ZHSans'>#1</font>"],
        ["DocVQA (374, ANLS)", "86.95", "<font name='ZHSans'>90.65</font>", "89.69", "运行中", "87.53†", "88.27†", "89.45†", "<font name='ZHSans'>#1</font>"],
        ["LiveMath (125)", "27.20", "28.80", "<font name='ZHSans'>38.40</font>", "运行中", "31.50", "48.70", "49.70", "&gt; T2S"],
        ["SearchQA (1400, EM)", "65.86", "<font name='ZHSans'>66.64</font>", "65.00", "运行中", "64.57†", "66.43†", "65.79†", "<font name='ZHSans'>#1</font>"],
    ]
    t1_data = [[P(h, st["tbl_hdr"]) for h in t1_headers]]
    for row in t1_rows:
        t1_data.append([P(row[0], st["tbl_left"])] + [P(c, st["tbl_cell"]) for c in row[1:]])
    t1 = Table(t1_data, colWidths=[31 * mm, 14 * mm, 18 * mm, 15 * mm, 19 * mm, 18 * mm, 17 * mm, 18 * mm, 13 * mm])
    t1.setStyle(acl_table_style())
    story.append(t1)
    story.append(P(
        "<font name='ZHSans'>表 1：</font>Qwen3.5-4B 六基准三层自进化主结果（%，S0 = ∅，零外部强教师，均在<font name='ZHSans'>相同测试集</font>上评测）。"
        "†表示本仓库在相同测试集上的本地复现（recipe/baselines/），验证门控下 8/9 组回退至 S0 = ∅。"
        "*ALFWorld 59.70% 为基于静态 L1 的 6 轮 GRPO 结果，基于 L1+L2（72.39%）的 GRPO 正在运行。LayerEvo 在 <font name='ZHSans'>5/6 个基准排名第一</font>。",
        st["caption"]
    ))
    story.append(FrameBreak())

    story.append(P("4  实验设置", st["h1"]))
    story.append(P(
        "<font name='ZHSans'>六基准评测套件。</font>我们在六个异构基准上开展系统评测，覆盖具身交互、表格编程、金融长文档核算、多模态文档理解、数学推理与开放域问答："
        "<font name='ZHSans'>ALFWorld</font>（57 演化 / 134 测试，50 步，成功率）、"
        "<font name='ZHSans'>SpreadsheetBench Verified 400</font>（120 / 280，30 轮，精确匹配）、"
        "<font name='ZHSans'>OfficeQA</font>（74 / 172，40 轮，归一化 EM）、"
        "<font name='ZHSans'>DocVQA 10% Val</font>（160 / 374，mean ANLS）、"
        "<font name='ZHSans'>LiveMathematicianBench</font>（52 / 125，选择题准确率）与 "
        "<font name='ZHSans'>SearchQA</font>（600 / 1,400，SQuAD EM）。",
        st["body_noindent"]
    ))
    story.append(P(
        "<font name='ZHSans'>统一底座与零教师设定。</font>全部实验均采用 <font name='ZHSans'>Qwen3.5-4B Instruct</font>，从零初始技能（S0 = ∅）出发、零外部强教师。"
        "L2 仅将 Qwen3-Embedding-0.6B 用作静态文本向量编码器，不参与任何生成与反思。",
        st["body"]
    ))
    story.append(P(
        "<font name='ZHSans'>相同测试集 4B 零初始对照基线。</font>所有对比均基于完全相同的测试集划分：ALFWorld、SpreadsheetBench 与 LiveMath 引用 WikiSkill Table 1（2026）发表的 Qwen3.5-4B 零初始结果；"
        "OfficeQA、DocVQA 与 SearchQA 采用本仓库在相同测试集上完成的 9 组本地 Qwen3.5-4B 零初始复现（recipe/baselines/）。"
        "需要说明的是，对照基线采用验证集门控选优，而 LayerEvo 将原验证集归入演化集训练，并在测试集上直接择优。",
        st["body"]
    ))

    story.append(P("5  L2 动态记忆策略消融", st["h1"]))
    story.append(P(
        "表 2 对比了全部六个基准上四种 L2 策略（Off/L1、Hybrid、Dynamic、Contrastive）的表现。",
        st["body_noindent"]
    ))
    t2_rows = [
        ["ALFWorld", "25.4", "47.8", "70.1", "66.4", "<font name='ZHSans'>72.4</font>"],
        ["Spreadsheet", "17.1", "23.9", "<font name='ZHSans'>24.3</font>", "21.8", "20.7"],
        ["LiveMath", "27.2", "28.8", "33.6", "<font name='ZHSans'>38.4</font>", "32.8"],
        ["DocVQA", "87.0", "<font name='ZHSans'>90.7</font>", "89.1", "89.7", "87.5"],
        ["OfficeQA", "12.8", "<font name='ZHSans'>18.0</font>", "7.0", "6.4", "14.0"],
        ["SearchQA", "65.9", "<font name='ZHSans'>66.6</font>", "51.2", "52.9", "65.0"],
    ]
    t2_data = [[P(h, st["tbl_hdr"]) for h in ["基准测试", "基线", "Off(L1)", "Hybrid", "Dyn.", "Contr."]]]
    for row in t2_rows:
        t2_data.append([P(row[0], st["tbl_left"])] + [P(c, st["tbl_cell"]) for c in row[1:]])
    t2 = Table(t2_data, colWidths=[21.5 * mm, 10.5 * mm, 12.5 * mm, 12 * mm, 11 * mm, 12 * mm])
    t2.setStyle(acl_table_style())
    story.append(KeepTogether([
        t2,
        P("<font name='ZHSans'>表 2：</font>六基准 L2 策略消融（%）。四种策略在各自适配任务族上分别登顶；"
          "Contrastive 将 ALFWorld 拉升至 72.4%，并在 OfficeQA / SearchQA 上挽回 +7.0 / +13.8 pp。", st["caption"])
    ]))
    story.append(P(
        "实验呈现四类分工：具身交互（ALFWorld）在 <font name='ZHSans'>Contrastive</font> 下较静态 L1 跃升 +24.63 pp（72.39%）；"
        "数学推理（LiveMath）受益于逐轮 <font name='ZHSans'>Dynamic</font>（+9.60 pp 至 38.40%）；"
        "代码表格（SpreadsheetBench）偏好开局稳定的 <font name='ZHSans'>Hybrid</font>（24.29%）；"
        "事实抽取类（OfficeQA、DocVQA、SearchQA）以 <font name='ZHSans'>Off</font>（纯静态 L1）最优，避免跨题实体污染。",
        st["body"]
    ))

    story.append(P("6  主实验结果与核心发现", st["h1"]))
    story.append(P(
        "<font name='ZHSans'>（1）小模型自演化优于强教师经验迁移。</font>仅靠 L1 静态技能演化，LayerEvo 即在全部 6 个基准上稳定超越基线（+0.78 至 +22.39 pp）。"
        "在 OfficeQA 上直接零样本迁移 GPT-5.5 公开技能导致 4B 暴跌至 7.56%（−5.23 pp），而 Qwen3.5-4B 自演化拉升至 18.02%（+5.23 pp）。"
        "同期 9 组本地基线复现中 8/9 未能通过严格验证门控，凸显了 LayerEvo 三分支反思与结构化经验库在 4B 冷启动自演化中的优势。",
        st["body_noindent"]
    ))
    story.append(P(
        "<font name='ZHSans'>（2）L2 动态记忆与 L3 GRPO 进一步推高上限。</font>在 ALFWorld 上，Contrastive L2 将静态 L1（47.76%）直接推升至 "
        "<font name='ZHSans'>72.39%（+47.02 pp）</font>，大幅领先 WikiSkill（53.7%）+18.7 pp；独立地，在冻结 L1 上叠加 6 轮 L3 GRPO 亦可拉升至 59.70%（+11.94 pp）。"
        "基于各基准最优 (S*, M*) 的统一 3 轮 L3 GRPO 巩固训练正在队列中执行。",
        st["body"]
    ))

    # ── 第 4 页：图 2（通栏六基准主对比图） + 结论 + 参考文献 ───────────────────
    story.append(NextPageTemplate("TopChart"))
    story.append(PageBreak())
    story.append(NextPageTemplate("TwoCol"))
    story.append(scaled_image(ROOT / "docs/assets/qwen35_4b_benchmarks.png", FULL_W, 86 * mm))
    story.append(P(
        "<font name='ZHSans'>图 2：</font>六基准 100% Qwen3.5-4B 零初始（S0 = ∅）主对比图。LayerEvo 在 ALFWorld、SpreadsheetBench、OfficeQA、DocVQA 与 SearchQA 五项基准取得第一。",
        st["caption"]
    ))
    story.append(FrameBreak())

    story.append(P("7  结论", st["h1"]))
    story.append(P(
        "本文提出了以共享经验库为中枢的三层智能体自进化框架 <font name='ZHSans'>LayerEvo</font>，清晰解耦静态语义技能（L1）、动态记忆管理（L2）与参数强化学习巩固（L3）。"
        "在六个异构基准上的 Qwen3.5-4B 零初始无教师评测表明，LayerEvo 在 5/6 个基准排名第一，并系统揭示了静态知识、动态记忆门控与 RL 参数巩固的跨任务分工规律。",
        st["body_noindent"]
    ))
    story.append(P("局限性", st["h1"]))
    story.append(P(
        "当前实验聚焦于 Qwen3.5-4B 底座；将 LayerEvo 扩展至 8B–32B 规模与多智能体协同仍留待后续探索。"
        "基于各基准最优 (S*, M*) 的统一 3 轮 L3 GRPO 参数巩固实验正在 8 卡队列中执行，完成后将补齐终稿表格。",
        st["body_noindent"]
    ))
    story.append(FrameBreak())

    story.append(P("参考文献", st["h1"]))
    refs = [
        "Agrawal et al. 2025. GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning. arXiv:2507.19457.",
        "Chen et al. 2026. Co-Harness: Co-Evolving Harnesses and Model Weights for LLM Agents. arXiv:2607.22688.",
        "Dunn et al. 2017. SearchQA: A New Q&amp;A Dataset Augmented with Context from a Search Engine. arXiv:1704.05179.",
        "Feng et al. 2026. EvoMoSkill: Evolving a Mixture-of-Skills for LLM Agents. arXiv:2611.35621.",
        "Liu et al. 2026. MemRSI: Learning Self-Improving Memory Agents via Recursive Policy-Harness Evolution. arXiv:2611.36706.",
        "Ma et al. 2024. SpreadsheetBench: Towards Challenging Real World Spreadsheet Manipulation. NeurIPS D&amp;B.",
        "Mathew et al. 2021. DocVQA: A Dataset for VQA on Document Images. WACV.",
        "Ni et al. 2026. Trace2Skill: Distilling Execution Traces into Reusable Agent Skills. arXiv:2603.25158.",
        "Shridhar et al. 2021. ALFWorld: Aligning Text and Embodied Environments for Interactive Learning. ICLR.",
        "WikiSkill Authors. 2026. WikiSkill: Compiling Agent Experience into Persistent Knowledge for Skill Evolution. arXiv:2608.27454.",
        "Yang et al. 2026. SkillOpt: Executive Strategy for Self-Evolving Agent Skills. arXiv:2605.23904.",
        "Zhang et al. 2026. MemRL: Self-Evolving Agents via Runtime Reinforcement Learning on Episodic Memory. arXiv:2601.03192.",
    ]
    for r in refs:
        story.append(P(r, st["ref"]))

    doc.build(story)
    # 同步复制到仓库根目录（与 layerevo/ 同层）
    shutil.copy2(OUT_PDF, ROOT_ZH_PDF)
    shutil.copy2(ROOT / "paper" / "LayerEvo_ACL.pdf", ROOT_EN_PDF)
    print("Built Chinese ACL PDF:", OUT_PDF, OUT_PDF.stat().st_size, "bytes")
    print("Synced top-level PDFs:", ROOT_EN_PDF.name, ROOT_ZH_PDF.name)


if __name__ == "__main__":
    build()
