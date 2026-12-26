"""把 docs/REPORT.md 转成排版好的 Word 文档。

用法：

    python scripts/make_report_docx.py

读 ``docs/REPORT.md``，写 ``docs/REPORT.docx``。只支持报告用到的那部分 Markdown：
标题、段落、表格、列表、代码块、图片，以及表格上方以「表：」开头的标题行。

为什么不用 office-docx 的 MCP 工具：它的 ``apply_ops`` 拒绝 op 里的数字字段
（字号、图片宽度、块索引），图片只能追加到文末且固定 480 像素，目录和表格样式也做不了。
python-docx 能完全控制排版，所以用它。

排版约定：

- 封面、摘要、目录各占一页，正文从第一章开始；
- 目录是静态的章节列表（章和节两级）——WPS 不认「打开时更新域」，TOC 域会一直显示占位文字；
- 正文的 ``##`` / ``###`` / ``####`` 对应 Word 的标题 1 / 2 / 3；
- 表格用 Table Grid 样式，表头加粗加浅蓝底纹，表格上方有「表 N　标题」；
- 图片按正文宽度（16 厘米）等比缩放、居中，下方是「图 N　图注」；
- 列表自己渲染编号和项目符号（python-docx 默认的 List Number 样式每条都从 1 重新编号）。
"""

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

REPORT = Path("docs/REPORT.md")
OUTPUT = Path("docs/REPORT.docx")

# 封面上的两行信息。报告里没有，写死在这里。
COVER_METHOD = "Qwen3.5-2B / 0.8B　·　LoRA SFT、DPO 与在线多轮 GRPO"
COVER_DATE = "2026 年 12 月"

# 配色：标题用深蓝，表头底纹用浅蓝，代码块用浅灰。
COLOR_CHAPTER = RGBColor(0x1F, 0x38, 0x64)
COLOR_SECTION = RGBColor(0x2F, 0x54, 0x96)
COLOR_MUTED = RGBColor(0x59, 0x59, 0x59)
FILL_HEADER = "D9E2F3"
FILL_CODE = "F2F2F2"

# 字体。python-docx 默认模板里西文是 Calibri，中文要单独设 eastAsia。
CJK_FONT = "微软雅黑"
LATIN_FONT = "Calibri"
MONO_FONT = "Consolas"

# 行内格式：**加粗** 和 `代码`。
INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`)")
# 目录里的 Markdown 链接（报告开头那串），转成 Word 后由 TOC 域代替，所以跳过。
TOC_LINK = re.compile(r"^\s*-\s+\[.+\]\(#.+\)\s*$")
# 图片：![图注](路径)
IMAGE = re.compile(r"^!\[(.*)\]\((.+)\)$")
# 列表项：- / * / 1.
LIST_ITEM = re.compile(r"^(\s*)([-*]|\d+\.)\s+(.*)$")
# 判断中文用：中日韩统一表意文字、中文标点和全角字符。
CJK = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")
CJK_PUNCT = re.compile(r"[，。、；：？！）」』】》]")


def join(prev: str, line: str) -> str:
    """把折行的两行接起来。

    中文段落按行折行后直接用空格拼接，会在汉字之间留下多余的空格（「运行器 一行代码」）。
    所以：中文接中文、中文标点后面，都不插空格；其余情况（英文、数字之间）插空格。
    """
    if not prev or not line:
        return prev + line
    left, right = prev[-1], line[0]
    if CJK_PUNCT.match(left) or (CJK.match(left) and CJK.match(right)):
        return prev + line
    return prev + " " + line


def set_cjk_font(run_or_style, latin: str = LATIN_FONT, cjk: str = CJK_FONT) -> None:
    """给 run 或样式设中英文字体。

    Word 的字体分两个槽：西文（ascii/hAnsi）和中文（eastAsia）。只设 font.name 的话
    中文会退回默认字体，所以要同时写 eastAsia。
    """
    run_or_style.font.name = latin
    run_or_style._element.rPr.rFonts.set(qn("w:eastAsia"), cjk)


def shade(element, fill: str) -> None:
    """给段落或单元格加底纹。"""
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), fill)
    if element.tag.endswith("}tc"):
        element.get_or_add_tcPr().append(shd)
    else:
        element.get_or_add_pPr().append(shd)


def add_field(paragraph, instruction: str, placeholder: str = "") -> None:
    """插入一个 Word 域（页码、目录）。

    域的构造是「开始标记 → 指令 → 分隔 → 占位文字 → 结束标记」。Word 打开时会按指令
    重新计算，占位文字只是没更新之前的显示。
    """
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = instruction
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    run._r.extend([begin, instr, separate])
    if placeholder:
        paragraph.add_run(placeholder)
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    paragraph.add_run()._r.append(end)


def add_runs(paragraph, text: str) -> None:
    """把一行文字里的 **加粗** 和 `代码` 渲染成对应的 run。"""
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            paragraph.add_run(part[2:-2]).bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            set_cjk_font(run, MONO_FONT, MONO_FONT)
            run.font.size = Pt(9.5)
        else:
            paragraph.add_run(part)


def add_heading(document: Document, text: str, level: int, page_break: bool = False) -> None:
    """标题也要渲染行内格式，否则 `model.train()` 这种带反引号的标题会原样显示。"""
    paragraph = document.add_heading("", level=level)
    # 只在需要分页时写这个属性：设成 False 会往 XML 里写一条显式的「关」标记。
    if page_break:
        paragraph.paragraph_format.page_break_before = True
    add_runs(paragraph, text)


def add_caption(document: Document, label: str, text: str) -> None:
    """图表的编号和标题：9 pt 灰色，表题在表上方，图注在图下方。"""
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(8)
    paragraph.paragraph_format.space_after = Pt(4)
    paragraph.paragraph_format.keep_with_next = label.startswith("表")
    run = paragraph.add_run(f"{label}　{text}")
    set_cjk_font(run)
    run.font.size = Pt(9)
    run.font.color.rgb = COLOR_MUTED


def build_styles(document: Document) -> None:
    """设置页面、正文、各级标题、页眉页脚，以及「打开时更新域」。"""
    section = document.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)  # A4
    section.top_margin = section.bottom_margin = Cm(2.54)
    section.left_margin = section.right_margin = Cm(2.54)
    # 封面不要页眉页脚，所以打开「首页不同」。
    section.different_first_page_header_footer = True

    normal = document.styles["Normal"]
    set_cjk_font(normal)
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)

    # 章（##）、节（###）、小节（####）分别映射到 Word 的标题 1 / 2 / 3。
    for name, size, color, before, after in (
        ("Heading 1", 16, COLOR_CHAPTER, 18, 8),
        ("Heading 2", 13, COLOR_SECTION, 12, 6),
        ("Heading 3", 11, COLOR_MUTED, 10, 4),
    ):
        style = document.styles[name]
        set_cjk_font(style)
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = color
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = header.add_run("面向多步任务的 Agent 后训练与行为优化 · 实验报告")
    set_cjk_font(run)
    run.font.size = Pt(9)
    run.font.color.rgb = COLOR_MUTED

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_field(footer, "PAGE")
    for footer_run in footer.runs:
        set_cjk_font(footer_run)
        footer_run.font.size = Pt(9)
        footer_run.font.color.rgb = COLOR_MUTED


def add_cover(document: Document, title: str) -> None:
    """封面：主标题、副标题、方法、日期，单独占一页。"""
    # 报告标题是「实验报告：面向多步任务的 Agent 后训练与行为优化」，冒号前后拆成主副标题。
    subtitle, _, main_title = title.partition("：")
    if not main_title:
        main_title, subtitle = title, ""

    for text, size, color, space_before in (
        # 26 pt 放不下 18 个字的标题，会把「优化」拆到两行，所以用 22 pt。
        (main_title, 22, COLOR_CHAPTER, 130),
        (subtitle, 16, COLOR_SECTION, 12),
        (COVER_METHOD, 11, COLOR_MUTED, 48),
        (COVER_DATE, 11, COLOR_MUTED, 12),
    ):
        if not text:
            continue
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_before = Pt(space_before)
        run = paragraph.add_run(text)
        set_cjk_font(run)
        run.font.size = Pt(size)
        run.font.color.rgb = color
        run.bold = size >= 16


def add_abstract_page(document: Document, paragraphs: list[str]) -> None:
    """摘要页：单独一页，标题进目录。"""
    add_heading(document, "摘要", 1, page_break=True)
    for text in paragraphs:
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.first_line_indent = Pt(21)  # 首行缩进两个字
        add_runs(paragraph, text)


def add_toc_page(document: Document, entries: list[tuple[int, str]]) -> None:
    """目录页：静态的章节列表，单独占一页。

    **为什么不用 TOC 域**：Word 打开时会自动更新域，但 WPS 不认「打开时更新域」这个设置，
    目录会一直显示占位文字。静态列表在哪个软件里都正确，代价是没有页码——
    需要页码的话，在 WPS 里用「引用 → 目录」重新生成一份。
    """
    heading = document.add_paragraph()
    heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
    heading.paragraph_format.page_break_before = True
    heading.paragraph_format.space_before = Pt(24)
    heading.paragraph_format.space_after = Pt(18)
    run = heading.add_run("目　录")
    set_cjk_font(run)
    run.font.size = Pt(18)
    run.bold = True
    run.font.color.rgb = COLOR_CHAPTER

    for level, text in entries:
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.left_indent = Cm(0.8 * (level - 1))
        paragraph.paragraph_format.space_after = Pt(2)
        paragraph.paragraph_format.line_spacing = Pt(15)
        add_runs(paragraph, text)
        # 章加粗、节缩进，两级层次一眼能分开。
        if level == 1:
            for run in paragraph.runs:
                run.bold = True


def add_table(document: Document, rows: list[list[str]]) -> None:
    """把 Markdown 表格渲染成 Word 表格：Table Grid 样式，表头加粗加底纹。"""
    table = document.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for row_index, row in enumerate(rows):
        properties = table.rows[row_index]._tr.get_or_add_trPr()
        properties.append(OxmlElement("w:cantSplit"))
        if row_index == 0:
            properties.append(OxmlElement("w:tblHeader"))
        for column_index, text in enumerate(row):
            cell = table.cell(row_index, column_index)
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.keep_with_next = row_index == 0
            paragraph.paragraph_format.space_after = Pt(2)
            add_runs(paragraph, text)
            for run in paragraph.runs:
                set_cjk_font(run, MONO_FONT if run.font.name == MONO_FONT else LATIN_FONT)
                run.font.size = Pt(9)
                if row_index == 0:
                    run.bold = True
            if row_index == 0:
                shade(cell._tc, FILL_HEADER)
    document.add_paragraph().paragraph_format.space_after = Pt(0)


def add_list(document: Document, items: list[tuple[str, str]]) -> None:
    """列表：自己渲染编号和项目符号，悬挂缩进让折行对齐。

    python-docx 默认的 List Number 样式每条都从 1 重新编号，所以不用它。
    """
    number = 0
    for style, text in items:
        number += 1
        marker = "• " if style == "bullet" else f"{number}. "
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.left_indent = Cm(0.7)
        paragraph.paragraph_format.first_line_indent = Cm(-0.7)
        paragraph.paragraph_format.space_after = Pt(4)
        add_runs(paragraph, marker + text)


def add_code_block(document: Document, lines: list[str]) -> None:
    """代码块：等宽字体加浅灰底纹。"""
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.left_indent = Cm(0.5)
    paragraph.paragraph_format.keep_together = True
    paragraph.paragraph_format.space_after = Pt(10)
    shade(paragraph._p, FILL_CODE)
    for index, line in enumerate(lines):
        run = paragraph.add_run(line)
        if index < len(lines) - 1:
            run.add_break(WD_BREAK.LINE)
        set_cjk_font(run, MONO_FONT, MONO_FONT)
        run.font.size = Pt(9)


def add_image(document: Document, number: int, alt: str, path: Path) -> None:
    """图片：按正文宽度等比缩放、居中，下方加图注。"""
    if not path.exists():
        document.add_paragraph(f"（缺图：{path}）")
        return
    document.add_picture(str(path), width=Cm(15.8))
    document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.paragraphs[-1].paragraph_format.keep_with_next = True
    add_caption(document, f"图 {number}", alt)


def parse_blocks(lines: list[str]) -> list[tuple]:
    """把 Markdown 按行解析成块：("heading", 级别, 文本) / ("para", 文本) / ("table", 行) 等。"""
    blocks: list[tuple] = []
    paragraph: list[str] = []
    table: list[list[str]] = []
    list_items: list[tuple[str, str]] = []
    code: list[str] = []
    in_code = False

    def flush() -> None:
        """把正在累积的段落、表格、列表收尾成块。"""
        if paragraph:
            text = ""
            for line in paragraph:
                text = join(text, line)
            blocks.append(("para", text))
            paragraph.clear()
        if table:
            blocks.append(("table", table.copy()))
            table.clear()
        if list_items:
            blocks.append(("list", list_items.copy()))
            list_items.clear()

    for raw in lines:
        line = raw.rstrip()
        if line.startswith("```"):
            if in_code:
                blocks.append(("code", code.copy()))
                code.clear()
            else:
                flush()
            in_code = not in_code
            continue
        if in_code:
            code.append(line)
            continue

        stripped = line.strip()
        if not stripped or TOC_LINK.match(line):
            flush()
            continue
        if stripped.startswith("表："):
            flush()
            blocks.append(("table_caption", stripped[2:].strip()))
            continue
        if stripped.startswith("|"):
            cells = [cell.strip() for cell in stripped.strip("|").split("|")]
            # 表格的第二行是分隔行（|---|---|），不是数据。
            if not all(set(cell) <= set("-: ") for cell in cells):
                table.append(cells)
            continue

        item = LIST_ITEM.match(line)
        if item:
            if table:
                flush()
            kind = "number" if item.group(2)[0].isdigit() else "bullet"
            list_items.append((kind, item.group(3)))
            continue
        # 缩进的行是上一个列表项的续行。
        if list_items and line.startswith((" ", "\t")):
            kind, text = list_items[-1]
            list_items[-1] = (kind, join(text, stripped))
            continue

        if table or list_items:
            flush()
        if line.startswith("#### "):
            flush()
            blocks.append(("heading", 3, stripped[5:]))
        elif line.startswith("### "):
            flush()
            blocks.append(("heading", 2, stripped[4:]))
        elif line.startswith("## "):
            flush()
            blocks.append(("heading", 1, stripped[3:]))
        elif line.startswith("# "):
            flush()
            blocks.append(("title", stripped[2:]))
        elif IMAGE.match(stripped):
            flush()
            alt, path = IMAGE.match(stripped).groups()
            blocks.append(("image", alt, path))
        else:
            paragraph.append(stripped)
    flush()
    return blocks


def main() -> None:
    """解析报告、写 Word 文档。"""
    blocks = parse_blocks(REPORT.read_text(encoding="utf-8").splitlines())

    title = next((block[1] for block in blocks if block[0] == "title"), "项目报告")
    abstract: list[str] = []
    in_abstract = False
    for block in blocks:
        if block[0] == "heading" and block[2] == "摘要":
            in_abstract = True
            continue
        if block[0] == "heading":
            in_abstract = False
        if in_abstract and block[0] == "para":
            abstract.append(block[1])

    # 正文从「摘要」那一节之后开始：跳过标题、摘要标题和摘要的段落。
    body = [block for block in blocks if block[0] != "title"]
    index = 0
    while index < len(body) and not (body[index][0] == "heading" and body[index][2] == "摘要"):
        index += 1
    index += 1
    while index < len(body) and body[index][0] == "para":
        index += 1
    body = body[index:]

    # 目录收章和节两级（### 往下的太细，不进目录）。
    entries = [(1, "摘要")] + [
        (block[1], block[2]) for block in body if block[0] == "heading" and block[1] <= 2
    ]

    document = Document()
    build_styles(document)
    add_cover(document, title)
    add_abstract_page(document, abstract)
    add_toc_page(document, entries)

    figure_count = 0
    table_count = 0
    first_heading = True
    for block in body:
        kind = block[0]
        if kind == "heading":
            add_heading(document, block[2], block[1], page_break=first_heading)
            first_heading = False
        elif kind == "para":
            add_runs(document.add_paragraph(), block[1])
        elif kind == "table_caption":
            # 表题属于后面那张表：用「下一张表」的编号，等表渲染时再计数。
            add_caption(document, f"表 {table_count + 1}", block[1])
        elif kind == "table":
            table_count += 1
            add_table(document, block[1])
        elif kind == "list":
            add_list(document, block[1])
        elif kind == "code":
            add_code_block(document, block[1])
        elif kind == "image":
            figure_count += 1
            add_image(document, figure_count, block[1], REPORT.parent / block[2])

    document.save(OUTPUT)
    print(f"  {OUTPUT}  {OUTPUT.stat().st_size / 1024:.0f} KB，{figure_count} 张图，{table_count} 张表")


if __name__ == "__main__":
    main()
