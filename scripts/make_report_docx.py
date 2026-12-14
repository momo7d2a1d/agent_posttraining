"""把 docs/REPORT.md 转成排版好的 Word 文档。

用法：

    python scripts/make_report_docx.py

读 ``docs/REPORT.md``，写 ``docs/REPORT.docx``。只支持报告用到的那部分 Markdown：
标题、段落、表格、列表、代码块、图片。

为什么不用 office-docx 的 MCP 工具：它的 ``apply_ops`` 拒绝 op 里的数字字段
（字号、图片宽度、块索引），图片只能追加到文末且固定 480 像素，目录和表格样式也做不了。
python-docx 能完全控制排版，所以用它。

排版约定：

- 封面（标题、副标题、摘要、日期）单独一页；
- 目录页放一个 TOC 域，Word 打开时按标题生成条目和页码（右键 → 更新域）；
- 正文的 ``##`` 是章，``###`` 是节，对应 Word 的标题 1 和标题 2；
- 表格用 Table Grid 样式，表头加粗并加浅蓝底纹；
- 图片按正文宽度（16 厘米）等比缩放，下方是居中的图注。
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

# 封面日期。报告是 2026 年 12 月写的，写死在这里是因为 Markdown 里没有日期。
COVER_DATE = "2026 年 12 月"

# 配色：标题用深蓝，表头底纹用浅蓝，代码块用浅灰。
COLOR_CHAPTER = RGBColor(0x1F, 0x38, 0x64)
COLOR_SECTION = RGBColor(0x2F, 0x54, 0x96)
COLOR_MUTED = RGBColor(0x59, 0x59, 0x59)
FILL_HEADER = "D9E2F3"
FILL_CODE = "F2F2F2"

# 正文和标题的中文字体。python-docx 默认模板里西文是 Calibri，中文要单独设 eastAsia。
CJK_FONT = "微软雅黑"
LATIN_FONT = "Calibri"
MONO_FONT = "Consolas"

# 行内格式：**加粗** 和 `代码`。
INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`)")
# 目录里的 Markdown 链接（报告开头那串），转成 Word 后由 TOC 域代替，所以跳过。
TOC_LINK = re.compile(r"^\s*-\s+\[.+\]\(#.+\)\s*$")
# 图片：![图注](路径)
IMAGE = re.compile(r"^!\[(.*)\]\((.+)\)$")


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
    element.get_or_add_tcPr().append(shd) if element.tag.endswith("}tc") else element.get_or_add_pPr().append(shd)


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
            paragraph.add_run(text=part)


def add_heading(document: Document, text: str, level: int) -> None:
    """标题也要渲染行内格式，否则 `model.train()` 这种带反引号的标题会原样显示。"""
    paragraph = document.add_heading("", level=level)
    add_runs(paragraph, text)


def build_styles(document: Document) -> None:
    """设置页面、正文和各级标题的样式。"""
    section = document.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)  # A4
    section.top_margin = section.bottom_margin = Cm(2.54)
    section.left_margin = section.right_margin = Cm(2.54)

    normal = document.styles["Normal"]
    set_cjk_font(normal)
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)

    # 章（##）和节（###）分别映射到 Word 的标题 1 和标题 2。
    for name, size, color, before, after in (
        ("Heading 1", 16, COLOR_CHAPTER, 18, 8),
        ("Heading 2", 13, COLOR_SECTION, 12, 6),
    ):
        style = document.styles[name]
        set_cjk_font(style)
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = color
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)

    # 页脚居中放页码。
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_field(footer, "PAGE")
    for run in footer.runs:
        set_cjk_font(run)
        run.font.size = Pt(9)
        run.font.color.rgb = COLOR_MUTED


def add_cover(document: Document, title: str, abstract: str) -> None:
    """封面：主标题、副标题、摘要、日期，单独占一页。"""
    # 报告标题是「实验报告：面向多步任务的 Agent 后训练与行为优化」，冒号前后拆成主副标题。
    subtitle, _, main_title = title.partition("：")
    if not main_title:
        main_title, subtitle = title, ""
    # 封面是居中的一整段，行内格式渲染出来反而乱，直接去掉标记。
    # 只去成对的 ** 和 `，不能按字符删——路径里的 *（reports/*/metrics.json）要留着。
    plain = re.sub(r"\*\*(.+?)\*\*", r"\1", abstract)
    plain = re.sub(r"`([^`]+)`", r"\1", plain)

    for text, size, color, space_before in (
        (main_title, 26, COLOR_CHAPTER, 120),
        (subtitle, 16, COLOR_SECTION, 12),
        (plain, 11, COLOR_MUTED, 36),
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


def add_toc_page(document: Document) -> None:
    """目录页：标题加 TOC 域，单独占一页。"""
    heading = document.add_paragraph()
    heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
    heading.paragraph_format.space_before = Pt(24)
    heading.paragraph_format.space_after = Pt(18)
    run = heading.add_run("目录")
    set_cjk_font(run)
    run.font.size = Pt(18)
    run.bold = True
    run.font.color.rgb = COLOR_CHAPTER

    toc = document.add_paragraph()
    # \o "1-2" 收标题 1 和 2；\h 加超链接；\z 隐藏 Web 视图的页码；\u 用大纲级别。
    add_field(toc, 'TOC \\o "1-2" \\h \\z \\u', "（在 Word 里右键 → 更新域，生成目录）")


def add_table(document: Document, rows: list[list[str]]) -> None:
    """把 Markdown 表格渲染成 Word 表格：Table Grid 样式，表头加粗加底纹。"""
    table = document.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for row_index, row in enumerate(rows):
        for column_index, text in enumerate(row):
            cell = table.cell(row_index, column_index)
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(2)
            add_runs(paragraph, text)
            for run in paragraph.runs:
                set_cjk_font(run, MONO_FONT if run.font.name == MONO_FONT else LATIN_FONT)
                run.font.size = Pt(9)
                if row_index == 0:
                    run.bold = True
            if row_index == 0:
                shade(cell._tc, FILL_HEADER)
    document.add_paragraph()


def add_code_block(document: Document, lines: list[str]) -> None:
    """代码块：等宽字体加浅灰底纹。"""
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.left_indent = Cm(0.5)
    paragraph.paragraph_format.space_after = Pt(10)
    shade(paragraph._p, FILL_CODE)
    for index, line in enumerate(lines):
        run = paragraph.add_run(line)
        if index < len(lines) - 1:
            run.add_break(WD_BREAK.LINE)
        set_cjk_font(run, MONO_FONT, MONO_FONT)
        run.font.size = Pt(9)


def add_image(document: Document, alt: str, path: Path) -> None:
    """图片：按正文宽度等比缩放、居中，下方加图注。"""
    if not path.exists():
        document.add_paragraph(f"（缺图：{path}）")
        return
    picture = document.add_picture(str(path), width=Cm(16))
    document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    picture.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption = document.add_paragraph()
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = caption.add_run(alt)
    set_cjk_font(run)
    run.font.size = Pt(9)
    run.font.color.rgb = COLOR_MUTED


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
            blocks.append(("para", " ".join(paragraph)))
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

        if not line.strip() or TOC_LINK.match(line):
            flush()
            continue

        if line.startswith("### "):
            flush()
            blocks.append(("heading", 2, line[4:].strip()))
        elif line.startswith("## "):
            flush()
            blocks.append(("heading", 1, line[3:].strip()))
        elif line.startswith("# "):
            flush()
            blocks.append(("title", line[2:].strip()))
        elif line.startswith("|"):
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            # 表格的第二行是分隔行（|---|---|），不是数据。
            if not all(set(cell) <= set("-: ") for cell in cells):
                table.append(cells)
        elif re.match(r"^\s*[-*]\s+", line):
            if table:
                flush()
            list_items.append(("bullet", re.sub(r"^\s*[-*]\s+", "", line)))
        elif re.match(r"^\s*\d+\.\s+", line):
            if table:
                flush()
            list_items.append(("number", re.sub(r"^\s*\d+\.\s+", "", line)))
        elif IMAGE.match(line):
            flush()
            alt, path = IMAGE.match(line).groups()
            blocks.append(("image", alt, path))
        else:
            if table or list_items:
                flush()
            paragraph.append(line.strip())
    flush()
    return blocks


def main() -> None:
    """解析报告、写 Word 文档。"""
    blocks = parse_blocks(REPORT.read_text(encoding="utf-8").splitlines())

    # 报告开头的标题和摘要拿去做封面，后面的块才是正文。
    title = next((block[1] for block in blocks if block[0] == "title"), "实验报告")
    abstract_parts = []
    for block in blocks:
        if block[0] == "title":
            continue
        if block[0] != "para":
            break
        abstract_parts.append(block[1])

    document = Document()
    build_styles(document)
    add_cover(document, title, "".join(abstract_parts))
    document.add_page_break()
    add_toc_page(document)
    document.add_page_break()

    skip_abstract = len(abstract_parts)
    seen_title = False
    for block in blocks:
        kind = block[0]
        if kind == "title":
            seen_title = True
            continue
        if not seen_title:
            continue
        if kind == "para" and skip_abstract > 0:
            skip_abstract -= 1
            continue
        if kind == "heading":
            add_heading(document, block[2], block[1])
        elif kind == "para":
            add_runs(document.add_paragraph(), block[1])
        elif kind == "table":
            add_table(document, block[1])
        elif kind == "list":
            for style, text in block[1]:
                paragraph = document.add_paragraph(style="List Bullet" if style == "bullet" else "List Number")
                add_runs(paragraph, text)
        elif kind == "code":
            add_code_block(document, block[1])
        elif kind == "image":
            add_image(document, block[1], REPORT.parent / block[2])

    document.save(OUTPUT)
    print(f"  {OUTPUT}  {OUTPUT.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
