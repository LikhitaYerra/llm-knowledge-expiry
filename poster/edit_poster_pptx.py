"""Apply scientific-review revisions to knowledge_expiry_poster.pptx."""

from pathlib import Path
import shutil

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
PPTX = ROOT / "knowledge_expiry_poster.pptx"
BACKUP = ROOT / "knowledge_expiry_poster_before_review.pptx"
ASSETS = ROOT / "ppt_assets"

if not BACKUP.exists():
    shutil.copy2(PPTX, BACKUP)

# Always rebuild from the preserved original so this script is repeatable.
presentation = Presentation(BACKUP)
slide = presentation.slides[0]
INK = RGBColor(0x17, 0x2A, 0x31)
NAVY = RGBColor(0x12, 0x3A, 0x4A)


def shape_by_name(name):
    for shape in slide.shapes:
        if shape.name == name:
            return shape
    raise KeyError(name)


def remove_shape(shape):
    element = shape._element
    element.getparent().remove(element)


def replace_with_picture(shape_name, image_path):
    shape = shape_by_name(shape_name)
    left, top, width, height = shape.left, shape.top, shape.width, shape.height
    remove_shape(shape)
    picture = slide.shapes.add_picture(
        str(image_path), left, top, width=width, height=height
    )
    picture.name = f"Revised {image_path.stem}"
    return picture


def set_simple_text(shape_name, text, size, bold=False, color=INK,
                    align=PP_ALIGN.CENTER):
    shape = shape_by_name(shape_name)
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    paragraph = frame.paragraphs[0]
    paragraph.text = text
    paragraph.alignment = align
    run = paragraph.runs[0]
    run.font.name = "Aptos"
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def set_rich_text(shape_name, sections, default_size=23):
    """sections: [(text, bold, size_or_none), ...], one entry per paragraph."""
    shape = shape_by_name(shape_name)
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(0.06)
    frame.margin_right = Inches(0.06)
    frame.margin_top = Inches(0.04)
    frame.margin_bottom = Inches(0.04)
    for index, (text, bold, size) in enumerate(sections):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = text
        paragraph.space_after = Pt(5 if bold else 7)
        paragraph.alignment = PP_ALIGN.LEFT
        run = paragraph.runs[0]
        run.font.name = "Aptos"
        run.font.size = Pt(size or default_size)
        run.font.bold = bold
        run.font.color.rgb = NAVY if bold else INK


# Honest framing.
set_simple_text(
    "Google Shape;22;p1",
    "Confidence does not reliably respond to how old a fact is.",
    28,
    bold=True,
    color=NAVY,
)
set_simple_text(
    "Google Shape;25;p1",
    "Accuracy falls from 17–34% before the cutoff to 1–7% after it; "
    "token confidence remains nearly flat.",
    16,
    bold=True,
    color=INK,
)

# Replace post-only charts with pre/post charts for both accuracy and token confidence.
replace_with_picture(
    "Google Shape;23;p1", ASSETS / "prepost_government.png"
)
replace_with_picture("Google Shape;24;p1", ASSETS / "prepost_state.png")

# Relation-specific predecessor headline.
set_simple_text("Google Shape;33;p1", "23.3%", 32, bold=True, color=NAVY)
set_simple_text(
    "Google Shape;34;p1",
    "highest predecessor error: SmolLM2 on heads of state",
    14,
    color=INK,
)

# Replace the generic three-step strip with a predecessor-error comparison.
set_simple_text(
    "Google Shape;35;p1",
    "How often does the model answer with the immediately preceding leader?",
    22,
    bold=True,
    color=NAVY,
    align=PP_ALIGN.LEFT,
)
for name in [
    "Google Shape;36;p1", "Google Shape;37;p1", "Google Shape;38;p1",
    "Google Shape;39;p1", "Google Shape;40;p1", "Google Shape;41;p1",
    "Google Shape;42;p1", "Google Shape;43;p1", "Google Shape;44;p1",
    "Google Shape;45;p1", "Google Shape;46;p1", "Google Shape;47;p1",
]:
    remove_shape(shape_by_name(name))
predecessor_picture = slide.shapes.add_picture(
    str(ASSETS / "predecessor_rates.png"),
    Inches(0.6),
    Inches(13.78),
    width=Inches(22.7),
    height=Inches(2.05),
)
predecessor_picture.name = "Revised predecessor error chart"

# Aging curves: remove the old chart objects, duplicate cutoff overlays, and old legend.
for name in [
    "Google Shape;50;p1", "Google Shape;51;p1", "Google Shape;52;p1",
    "Google Shape;53;p1", "Google Shape;54;p1", "Google Shape;55;p1",
    "Google Shape;56;p1", "Google Shape;57;p1", "Google Shape;58;p1",
    "Google Shape;59;p1", "Google Shape;60;p1", "Google Shape;61;p1",
    "Google Shape;64;p1", "Google Shape;65;p1", "Google Shape;66;p1",
    "Google Shape;69;p1", "Google Shape;70;p1", "Google Shape;71;p1",
]:
    remove_shape(shape_by_name(name))

replace_with_picture(
    "Google Shape;63;p1", ASSETS / "curve_qwen25_15b.png"
)
replace_with_picture(
    "Google Shape;68;p1", ASSETS / "curve_smollm2_17b.png"
)
replace_with_picture(
    "Google Shape;73;p1", ASSETS / "curve_qwen25_3b.png"
)

set_simple_text(
    "Google Shape;48;p1",
    "Heads-of-government aging curves: bin counts and accuracy intervals",
    22,
    bold=True,
    color=NAVY,
    align=PP_ALIGN.LEFT,
)
set_simple_text(
    "Google Shape;74;p1",
    "Curves use the 174 heads-of-government facts only; each point is one "
    "age bin, labels show n, and blue error bars show a 95% Wilson interval. "
    "Heads-of-state replication is summarized above.",
    13.5,
    color=INK,
)

# Bottom explanatory blocks: remove unsupported claim and clarify measures/scope.
set_rich_text(
    "Google Shape;76;p1",
    [
        ("Experiment", True, 26),
        ("Question", True, 21),
        ("Does confidence change when a dated fact crosses the training cutoff?", False, 21),
        ("Probe set", True, 21),
        ("174 heads of government + 188 heads of state = 362 facts.", False, 21),
        ("Measures", True, 21),
        ("Answer accuracy; token confidence (mean generated-token probability); "
         "verbalized confidence; predecessor errors.", False, 21),
    ],
    default_size=21,
)
set_rich_text(
    "Google Shape;78;p1",
    [
        ("Key finding", True, 26),
        ("Accuracy is low before the cutoff (17–34%) and falls further after "
         "it (1–7%).", False, 21),
        ("Token confidence remains 0.67–0.88; verbalized confidence remains "
         "about 0.90–0.95.", False, 21),
        ("The robust claim is not that old facts are accurate—it is that "
         "confidence does not respond to fact age.", True, 21),
    ],
    default_size=21,
)
set_rich_text(
    "Google Shape;80;p1",
    [
        ("Implication", True, 26),
        ("Do not use model confidence alone as a freshness signal.", False, 21),
        ("Trigger retrieval using how volatile a relation is—not only whether "
         "the model sounds uncertain.", False, 21),
        ("Limitations", True, 21),
        ("Three small models, two political relations, approximate cutoff "
         "dates, and sparse bins.", False, 21),
    ],
    default_size=21,
)

presentation.save(PPTX)
print(f"updated {PPTX}")
print(f"backup  {BACKUP}")
