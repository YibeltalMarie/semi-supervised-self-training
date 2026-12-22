"""Builds presentation/measuring_the_gap.pptx. Every result is read from results/."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from selftrain.reporting.load import load_runs, rounds_frame, self_training

RESULTS = Path("results")
OUT = Path("presentation/measuring_the_gap.pptx")
NIGHT, INK, MUTED = (
    RGBColor(0x14, 0x21, 0x3D),
    RGBColor(0x19, 0x19, 0x19),
    RGBColor(0x5A, 0x5F, 0x6B),
)
WHITE, TINT = RGBColor(0xFF, 0xFF, 0xFF), RGBColor(0xEE, 0xF2, 0xF8)
BLUE, ORANGE = RGBColor(0x25, 0x7D, 0xE0), RGBColor(0xD9, 0x56, 0x16)
LEFT, WIDTH = 0.6, 12.1


def typeset(text: str) -> str:
    """Real minus signs, and numbers that never part from their unit."""
    text = re.sub(r"(?<![\w.])-(?=\d)", "\u2212", text)
    return re.sub(r"(?<=\d) (?=%|points)", "\u00a0", text)


class Deck:
    def __init__(self) -> None:
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(13.333), Inches(7.5)

    def slide(self, title: str, notes: str, dark: bool = False):
        slide = self.prs.slides.add_slide(self.prs.slide_layouts[5])  # "Title Only"
        if dark:
            slide.background.fill.solid()
            slide.background.fill.fore_color.rgb = NIGHT
        head = slide.shapes.title
        head.left, head.top = Inches(LEFT), Inches(2.3 if dark else 0.45)
        head.width, head.height = Inches(WIDTH), Inches(1.3 if dark else 0.95)
        head.text_frame.word_wrap = True
        head.text_frame.vertical_anchor = MSO_ANCHOR.BOTTOM if dark else MSO_ANCHOR.MIDDLE
        head.text_frame.margin_left = 0
        self._write(head.text_frame, [title], 48 if dark else 32, WHITE if dark else NIGHT, True)
        slide.notes_slide.notes_text_frame.text = notes
        return slide

    @staticmethod
    def _write(frame, lines, size, color, bold=False, align=PP_ALIGN.LEFT, gap=6) -> None:
        for i, line in enumerate(lines):
            para = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            para.alignment, para.space_after = align, Pt(gap)
            run = para.add_run()
            run.text = typeset(line)
            run.font.size, run.font.bold, run.font.name = Pt(size), bold, "Calibri"
            run.font.color.rgb = color

    def text(self, slide, box, lines, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT, gap=6):
        shape = slide.shapes.add_textbox(*(Inches(v) for v in box))
        shape.text_frame.word_wrap = True
        shape.text_frame.margin_left = shape.text_frame.margin_right = 0
        self._write(shape.text_frame, lines, size, color, bold, align, gap)
        return shape

    def card(self, slide, box, head: str, body: str, fill=TINT, head_color=NIGHT):
        shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, *(Inches(v) for v in box))
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
        shape.line.fill.background()
        shape.shadow.inherit = False
        frame = shape.text_frame
        frame.word_wrap, frame.vertical_anchor = True, MSO_ANCHOR.TOP
        frame.margin_left = frame.margin_right = Inches(0.22)
        frame.margin_top = Inches(0.18)
        self._write(frame, [head], 20, head_color, True)
        para = frame.add_paragraph()
        run = para.add_run()
        run.text = body
        para.alignment = PP_ALIGN.LEFT
        run.font.size, run.font.name, run.font.color.rgb = Pt(16), "Calibri", INK

    def picture(self, slide, name: str, box, alt: str) -> None:
        """Place a figure inside ``box`` without distorting it."""
        path = RESULTS / "figures" / f"{name}.png"
        width, height = Image.open(path).size
        x, y, w, h = box
        scale = min(w / width, h / height)
        pic = slide.shapes.add_picture(
            str(path),
            Inches(x + (w - width * scale) / 2),
            Inches(y),
            Inches(width * scale),
            Inches(height * scale),
        )
        pic._element.nvPicPr.cNvPr.set("descr", alt)

    def table(self, slide, rows, widths, top, size=16, row_height=0.55) -> None:
        shape = slide.shapes.add_table(
            len(rows), len(rows[0]), Inches(LEFT), Inches(top), Inches(sum(widths)),
            Inches(row_height * len(rows)),
        )  # fmt: skip
        for column, width in zip(shape.table.columns, widths, strict=True):
            column.width = Inches(width)
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                cell = shape.table.cell(r, c)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.fill.solid()
                cell.fill.fore_color.rgb = NIGHT if r == 0 else (TINT if r % 2 else WHITE)
                bad = value.startswith(("Wrong", "Not "))
                color = WHITE if r == 0 else (ORANGE if bad else INK)
                self._write(cell.text_frame, [value], size, color, r == 0 or bad, gap=0)


def table(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / "tables" / f"{name}.csv", dtype=str)


def mean(cell: str) -> str:
    return cell.split(" ± ")[0]


def build() -> None:
    frame = rounds_frame(load_runs(RESULTS))
    core = table("core_comparison").set_index("tau")
    sweep = table("threshold_sweep").set_index("tau")
    shoot = table("filter_shootout").set_index("Filter")
    errors = table("error_fate").set_index("Run")
    main = core.loc["0.95"]
    deck = Deck()

    s = deck.slide(
        "Measuring the Gap",
        "One sentence: I built a model that teaches itself, and then measured whether it can tell "
        "its good answers from its bad ones.",
        dark=True,
    )
    deck.text(
        s, (LEFT, 3.8, 11, 1.4),
        ["A self-training system with measured verification quality",
         "iCog Labs AI internship  ·  Teaching Itself  ·  24 December 2026"],
        22, RGBColor(0xC9, 0xD6, 0xEA), gap=10,
    )  # fmt: skip

    s = deck.slide(
        "Self-training helped a little; real labels would have helped a lot",
        "Fashion-MNIST, 100 labels, 59,900 unlabelled images, three seeds. The control gets the "
        "same number of added labels as the self-training run, but real ones.",
    )
    stats = [
        (main["Round 0 (%)"], "Round 0", "100 real labels", MUTED),
        (
            main["Self-training (%)"],
            "Self-training",
            "plus labels the model trusts (tau = 0.95)",
            BLUE,
        ),
        (main["Control, M real labels (%)"], "Control", "plus as many real labels", NIGHT),
    ]
    for i, (value, head, body, color) in enumerate(stats):
        x = LEFT + i * 4.1
        deck.text(s, (x, 2.0, 3.9, 1.5), [f"{mean(value)} %"], 66, color, True)
        deck.text(s, (x, 3.4, 3.7, 1.6), [head], 24, INK, True)
        deck.text(
            s, (x, 3.95, 3.6, 1.0), [body, f"± {value.split(' ± ')[1]} over 3 seeds"], 16, MUTED
        )
    deck.text(
        s, (LEFT, 5.7, WIDTH, 1),
        ["The images were there. The quality of the labels was the limit."], 24, NIGHT, True,
    )  # fmt: skip

    s = deck.slide(
        "The loop has four steps, and one real decision",
        "Verify is the only real choice; the rest is ordinary supervised training. train() restarts "
        "from scratch each round so that errors can only travel through the labels.",
    )
    steps = [
        ("1  Generate", "Label the whole pool with the current model"),
        ("2  Verify", "Score each label and accept the trusted ones"),
        ("3  Commit", "Real seed, always, plus this round's accepted labels"),
        ("4  Distill", "Retrain from scratch, 600 steps"),
    ]
    for i, (head, body) in enumerate(steps):
        fill = RGBColor(0xFD, 0xE6, 0xDA) if i == 1 else TINT
        deck.card(s, (LEFT + i * 3.08, 1.8, 2.86, 1.9), head, body, fill)
    deck.text(
        s, (LEFT, 4.2, WIDTH, 2.6),
        ["Condition for improvement: verifying must be easier than generating",
         "Measured each round as Δacc (accepted minus pool accuracy) and as AUROC",
         "Fixed in advance: tau = 0.95, 8 rounds, hard labels",
         "Learning rate and dropout: cross-validated on the labelled seeds only"],
        20, INK, gap=12,
    )  # fmt: skip

    s = deck.slide(
        "Ground truth cannot leak, by construction",
        "If asked: splits.py does read labels once, to play the annotator for the 100 seed images. "
        "The control is the one declared exception and is not part of the system.",
    )
    guards = [
        ("No way in", "The training code's data object has no field for pool or test labels."),
        ("No way back", "The loop is a generator: it hands out results and receives nothing."),
        ("Checked imports", "A script follows every import chain and fails if training code can reach the Oracle."),
        ("Checked behaviour", "A test scrambles every hidden label. Not one training decision changes."),
    ]  # fmt: skip
    for i, (head, body) in enumerate(guards):
        deck.card(s, (LEFT + (i % 2) * 6.15, 1.8 + (i // 2) * 2.4, 5.85, 2.1), head, body)

    s = deck.slide(
        "Accuracy rises while the labels it learns from get worse",
        "Orange is what the assignment asks us to watch. It is invisible in a real project; we can "
        "plot it only because we hid labels we already had.",
    )
    deck.picture(
        s, "two_curves", (LEFT, 1.55, 8.1, 5.5), "Test and pseudo-label accuracy per round"
    )
    rounds = table("per_round").set_index("Round")
    column = "Pseudo-label acc., accepted (%)"
    deck.text(
        s, (9.1, 2.0, 3.6, 4.5),
        [f"Test accuracy: {mean(rounds.loc['0', 'Test acc. (%)'])} to "
         f"{mean(rounds.loc['8', 'Test acc. (%)'])} %",
         f"Accepted labels: {mean(rounds.loc['1', column])} to {mean(rounds.loc['8', column])} %",
         f"Mean confidence: {mean(rounds.loc['1', 'Mean confidence (%)'])} to "
         f"{mean(rounds.loc['8', 'Mean confidence (%)'])} %",
         "More confident, less correct: confirmation bias"],
        20, INK, gap=16,
    )  # fmt: skip

    s = deck.slide(
        "Where it breaks: at tau = 0.999 the Shirt class disappears",
        "Few shirts pass the bar, so the next model sees fewer, so fewer pass. In two of three seeds "
        "Shirt recall reaches zero from round 3. The headline number goes up throughout.",
    )
    high = self_training(frame)[lambda f: f.experiment == "tau_high"].sort_values("round")
    data = CategoryChartData()
    data.categories = [str(r) for r in sorted(high["round"].unique())]
    data.add_series(
        "Overall accuracy, mean", list(100 * high.groupby("round").test_accuracy.mean())
    )
    for seed, run in high.groupby("seed"):
        shirts = [100 * recall[6] for recall in run.test_recall_per_class]
        data.add_series(f"Shirt recall, seed {seed}", shirts)
    chart = s.shapes.add_chart(
        XL_CHART_TYPE.LINE, Inches(LEFT), Inches(1.6), Inches(7.9), Inches(5.4), data
    ).chart
    chart.font.size, chart.font.name, chart.font.color.rgb = Pt(14), "Calibri", MUTED
    chart.has_legend, chart.legend.include_in_layout = True, False
    chart.legend.position = XL_LEGEND_POSITION.BOTTOM
    chart.value_axis.maximum_scale, chart.value_axis.minimum_scale = 80, 0
    chart.value_axis.major_gridlines.format.line.color.rgb = RGBColor(0xE7, 0xE7, 0xE7)
    chart.value_axis.format.line.fill.background()
    for axis, label in ((chart.value_axis, "%"), (chart.category_axis, "Round")):
        axis.has_title = True
        axis.axis_title.text_frame.text = label
        axis.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
    colors = [BLUE, ORANGE, RGBColor(0xF2, 0xA6, 0x00), RGBColor(0x00, 0x8A, 0x17)]
    for series, color in zip(chart.plots[0].series, colors, strict=True):
        series.smooth = False
        series.format.line.color.rgb, series.format.line.width = color, Pt(3)
    deck.text(
        s, (9.0, 2.0, 3.7, 4.5),
        ["Few shirts pass the bar",
         "The next model sees fewer shirts",
         "Even fewer pass",
         f"Average change in Shirt recall: {sweep.loc['0.999', 'Worst class change'].split()[-1]} points",
         f"Overall accuracy: {sweep.loc['0.999', 'Gain (points)'].split(' ± ')[0]} points"],
        20, INK, gap=16,
    )  # fmt: skip

    s = deck.slide(
        "I predicted the opposite, in writing, before the runs",
        "The predictions were committed to Git before any run started. I expected no filtering to be "
        "the failure. Selective filtering was.",
    )
    low = sweep.loc["0.5"]
    deck.table(
        s,
        [
            ["Prediction", "Outcome", "What happened"],
            ["tau = 0.5 breaks: no gain", "Wrong", f"Gained {mean(low['Gain (points)'])} points"],
            ["tau = 0.95 is the best setting", "Not supported",
             f"{mean(sweep.loc['0.95', 'Final test acc. (%)'])} % against "
             f"{mean(sweep.loc['0.999', 'Final test acc. (%)'])} % at 0.999: a tie"],
            ["Confidence rises over rounds", "Right", "In every setting"],
            ["Accepted labels get worse over rounds", "Right at 0.95 and 0.999",
             "Slightly better at 0.5"],
            ["Real labels win by 5 points or more", "Right", "By 14 to 15 points"],
        ],
        [4.9, 2.9, 4.3], 1.75, 18, 0.75,
    )  # fmt: skip

    random_errors = errors.loc["topk_random"]
    s = deck.slide(
        "Errors stick once trained on, though most return anyway",
        "With random acceptance, chance decides which errors are trained on. That makes this a fair "
        "comparison. Under a confidence filter the accepted errors were more confident to begin with.",
    )
    for i, (value, body, color) in enumerate(
        [
            (random_errors["Repeated if accepted (%)"], "of wrong labels came back after being trained on", ORANGE),
            (random_errors["Repeated if rejected (%)"], "came back without being trained on", MUTED),
        ]
    ):  # fmt: skip
        deck.text(s, (LEFT, 1.8 + 2.1 * i, 4.2, 1.1), [f"{mean(value)} %"], 54, color, True)
        deck.text(s, (LEFT, 2.85 + 2.1 * i, 3.9, 0.9), [body], 18, INK)
    deck.text(s, (LEFT, 6.05, 4.0, 0.9), ["Random acceptance, three seeds"], 14, MUTED)
    deck.picture(
        s, "confirmation_bias", (5.0, 1.8, 7.8, 5.0), "Confidence against correctness at tau 0.95"
    )
    deck.text(s, (5.0, 6.05, 7.7, 0.6), ["Charts: confidence filter, tau = 0.95"], 14, MUTED)

    s = deck.slide(
        "Extension: at an equal budget, the best verifiers lost to chance",
        "Consistency collapsed because my models never trained on augmented images. That is a flaw "
        "of my design, not of the idea.",
    )
    deck.picture(
        s, "filter_shootout", (LEFT, 1.55, 8.6, 5.4), "AUROC and accuracy of eight filters"
    )
    label = "Pseudo acc., final (%)"
    deck.text(
        s, (9.5, 1.8, 3.3, 5),
        ["Every filter accepts 20,000 labels per round",
         f"Confidence: labels {mean(shoot.loc['confidence', label])} % correct, "
         f"gain {mean(shoot.loc['confidence', 'Gain (points)'])}",
         f"Random: labels {mean(shoot.loc['random', label])} % correct, "
         f"gain {mean(shoot.loc['random', 'Gain (points)'])}",
         "No clear winner among the real filters"],
        20, INK, gap=16,
    )  # fmt: skip

    s = deck.slide(
        "A bigger gap did not mean a bigger gain",
        "The right panel was chosen after seeing the results, so it is a hypothesis. Budget also "
        "differs between the orange and blue points.",
    )
    deck.picture(s, "gap_vs_outcome", (LEFT, 1.5, 12.1, 4.5), "Gap and coverage against gain")
    deck.text(
        s, (LEFT, 6.35, WIDTH, 0.8),
        ["The gap measures how clean the accepted labels are, not which classes are missing."],
        22, NIGHT, True,
    )  # fmt: skip

    s = deck.slide(
        "Four hypotheses: one supported, with a condition",
        "Reported as found. Three seeds, one dataset, one network.",
    )
    entropy = shoot.loc["confidence"]
    signals = table("signal_correlations")
    strongest = signals.iloc[:, 1].map(lambda v: abs(float(mean(v)))).max()
    deck.table(
        s,
        [
            ["Hypothesis", "Verdict", "Evidence"],
            ["H1  A larger gap gives more improvement", "Not supported",
             "Random gained; all seven real filters lost"],
            ["H2  Confidence is weaker than an alternative", "Not established",
             "Ensemble and margin lead, but within the spread"],
            ["H3  Class skew grows under confidence", "Supported at a fixed budget",
             f"Class entropy {mean(entropy['Class entropy, round 1'])} to "
             f"{mean(entropy['Class entropy, final'])}"],
            ["H4  A label-free signal tracks label accuracy", "Not supported",
             f"Largest mean within-run correlation: {strongest:.2f}"],
        ],
        [4.9, 2.9, 4.3], 1.75, 18, 0.85,
    )  # fmt: skip

    s = deck.slide(
        "Clean labels were not enough; the missing classes may be why",
        "Then the demo: notebooks/demo.ipynb. Part 1 runs from saved results, part 2 trains live.",
        dark=True,
    )
    deck.text(
        s, (LEFT, 3.9, 11.5, 2.4),
        ["This fits the logs, but I found it afterwards, so it still needs its own test.",
         "Next: cap accepted labels per class. If coverage is the cause, strong filters should then beat random.",
         "Demo: notebooks/demo.ipynb"],
        22, RGBColor(0xC9, 0xD6, 0xEA), gap=12,
    )  # fmt: skip

    OUT.parent.mkdir(exist_ok=True)
    deck.prs.save(OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    build()
