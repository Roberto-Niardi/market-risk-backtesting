"""Build the English portfolio reports from the saved aggregate results."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

from matplotlib import get_data_path
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path as MathPath
from matplotlib.textpath import TextPath
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
INK = colors.HexColor("#142B3A")
NAVY = colors.HexColor("#194C68")
TEAL = colors.HexColor("#158078")
GRAY = colors.HexColor("#50636E")
PALE = colors.HexColor("#EDF4F6")
LINE = colors.HexColor("#D5E2E7")
REJECT = colors.HexColor("#F8E3DE")
W, H = A4
M = 43
CW = W - 2*M
pdfmetrics.registerFont(TTFont("STIXMathItalic", str(
    Path(get_data_path()) / "fonts" / "ttf" / "STIXGeneralItalic.ttf")))


def read_csv(path):
    with (RESULTS / path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads((RESULTS / path).read_text(encoding="utf-8"))


def num(row, key):
    return float(row[key])


def pct(number, digits=2):
    return f"{100 * float(number):.{digits}f}%"


def pval(number):
    n = float(number)
    return f"{n:.3f}" if n >= .001 else f"{n:.2e}"


def model_name(row):
    return row["model"].capitalize()


def ci(row, lower, upper, scale=1, digits=3):
    return f"[{num(row, lower)*scale:.{digits}f}, {num(row, upper)*scale:.{digits}f}]"


class Report:
    def __init__(self, filename, title, pages):
        self.c = canvas.Canvas(str(REPORTS / filename), pagesize=A4, pageCompression=1)
        self.c.setTitle(title)
        self.c.setAuthor("Roberto Niardi")
        self.title = title
        self.pages = pages
        self.page = 0

    def begin(self, heading, subtitle):
        self.page += 1
        c = self.c
        c.setFillColor(NAVY)
        c.rect(0, H-7, W, 7, fill=1, stroke=0)
        c.setFont("Helvetica-Bold", 9)
        c.drawString(M, H-32, "ROBERTO NIARDI  /  QUANTITATIVE FINANCE PORTFOLIO")
        c.setFillColor(TEAL)
        c.setFont("Helvetica-Bold", 9)
        c.drawRightString(W-M, H-32, "PROJECT 02")
        self.y = H-55
        self.para(heading, size=24, leading=28, bold=True, gap=4, color=INK)
        self.para(subtitle, size=10, leading=14, color=GRAY, gap=12)
        c.setStrokeColor(LINE)
        c.line(M, self.y, W-M, self.y)
        self.y -= 13

    def para(self, s, size=10.4, leading=None, bold=False, gap=7, color=INK, width=CW):
        style = ParagraphStyle("body", fontName="Helvetica-Bold" if bold else "Helvetica",
                               fontSize=size, leading=leading or size*1.35, textColor=color,
                               spaceAfter=0, allowWidows=0, allowOrphans=0)
        obj = Paragraph(s, style)
        _, height = obj.wrap(width, H)
        self.y -= height
        self.check()
        obj.drawOn(self.c, M, self.y)
        self.y -= gap

    def section(self, text):
        self.y -= 3
        self.para(text, size=12, bold=True, color=NAVY, gap=5)

    def callout(self, s):
        style = ParagraphStyle("call", fontName="Helvetica-Bold", fontSize=10.6,
                               leading=14.5, textColor=NAVY)
        paragraph = Paragraph(s, style)
        _, h = paragraph.wrap(CW-24, H)
        self.y -= h+20
        self.check()
        self.c.setFillColor(PALE)
        self.c.roundRect(M, self.y, CW, h+20, 6, stroke=0, fill=1)
        self.c.setFillColor(TEAL)
        self.c.rect(M, self.y, 3, h+20, fill=1, stroke=0)
        paragraph.drawOn(self.c, M+12, self.y+10)
        self.y -= 9

    def formula(self, latex, size=15):
        """Draw MathText's STIX glyph outlines directly as PDF vector paths."""
        glyphs = TextPath((0, 0), "$" + latex + "$", size=size,
                          prop=FontProperties(math_fontfamily="stix"),
                          usetex=False)
        bounds = glyphs.get_extents()
        scale = min(1.0, (CW - 24) / bounds.width)
        w, h = bounds.width * scale, bounds.height * scale
        box_height = max(29, h + 14)
        self.y -= box_height
        self.check()
        self.c.setFillColor(PALE)
        self.c.roundRect(M, self.y, CW, box_height, 4, stroke=0, fill=1)
        self.c.saveState()
        self.c.translate(M + (CW - w)/2 - bounds.x0*scale,
                         self.y + (box_height - h)/2 - bounds.y0*scale)
        self.c.scale(scale, scale)
        self.c.setFillColor(NAVY)
        outline = self.c.beginPath()
        current = (0.0, 0.0)
        for vertices, code in glyphs.iter_segments(curves=True, simplify=False):
            if code == MathPath.MOVETO:
                outline.moveTo(*vertices)
                current = tuple(vertices)
            elif code == MathPath.LINETO:
                outline.lineTo(*vertices)
                current = tuple(vertices)
            elif code == MathPath.CURVE3:
                # Convert a quadratic Bezier to an equivalent cubic.
                x0, y0 = current
                x1, y1, x2, y2 = vertices
                outline.curveTo(x0 + 2*(x1-x0)/3, y0 + 2*(y1-y0)/3,
                                x2 + 2*(x1-x2)/3, y2 + 2*(y1-y2)/3, x2, y2)
                current = (x2, y2)
            elif code == MathPath.CURVE4:
                outline.curveTo(*vertices)
                current = tuple(vertices[-2:])
            elif code == MathPath.CLOSEPOLY:
                outline.close()
            else:
                raise ValueError(f"Unexpected math path operation: {code}")
        self.c.drawPath(outline, stroke=0, fill=1, fillMode=0)
        self.c.restoreState()
        self.y -= 5

    def table(self, headers, rows, widths, font=9.0, pad=5.5, flag_cells=()):
        hstyle = ParagraphStyle("th", fontName="Helvetica-Bold", fontSize=font,
                                leading=font*1.16, textColor=colors.white)
        bstyle = ParagraphStyle("td", fontName="Helvetica", fontSize=font,
                                leading=font*1.19, textColor=INK)
        data = [[Paragraph(escape(str(x)), hstyle) for x in headers]]
        data += [[Paragraph(escape(str(x)), bstyle) for x in row] for row in rows]
        table = Table(data, colWidths=widths, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,0),NAVY),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,PALE]),
            ("VALIGN",(0,0),(-1,-1),"TOP"),
            ("LEFTPADDING",(0,0),(-1,-1),pad),
            ("RIGHTPADDING",(0,0),(-1,-1),pad),
            ("TOPPADDING",(0,0),(-1,-1),pad),
            ("BOTTOMPADDING",(0,0),(-1,-1),pad),
            ("LINEBELOW",(0,-1),(-1,-1),.6,LINE)
        ] + [("BACKGROUND",(col,row+1),(col,row+1),REJECT) for row,col in flag_cells]))
        _, h = table.wrap(CW, H)
        self.y -= h
        self.check()
        table.drawOn(self.c, M, self.y)
        self.y -= 8

    def image(self, filename, max_height, width=CW):
        reader = ImageReader(str(RESULTS / "figures" / filename))
        iw, ih = reader.getSize()
        scale = min(width/iw, max_height/ih)
        w, h = iw*scale, ih*scale
        self.y -= h
        self.check()
        self.c.drawImage(reader, M+(CW-w)/2, self.y, width=w, height=h)
        self.y -= 7

    def check(self):
        if self.y < 48:
            raise RuntimeError(f"Page {self.page} overflows ({self.y:.1f} pts)")

    def end(self):
        self.check()
        c = self.c
        c.setStrokeColor(LINE)
        c.line(M, 37, W-M, 37)
        c.setFont("Helvetica", 8)
        c.setFillColor(GRAY)
        c.drawString(M, 24, self.title + "  |  December 2026")
        c.drawRightString(W-M, 24, f"{self.page} / {self.pages}")
        c.showPage()

    def save(self):
        if self.page != self.pages:
            raise ValueError("Unexpected report page count")
        self.c.save()


def load():
    test = sorted(read_csv("test/backtest_metrics_500.csv"), key=lambda r: (r["confidence"], r["model"]))
    paired = read_csv("test/paired_quantile_scores_500.csv")
    sens = read_csv("test/window_sensitivity_metrics.csv")
    sens_scores = read_csv("test/window_sensitivity_scores.csv")
    dev_crisis = read_csv("development/crisis_description_500.csv")
    test_crisis = read_csv("test/crisis_description_500.csv")
    return test, paired, sens, sens_scores, dev_crisis, test_crisis


def executive(test, paired):
    r = Report("Market_Risk_Executive_Summary.pdf", "Market risk | Executive summary", 1)
    r.begin("Market risk: VaR &amp; Expected Shortfall", "Executive summary  |  One-day loss forecasting and out-of-sample model validation")
    r.callout("Validation decision: neither baseline passes all primary risk checks. Historical simulation reduces extreme-loss breaches, but both models exhibit clustered breaches.")
    r.para("A hypothetical USD 100,000 portfolio allocates 10% to each of ten US equity sectors, with daily rebalancing. Gaussian and historical models use 500 prior sessions to forecast next-day loss thresholds (VaR) and average tail losses (ES).")
    r.para("<b>Development:</b> 2000-2015. <b>Held-out evaluation:</b> 2016-2025, 2,514 forecasts per model and confidence level.",size=9.5,gap=5)
    r.section("VaR: observed breach rates versus target")
    r.image("coverage_test.png", 175)
    p99 = next(x for x in paired if x["confidence"]=="0.99")
    reduction = -num(p99,"mean_historical_minus_gaussian")/num(p99,"mean_gaussian_score")
    r.para("<b>95% VaR:</b> breach rates are close to target, but breaches cluster in time. Independence and joint coverage tests reject both models at the 5% diagnostic level.")
    r.para(f"<b>99% VaR:</b> both models breach too often. Historical simulation is closer to target and has {pct(reduction)} lower average quantile loss (a forecast-error score); the 95% paired bootstrap interval includes zero, so superiority is inconclusive.")
    r.section("Expected Shortfall: joint calibration check")
    es_rows=[]
    for level in ("0.95","0.99"):
        es_rows.append([pct(level,0)]+[
            f"{100*num(x,'mean_es_residual'):+.2f}; {ci(x,'mean_es_residual_ci_low','mean_es_residual_ci_high',100,2)}"
            for x in (next(y for y in test if y["model"]==m and y["confidence"]==level) for m in ("gaussian","historical"))
        ])
    r.table(["Confidence","Gaussian: mean [95% interval]","Historical: mean [95% interval]"],
            es_rows,[73,(CW-73)/2,(CW-73)/2],font=9,pad=4.5)
    r.para("Joint VaR/ES residuals in percentage points; zero is the calibration reference. Gaussian intervals exclude zero; historical intervals contain zero, which does not establish correct calibration.",size=9.2)
    r.para("Source: Kenneth French Data Library, daily value-weighted industry returns, CRSP vintage 202610. Results are retrospective and diagnostic, not regulatory certification or a trading recommendation.",size=8.6,color=GRAY,gap=4)
    r.para("Portfolio implementation and write-up produced with AI assistance.",size=8.6,color=GRAY,gap=0)
    r.end()
    r.save()


def validation(test, paired, sens, sens_scores, dev_crisis, test_crisis):
    d = read_json("data_audit.json")
    s = read_json("development/portfolio_summary.json")
    r = Report("Market_Risk_Validation_Report.pdf", "Market risk | Validation report", 7)
    r.begin("Data, portfolio and scope", "Validation report  |  1. Data quality and experimental design")
    r.para("Objective: evaluate the frequency, timing and severity of daily portfolio losses relative to one-day VaR and Expected Shortfall (ES) forecasts. The benchmark models are Gaussian parametric and historical simulation, not production trading algorithms.")
    r.table(["Sample characteristic","Reference data"], [
        ["Source", "Kenneth French Data Library, 10 Industry Portfolios [Daily]; value-weighted returns; CRSP vintage 202610"],
        ["Period and counts", f"{d['first_date']} to {d['last_date']}; {d['observations']:,} trading dates; {d['return_cells']:,} return cells"],
        ["Quality checks", f"{d['missing_cells']} missing cells; {d['duplicate_dates']} duplicate dates; {d['weekend_observations']} weekend observations; chronological"],
        ["Chronological split", f"2000-2015 development: {d['development_rows']:,}; 2016-2025 test: {d['test_rows']:,}"],
        ["Portfolio", "Equal 10% sector weights, daily rebalance, fixed USD 100,000 notional; decimal simple returns"],
    ],[131,CW-131],font=9.4)
    r.section("Development portfolio diagnostics")
    r.para(f"Daily mean return: {pct(s['mean_daily_return'],3)}; daily volatility: {pct(s['daily_volatility'],3)} (USD {s['daily_loss_volatility_usd']:,.0f}). Weighted standalone sector volatility: {pct(s['weighted_standalone_volatility'],3)}. Their difference corresponds to a {pct(s['diversification_reduction'])} reduction relative to the weighted standalone volatility.")
    r.image("correlation_development.png", 310)
    r.para("The correlation and portfolio statistics are computed only from 2000-2015. The source archive was acquired on 22 December 2026. Data are a retrospective vintage; the full historical exchange calendar has not been independently reconciled.",size=8.8,color=GRAY)
    r.end()

    r.begin("Forecasting and validation protocol", "2. Mathematical definitions and statistical tests")
    r.section("Loss and one-day risk forecasts")
    r.para("Relative portfolio loss is the negative weighted sector return; monetary loss is USD 100,000 times that loss. Let <font name='STIXMathItalic'>&#945;</font> be the confidence level, <i>q</i> the corresponding loss quantile (VaR), and ES the average of the upper-tail quantile mass.",size=9.8,gap=4)
    r.formula(r"L_t=-\mathbf{w}^{\mathsf{T}}\mathbf{r}_t,\qquad \mathrm{ES}=q+\frac{\mathbb{E}[\max(L-q,0)]}{1-\alpha}")
    r.para("<b>Gaussian:</b> estimate the loss mean and sample standard deviation (ddof=1). Let <i>z</i> be the standard-normal quantile at confidence level <font name='STIXMathItalic'>&#945;</font> and <font name='STIXMathItalic'>&#966;</font> its density.",size=9.8,gap=4)
    r.formula(r"q=\hat{\mu}+\hat{\sigma}z,\qquad \mathrm{ES}=\hat{\mu}+\hat{\sigma}\frac{\phi(z)}{1-\alpha}")
    r.para("<b>Historical:</b> sort the <i>n</i> past losses and take VaR at the rank shown below. ES integrates the empirical upper quantile mass, including fractional boundary mass and ties.",size=9.8,gap=4)
    r.formula(r"k=\lceil n\alpha\rceil,\qquad q=L_{(k)}",size=14)
    r.section("Frozen forecast design")
    r.para("Both models use the n preceding sessions, excluding the forecast date. Primary n = 500; confidence 95% and 99%; 3,525 development forecasts per combination after warmup. Settings and implementation hashes were frozen before testing. Previously observed test losses may enter later windows.",size=9.5,gap=4)
    r.section("VaR diagnostics")
    r.para("A hit occurs when the realized loss strictly exceeds the forecast VaR; ties are counted separately. The nominal hit probability is <i>p</i>. LR = likelihood ratio.",size=9.2,gap=4)
    r.formula(r"I_t=\mathbf{1}_{\{L_t>q_t\}},\qquad p=1-\alpha",size=14)
    r.table(["Test","Null hypothesis / property checked"],[
        ["Exact binomial","IID Bernoulli hits with nominal probability p."],
        ["Kupiec (UC)","Full-sample hit probability equals p (unconditional coverage LR)."],
        ["Christoffersen (IND)","First-order hit probabilities after a non-hit and a hit are equal (independence LR)."],
        ["Christoffersen (CC)","Both transition probabilities equal p (joint coverage and independence, conditional on first hit)."],
    ],[130,CW-130],font=8.5,pad=3.5)
    r.para("CC LR = transition-based UC LR + independence LR.",size=9.1,gap=4)
    r.section("Forecast scoring and ES diagnostic")
    r.formula(r"\rho_\alpha(L,q)=(\alpha-\mathbf{1}_{\{L<q\}})(L-q),\quad D=q+\frac{\max(L-q,0)}{1-\alpha}-\mathrm{ES}",size=14)
    r.para("Average the quantile loss (<font name='STIXMathItalic'>&#961;</font>) and residual (<i>D</i>) across dates. Smaller quantile loss is better; compare historical minus Gaussian on matched dates. A zero mean residual is the joint VaR/ES calibration reference, not a standalone conditional ES test.",size=9.4,gap=4)
    r.section("Uncertainty and inference")
    r.para("Circular-block bootstrap: 2,000 replicates; 20-session blocks; seed 42; synchronous resampling of fixed-prediction outcomes, without refitting. Report 95% percentile intervals. Diagnostic p-value threshold: 5%, unadjusted for multiplicity. LR p-values are asymptotic; sparse transitions and dependence limit inference.",size=9.4,gap=0)
    r.end()

    r.begin("VaR: final out-of-sample results", "3. Primary window  |  500 sessions  |  2,514 dates per combination")
    r.image("coverage_test.png",175)
    test_keys=("binomial_p","kupiec_p","ind_p","cc_p")
    flagged=[(i,j+3) for i,x in enumerate(test) for j,key in enumerate(test_keys) if num(x,key)<.05]
    r.table(["Model","Level","Hits / expected","Binomial p","Kupiec p","IND p","CC p"],
            [[model_name(x),pct(x["confidence"],0),f"{x['breaches']} / {num(x,'expected_breaches'):.2f}"]+
             [pval(x[key])+("*" if num(x,key)<.05 else "") for key in test_keys] for x in test],
            [76,43,91,74,73,76,CW-433],font=8.4,pad=4.5,flag_cells=flagged)
    r.para("* Shaded p-values are below the 5% diagnostic threshold. IND = independence; CC = conditional coverage.",size=8.8,color=GRAY,gap=5)
    r.para("<b>95%:</b> coverage alone does not reject either model, but IND and CC reject both. <b>99%:</b> both coverage tests reject; historical has fewer breaches. All four CC tests reject.",size=10)
    r.section("Evidence of clustered exceedances")
    r.table(["Model","Level","P(hit | no prior hit)","P(hit | prior hit)"],[[model_name(x),pct(x["confidence"],0),pct(x["p01"]),pct(x["p11"])] for x in test],
            [103,60,174,CW-337],font=9)
    r.para("A hit is materially more likely after another hit. The independence tests detect first-order clustering, consistent with slow adjustment to changing risk regimes.",size=10)
    r.section("Paired quantile scoring")
    r.table(["Level","Gaussian score","Historical score","H - G (95% interval)"],
            [[pct(x["confidence"],0),f"{num(x,'mean_gaussian_score'):.7f}",f"{num(x,'mean_historical_score'):.7f}",f"{num(x,'mean_historical_minus_gaussian'):.7f}; {ci(x,'ci_low','ci_high',digits=7)}"] for x in paired],
            [52,114,114,CW-280],font=8.7)
    r.para("Scores are in decimal loss units; H - G &lt; 0 favours historical. Both intervals contain zero, so the lower historical mean scores are not conclusive evidence of superiority.",size=9.5)
    r.end()

    r.begin("Tail severity: Expected Shortfall", "4. Joint VaR/ES calibration and realized loss severity")
    r.table(["Model","Level","Mean VaR","Mean ES","Mean D (pp)","95% interval for D (pp)"],
            [[model_name(x),pct(x["confidence"],0),pct(x["mean_var"]),pct(x["mean_es"]),f"{num(x,'mean_es_residual')*100:+.2f}",ci(x,"mean_es_residual_ci_low","mean_es_residual_ci_high",100,2)] for x in test],
            [81,45,68,67,70,CW-331],font=8.8)
    r.image("es_residual_test.png",167)
    r.para("Zero is the joint calibration reference. The Gaussian intervals exclude zero at both levels; historical intervals contain zero. Mean D and its intervals are expressed in percentage points (pp) of portfolio loss.")
    r.section("Realized severity on VaR breaches")
    r.table(["Model","Level","Mean realized loss on hits","Mean forecast ES on hits"],
            [[model_name(x),pct(x["confidence"],0),pct(x["mean_loss_on_breaches"]),pct(x["mean_es_on_breaches"])] for x in test],
            [102,60,177,CW-339],font=9)
    r.para("In all four cases, realized average loss on breach days exceeds average forecast ES on those days. Each model has its own hit set, not a common event set; the comparison is descriptive, not a formal ES-only calibration test.")
    r.callout("A positive joint residual may reflect an inaccurate VaR, underestimated ES, or both. An interval containing zero does not establish correct conditional ES calibration.")
    r.end()
    
    r.begin("Stress-year performance", "5. Descriptive crisis comparisons | 99% VaR")
    r.section("99% VaR during stress years")
    crisis_rows=[]
    for period, frame in [("2008 (development)",dev_crisis),("2020 (test)",test_crisis),("Outside 2020 (test)",test_crisis)]:
        key = "outside_2020" if period.startswith("Outside") else period[:4]
        rows = [x for x in frame if x["confidence"]=="0.99" and x["period"]==key]
        g = next(x for x in rows if x["model"]=="gaussian")
        h = next(x for x in rows if x["model"]=="historical")
        crisis_rows.append([period,g["observations"],f"{num(g,'expected_breaches'):.2f}",g["breaches"],h["breaches"]])
    r.table(["Period","Dates","Expected","Gaussian hits","Historical hits"],crisis_rows,[159,61,75,105,CW-400],font=9)
    r.image("crisis_forecasts.png",345)
    r.para("Calendar-year subsets are descriptive, not independent hypothesis tests. The complement includes other stressed periods.")
    r.para("Markers identify realized losses above each model's VaR. Both approaches exceed their 1% nominal hit frequency during the specified crisis years; historical simulation produces fewer 99% breaches in both years. The 2008 development and 2020 held-out comparisons remain separate.")
    r.end()

    r.begin("Window sensitivity", "6. Exploratory robustness  |  Same test dates for every window")
    r.para("The 250- and 1,000-session windows were prescribed in advance and evaluated on the same 2,514 test dates as the 500-session primary window. Development sensitivity also uses common dates (3,025). This is a sensitivity exercise, not a model-selection procedure.")
    r.image("window_sensitivity.png",206)
    rows=[]
    for n in ("250","500","1000"):
        group=[x for x in sens if x["window"]==n]
        values=[next(x for x in group if x["model"]==m and x["confidence"]==a) for a in ("0.95","0.99") for m in ("gaussian","historical")]
        rows.append([n]+[pct(x["breach_rate"]) for x in values])
    r.table(["Sessions","Gaussian 95%","Historical 95%","Gaussian 99%","Historical 99%"],rows,[77,108,108,108,CW-401],font=9)
    r.para("All windows show Gaussian 99% undercoverage. The 1,000-session historical window has the closest observed 99% coverage to nominal. Its exact binomial p-value is approximately 0.161, but independence (p = 0.0072) and conditional coverage (p = 0.0112) still reject.")
    r.section("99% paired quantile scores by window")
    r.table(["Sessions","Gaussian","Historical","H - G (95% interval)"],
            [[x["window"],f"{num(x,'mean_gaussian_score'):.7f}",f"{num(x,'mean_historical_score'):.7f}",f"{num(x,'mean_historical_minus_gaussian'):.7f}; {ci(x,'ci_low','ci_high',digits=7)}"] for x in sorted(sens_scores,key=lambda x:int(x["window"])) if x["confidence"]=="0.99"],
            [68,104,104,CW-276],font=8.8)
    r.para("Historical simulation has smaller 99% mean scores across windows. The 1,000-day paired interval narrowly excludes zero; this is exploratory and unadjusted for multiple comparisons. The shortest historical window has the smallest 99% mean score, illustrating why coverage and scoring need not rank models identically.")
    r.callout("Keep the 500-session primary specification fixed. Do not retrospectively declare the best window on the evaluation data.")
    r.end()

    r.begin("Conclusions and limitations", "7. Scope of evidence and references")
    r.section("Validation judgement")
    r.para("Neither baseline satisfies all primary VaR diagnostics. Gaussian 99% forecasts underestimate tail frequency substantially, and the positive joint ES residuals reinforce concerns over severity calibration. Historical simulation reduces 99% breaches and quantile loss in point estimates, but clustered hits remain and primary paired score differences are uncertain.")
    r.section("Limitations and controls")
    r.para("<b>Portfolio and data:</b> hypothetical, long-only, fixed notional and frictionless daily rebalancing. The source is retrospectively revised, not a point-in-time feed; the full exchange calendar has not been independently reconciled.",gap=5)
    r.para("<b>Model risk:</b> rolling estimates react slowly to sudden volatility changes. Historical ES at 99% relies on about five tail observations per 500-session window. Even under continuous IID data, empirical VaR's predictive exceedance probability need not equal the nominal probability:",gap=5)
    r.formula(r"p_{\mathrm{exc}}=\frac{n+1-\lceil n\alpha\rceil}{n+1}",size=15)
    r.para("<b>Inference:</b> exact binomial inference assumes IID hits; asymptotic LR tests and fixed-forecast block-bootstrap intervals have finite-sample and dependence limitations. Diagnostic p-values are unadjusted.",gap=5)
    r.section("Reproducibility")
    r.para("The release provides deterministic synthetic tests, source-acquisition and integrity checks, a frozen protocol, aggregated development and test metrics, chart and report generators. The original source archive and per-date outputs are intentionally excluded. Exact recreation needs the archived CRSP 202610 source fingerprint recorded in the protocol, which may no longer be obtainable from the live URL.")
    r.section("References")
    refs=[
        "Kenneth R. French Data Library. 10 Industry Portfolios [Daily]. mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html (accessed 22 December 2026).",
        "Kupiec, P. H. (1995). Techniques for Verifying the Accuracy of Risk Measurement Models. Journal of Derivatives 3(2), 73-84. doi:10.3905/jod.1995.407942.",
        "Christoffersen, P. F. (1998). Evaluating Interval Forecasts. International Economic Review 39(4), 841-862. doi:10.2307/2527341.",
        "Acerbi, C. &amp; Tasche, D. (2002). On the coherence of expected shortfall. Journal of Banking &amp; Finance 26, 1487-1503. doi:10.1016/S0378-4266(02)00283-2.",
        "Gneiting, T. (2011). Quantiles as optimal point forecasts. International Journal of Forecasting 27, 197-207. doi:10.1016/j.ijforecast.2009.12.015."
    ]
    for ref in refs:
        r.para(ref,size=8.5,leading=11.2,gap=3,color=GRAY)
    r.end()
    r.save()


def main():
    REPORTS.mkdir(exist_ok=True)
    data = load()
    executive(data[0], data[1])
    validation(*data)
    print("Rendered Executive Summary and Validation Report.")


if __name__ == "__main__":
    main()


