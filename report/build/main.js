// Assemble and write the report. Run: node main.js
const fs = require("fs");
const path = require("path");
const { B, render, number, runs, P, FONT, TEXTW, imgRun, cell, docx } = require("./build");
const { body, refs, appendices } = require("./content");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, AlignmentType, HeadingLevel, Footer, PageNumber,
  NumberFormat, TableOfContents, WidthType, LevelFormat, SectionType,
} = docx;

const TITLE = "NONLINEAR DYNAMICS OF A SLACK-WIRE OSCILLATOR";
const AUTHOR = "ARYAN RAJ";
const ENTRY = "2023CE10876";
const SUPERVISOR = "Prof. Arnab Banerjee";
const MONTHYEAR = "NOVEMBER 2026";
const OUT = path.resolve(__dirname, "..", "BTP_Report_Aryan_Raj.docx");

// ---------------------------------------------------------------- helpers
const C = (text, o = {}) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: o.before ?? 0, after: o.after ?? 0, line: o.line ?? 360 },
  children: [new TextRun({ text, font: FONT, bold: o.bold, size: o.size ?? 24, allCaps: o.caps, italics: o.italics })],
});
const logo = (w) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 360, after: 360 }, children: [imgRun("report/figures/iitd_logo.png", w)] });
const frontTitle = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: runs(t) });
const plainTitle = (t, pb = true) => new Paragraph({ style: "FrontTitle", pageBreakBefore: pb, children: runs(t) });

// number all figures / tables / equations in reading order
number([...body, ...appendices]);

// ---------------------------------------------------------------- cover + inner cover
const cover = [
  C(TITLE, { bold: true, size: 32, before: 1200, after: 600, line: 400 }),
  C(AUTHOR, { bold: true, size: 28, before: 600 }),
  logo(1.9),
  C("DEPARTMENT OF CIVIL ENGINEERING", { bold: true, size: 26 }),
  C("INDIAN INSTITUTE OF TECHNOLOGY DELHI", { bold: true, size: 26 }),
  C(MONTHYEAR, { bold: true, size: 26, before: 480 }),
];
const inner = [
  C(TITLE, { bold: true, size: 30, before: 600, after: 480, line: 400 }),
  C("A report submitted in partial fulfilment of the requirements of the B.Tech. Project", { italics: true, after: 480 }),
  C("by", { after: 120 }),
  C(`Aryan Raj (${ENTRY})`, { bold: true, size: 26, after: 480 }),
  C("Under the supervision of", { after: 120 }),
  C(SUPERVISOR, { bold: true, size: 26 }),
  logo(1.6),
  C("Department of Civil Engineering", { bold: true, size: 26 }),
  C("Indian Institute of Technology Delhi", { bold: true, size: 26 }),
  C("November 2026", { bold: true, size: 26, before: 360 }),
];

// ---------------------------------------------------------------- front matter
const sig = (lines) => lines.map((l, i) => new Paragraph({ alignment: AlignmentType.LEFT, spacing: { after: 0, line: 300 },
  children: [new TextRun({ text: l, font: FONT, bold: i === 0 })] }));
const front = [
  frontTitle("CERTIFICATE"),
  P(`This is to certify that the report entitled **“${TITLE.charAt(0) + TITLE.slice(1).toLowerCase()}”**, submitted by **Aryan Raj (Entry No. ${ENTRY})** to the Department of Civil Engineering, Indian Institute of Technology Delhi, is a record of bona fide work carried out by the candidate under my supervision as part of the B.Tech. Project. The work presented in this report has not been submitted elsewhere for the award of any degree or diploma.`),
  new Paragraph({ alignment: AlignmentType.LEFT, spacing: { before: 900, after: 0 }, children: [imgRun("report/figures/signature.png", 1.45)] }),
  ...sig([SUPERVISOR, "Department of Civil Engineering", "Indian Institute of Technology Delhi", "", "Date:", "Place: New Delhi"]),

  frontTitle("ACKNOWLEDGEMENT"),
  P(`I express my sincere gratitude to my supervisor, **${SUPERVISOR}**, Department of Civil Engineering, IIT Delhi, for the guidance, encouragement and valuable suggestions given throughout this project. The emphasis on testing every model against measurements shaped the direction of this work.`),
  P("I thank the faculty and staff of the Department of Civil Engineering, in particular the staff of the structural dynamics and materials testing laboratories, for their help with the experimental rig, the shaker tests and the tensile tests."),
  P("Finally, I thank my family and friends for their constant support."),
  new Paragraph({ spacing: { before: 720 }, children: [] }),
  new Paragraph({ alignment: AlignmentType.RIGHT, spacing: { after: 0 }, children: [new TextRun({ text: "Aryan Raj", font: FONT, bold: true })] }),
  new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: ENTRY, font: FONT })] }),

  frontTitle("ABSTRACT"),
  P("A mass restrained by slack wires is a non-smooth nonlinear oscillator: the wires carry no force inside a slack region and stiffen geometrically outside it, so its frequency depends on amplitude. Because the oscillator can be tuned through its wire length, anchor geometry and mass, it is a candidate vibration absorber. This project studies its nonlinear dynamics by combining experiments, a mathematical model solved with several numerical methods, and machine-learning models."),
  P("A laboratory rig (mass 75 g, anchor distance 15 cm, wire natural length 15.26 cm, slack 2.8 cm) was tested in free and harmonic forced vibration (ten tests each), and the wire in tension. The FFT of the records gave the forcing frequency and amplitude of each test, the harmonic content and the displacement x(t) by frequency-domain integration. The model for free and forced vibration (dead-zone geometric restoring force, viscous damping, guide friction) was solved with RK4, adaptive Runge–Kutta with event detection, Newmark-β and central difference; repeated wire engagement requires a small time step or the Newmark-β method. Calibration on the free vibration gave a wire axial rigidity of 4.0 N, damping of 0.031 N·s/m and a friction coefficient of 0.12, and the model reproduces the repeated wire engagements."),
  P("The calibrated model generated a dataset of 8,000 virtual experiments over mass (50–150 g), anchor distance (10–20 cm), natural length (10.05–20.62 cm), forcing amplitude (0.3–1.2 N) and frequency (1–10 Hz), and the FFT pipeline was applied to every run. Data-driven models trained on the dataset predict the steady-state amplitude and RMS acceleration with R² ≈ 0.96–0.99 at unseen configurations and give the engagement rate closest to the experiment (2.5–3.0 against 2.3–2.9 per second); an inverse CNN recovers mass and anchor distance from measured free vibration within 1–3 %, and an LSTM trained on experimental records predicts held-out tests with correlations of 0.86–0.95. The calibrated model is also provided as an interactive virtual experiment with an animated 3D rig, which reproduces the numerical responses of the report and lets the response be explored for any mass, geometry and excitation. The study also shows that the rig accelerometer senses mainly out-of-plane motion, and identifies an along-guide measurement, tests at other configurations and a digital twin as future work."),
  new Paragraph({ spacing: { before: 120 }, children: runs("**Keywords:** slack-wire oscillator; dead-zone nonlinearity; free and forced vibration; FFT; numerical methods; dataset; machine learning; virtual experiment; vibration absorber") }),
  plainTitle("TABLE OF CONTENTS"),
  new TableOfContents("Table of Contents", { hyperlink: true, headingStyleRange: "1-3" }),
  frontTitle("LIST OF FIGURES"),
  new TableOfContents("List of Figures", { hyperlink: true, stylesWithLevels: [{ styleName: "Figure Caption", level: 1 }] }),
  frontTitle("LIST OF TABLES"),
  new TableOfContents("List of Tables", { hyperlink: true, stylesWithLevels: [{ styleName: "Table Caption", level: 1 }] }),
  frontTitle("NOMENCLATURE"),
];
const nom = [
  ["x, ẋ, ẍ", "Displacement, velocity and acceleration along the guide"], ["x_{n}(t), x_{FFT}(t)", "Numerical and FFT-derived displacement"],
  ["M", "Moving mass"], ["b", "Distance from the guide to the anchors"], ["a", "Natural length of each wire"],
  ["h", "Slack half-width, √(a² − b²)"], ["L, δ, T", "Length, extension and tension of a wire"], ["EA, k", "Axial rigidity and stiffness (k = EA/a) of a wire"],
  ["F_{s}(x), K_{t}(x)", "Restoring force and tangent stiffness"], ["c, μ", "Viscous damping coefficient, friction coefficient"],
  ["A, f", "Amplitude and frequency of the harmonic force"], ["ω_{n}", "Large-amplitude natural frequency, √(2k/M)"],
  ["T(A_{0})", "Period of free vibration at amplitude A_{0}"], ["X(ω), A(ω)", "Fourier transforms of displacement and acceleration"],
  ["AZ", "Recorded accelerometer channel"], ["FFT", "Fast Fourier transform"], ["RK4, RK45", "Runge–Kutta methods"],
  ["NMSE, NRMSE", "Normalised mean-square and root-mean-square errors"], ["R²", "Coefficient of determination"],
  ["MLP, CNN, LSTM", "Multilayer perceptron, convolutional and long short-term memory networks"],
];
front.push(new Table({ width: { size: TEXTW, type: WidthType.DXA }, columnWidths: [2400, TEXTW - 2400],
  rows: [new TableRow({ tableHeader: true, children: [cell("Symbol", 2400, { head: true }), cell("Description", TEXTW - 2400, { head: true })] }),
    ...nom.map(([a, b]) => new TableRow({ cantSplit: true, children: [cell(a, 2400), cell(b, TEXTW - 2400)] }))] }));

// ---------------------------------------------------------------- body, references, appendices
const bodyNodes = render(body);
bodyNodes[0] = new Paragraph({ heading: HeadingLevel.HEADING_1, children: runs("1. INTRODUCTION") }); // first page of section, no extra break
const refNodes = [new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: runs("REFERENCES") }),
  ...refs.map((r) => new Paragraph({ alignment: AlignmentType.JUSTIFIED, indent: { left: 567, hanging: 567 },
    spacing: { after: 100, line: 300 }, children: runs(r) }))];
const appNodes = render(appendices);

// ---------------------------------------------------------------- document
const margin = { top: 1440, bottom: 1440, left: 1440, right: 1440 };
const footer = new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT })] })] });
const emptyFooter = new Footer({ children: [new Paragraph({ children: [] })] });

const doc = new Document({
  creator: "Aryan Raj", title: TITLE, description: "B.Tech. Project report",
  styles: {
    default: { document: { run: { font: FONT, size: 24 }, paragraph: { spacing: { line: 360 } } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true }, paragraph: { alignment: AlignmentType.CENTER, spacing: { before: 0, after: 360, line: 360 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 26, bold: true }, paragraph: { spacing: { before: 280, after: 120, line: 360 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true, italics: true }, paragraph: { spacing: { before: 200, after: 100, line: 360 }, keepNext: true, outlineLevel: 2 } },
      { id: "FigureCaption", name: "Figure Caption", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 22 }, paragraph: { spacing: { line: 276 } } },
      { id: "TableCaption", name: "Table Caption", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 22 }, paragraph: { spacing: { line: 276 } } },
      { id: "FrontTitle", name: "Front Title", basedOn: "Normal", next: "Normal",
        run: { font: FONT, size: 28, bold: true }, paragraph: { alignment: AlignmentType.CENTER, spacing: { before: 0, after: 360 } } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 567, hanging: 283 } } } }] },
    ...render.numRefs.map((ref) => ({ reference: ref, levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "(%1)", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 567, hanging: 425 } } } }] })),
  ] },
  sections: [
    { properties: { page: { margin } }, footers: { default: emptyFooter }, children: cover },
    { properties: { type: SectionType.NEXT_PAGE, page: { margin } }, footers: { default: emptyFooter }, children: inner },
    { properties: { type: SectionType.NEXT_PAGE, page: { margin, pageNumbers: { start: 1, formatType: NumberFormat.LOWER_ROMAN } } },
      footers: { default: footer }, children: front },
    { properties: { type: SectionType.NEXT_PAGE, page: { margin, pageNumbers: { start: 1, formatType: NumberFormat.DECIMAL } } },
      footers: { default: footer }, children: [...bodyNodes, ...refNodes, ...appNodes] },
  ],
});

Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("wrote", OUT); });
