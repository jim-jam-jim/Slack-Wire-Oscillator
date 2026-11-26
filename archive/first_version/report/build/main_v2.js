// Assemble and write the report. Run: node main.js
const fs = require("fs");
const path = require("path");
const { B, render, number, runs, P, FONT, TEXTW, imgRun, cell, docx } = require("./build");
const { body, refs, appendices } = require("./content_v2");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, AlignmentType, HeadingLevel, Footer, PageNumber,
  NumberFormat, TableOfContents, WidthType, LevelFormat, SectionType,
} = docx;

const TITLE = "MATHEMATICAL MODELLING AND DATA-DRIVEN RESPONSE PREDICTION OF A NONLINEAR SLACK-WIRE OSCILLATOR UNDER FREE AND FORCED VIBRATION";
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
  new Paragraph({ spacing: { before: 1400 }, children: [] }),
  ...sig([SUPERVISOR, "Department of Civil Engineering", "Indian Institute of Technology Delhi", "", "Date:", "Place: New Delhi"]),

  frontTitle("ACKNOWLEDGEMENT"),
  P(`I express my sincere gratitude to my supervisor, **${SUPERVISOR}**, Department of Civil Engineering, IIT Delhi, for the guidance, encouragement and valuable suggestions given throughout this project. The emphasis on testing every model against measurements shaped the direction of this work.`),
  P("I thank the faculty and staff of the Department of Civil Engineering, in particular the staff of the structural dynamics and materials testing laboratories, for their help with the experimental rig, the shaker tests and the tensile tests."),
  P("Finally, I thank my family and friends for their constant support."),
  new Paragraph({ spacing: { before: 720 }, children: [] }),
  new Paragraph({ alignment: AlignmentType.RIGHT, spacing: { after: 0 }, children: [new TextRun({ text: "Aryan Raj", font: FONT, bold: true })] }),
  new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: ENTRY, font: FONT })] }),

  frontTitle("ABSTRACT"),
  P("A mass restrained by slack wires is a non-smooth nonlinear oscillator: the wires carry no force inside a slack region and stiffen geometrically outside it, so the frequency of vibration depends on amplitude. Such an oscillator can be tuned through its wire length, anchor geometry and mass, which makes it a candidate vibration absorber. This project combines experiments, a mathematical model and data-driven models to predict its response."),
  P("A laboratory rig (mass 75 g, anchor distance 15 cm, wire natural length 15.26 cm, slack 2.8 cm) was tested in free vibration (ten tests) and harmonic forced vibration (ten tests), and the wire was tested in tension. The measured records were analysed with the fast Fourier transform (FFT), which gave the forcing frequency (2.5–8.5 Hz) and amplitude (0.36–4.36 N) of each forced test, the harmonic content of the response, and the displacement response x(t) by frequency-domain integration of the measured acceleration. A mathematical model for free and forced vibration, with a dead-zone geometric restoring force, viscous damping and guide friction, was calibrated on the free vibration (wire axial rigidity 4.0 N, damping 0.031 N·s/m, friction coefficient 0.12) and reproduces the repeated wire engagements and their amplitude-dependent spacing. Four numerical methods (RK4, adaptive Runge–Kutta with event detection at wire engagement, Newmark-β and central difference) were compared: repeated wire engagement under forcing requires a small time step or the Newmark-β method, while event detection is the most efficient accurate method."),
  P("The calibrated model was used to generate a dataset of 8,000 free- and forced-vibration runs over 125 combinations of mass (50–150 g), anchor distance (10–20 cm) and natural length (10.05–20.62 cm), with forcing amplitudes of 0.3–1.2 N and frequencies of 1–10 Hz. The same FFT pipeline was applied to every run as a virtual experiment: with an along-guide acceleration the FFT-derived displacement matches the numerical one (median amplitude ratio 1.05), and the response contains odd harmonics only. Data-driven models trained on this dataset predict the steady-state amplitude and RMS acceleration with R² ≈ 0.96–0.99 at configurations never seen in training, and an LSTM reproduces the displacement time history within 8 % in amplitude. Compared with the experiment, the data-driven model gives the closest wire-engagement rate (2.5–3.0 per second against 2.3–2.9 measured), an inverse CNN recovers the mass and anchor distance from measured free vibration within 1 % and 3 %, and an LSTM trained only on experimental records predicts held-out tests with correlations of 0.86–0.95. The study also shows that the rig accelerometer senses mainly out-of-plane motion, and identifies an along-guide measurement, tests at other configurations and a digital twin as future work."),
  new Paragraph({ spacing: { before: 120 }, children: runs("**Keywords:** slack-wire oscillator; dead-zone nonlinearity; free and forced vibration; FFT; numerical methods; Newmark-β; dataset; machine learning; LSTM; vibration absorber") }),
  plainTitle("TABLE OF CONTENTS"),
  new TableOfContents("Table of Contents", { hyperlink: true, headingStyleRange: "1-3" }),
  frontTitle("LIST OF FIGURES"),
  new TableOfContents("List of Figures", { hyperlink: true, stylesWithLevels: [{ styleName: "Figure Caption", level: 1 }] }),
  frontTitle("LIST OF TABLES"),
  new TableOfContents("List of Tables", { hyperlink: true, stylesWithLevels: [{ styleName: "Table Caption", level: 1 }] }),
  frontTitle("NOMENCLATURE"),
];
const nom = [
  ["x, ẋ, ẍ", "Displacement, velocity and acceleration of the mass along the guide"], ["x_{n}(t)", "Numerical displacement response"],
  ["M", "Moving mass (block and accelerometer)"], ["b", "Perpendicular distance from the guide to the anchors"],
  ["a", "Natural length of each wire"], ["h", "Slack half-width, h = √(a² − b²)"], ["γ", "Slackness ratio h/b (also sensor coupling factor in Chapter 6)"],
  ["L(x), δ(x)", "Current length and extension of a wire"], ["T", "Tension in each wire"], ["EA, k", "Axial rigidity and axial stiffness (k = EA/a) of a wire"],
  ["F_{s}(x)", "Restoring force of the two wires along the guide"], ["K_{t}(x)", "Tangent stiffness"], ["c", "Viscous damping coefficient"],
  ["μ", "Coefficient of friction on the guide"], ["g", "Acceleration due to gravity (9.81 m/s²)"], ["F(t) = A sin(2πft)", "Harmonic excitation of amplitude A and frequency f"],
  ["ω_{n}", "Large-amplitude natural frequency, √(2k/M)"], ["T(A_{0})", "Period of free vibration at amplitude A_{0} (backbone curve)"],
  ["V(x)", "Potential energy of the wires"], ["X(ω), A(ω)", "Fourier transforms of displacement and acceleration"], ["AZ", "Recorded accelerometer channel"],
  ["FFT", "Fast Fourier transform"], ["NMSE / NRMSE", "Normalised mean-square / root-mean-square error"], ["R²", "Coefficient of determination"],
  ["MLP", "Multilayer perceptron"], ["GBM", "Gradient-boosting model"], ["LSTM", "Long short-term memory network"], ["CNN", "Convolutional neural network"],
  ["RK4", "Fourth-order Runge–Kutta method"], ["SDOF", "Single degree of freedom"],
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
