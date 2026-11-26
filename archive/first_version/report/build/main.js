// Assemble and write the report. Run: node main.js
const fs = require("fs");
const path = require("path");
const { B, render, number, runs, P, FONT, TEXTW, imgRun, cell, docx } = require("./build");
const { body, refs, appendices } = require("./content");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, AlignmentType, HeadingLevel, Footer, PageNumber,
  NumberFormat, TableOfContents, WidthType, LevelFormat, SectionType,
} = docx;

const TITLE = "DIGITAL TWIN FRAMEWORK FOR A NONLINEAR SLACK-STRING MASS SYSTEM USING PHYSICS-BASED SYNTHETIC DATA AND MACHINE LEARNING";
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
  P(`This is to certify that the report entitled **“${TITLE.charAt(0) + TITLE.slice(1).toLowerCase().replace(/slack-string/, "slack-string")}”**, submitted by **Aryan Raj (Entry No. ${ENTRY})** to the Department of Civil Engineering, Indian Institute of Technology Delhi, is a record of bona fide work carried out by the candidate under my supervision as part of the B.Tech. Project. The work presented in this report has not been submitted elsewhere for the award of any degree or diploma.`),
  new Paragraph({ spacing: { before: 1400 }, children: [] }),
  ...sig([SUPERVISOR, "Department of Civil Engineering", "Indian Institute of Technology Delhi", "", "Date:", "Place: New Delhi"]),

  frontTitle("ACKNOWLEDGEMENT"),
  P(`I express my sincere gratitude to my supervisor, **${SUPERVISOR}**, Department of Civil Engineering, IIT Delhi, for the guidance, encouragement and valuable suggestions given throughout this project. The emphasis on testing every model against measurements shaped the direction of this work.`),
  P("I thank the faculty and staff of the Department of Civil Engineering, in particular the staff of the structural dynamics and materials testing laboratories, for their help with the experimental rig, the shaker tests and the tensile tests on the Instron machine."),
  P("Finally, I thank my family and friends for their constant support."),
  new Paragraph({ spacing: { before: 720 }, children: [] }),
  new Paragraph({ alignment: AlignmentType.RIGHT, spacing: { after: 0 }, children: [new TextRun({ text: "Aryan Raj", font: FONT, bold: true })] }),
  new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: ENTRY, font: FONT })] }),

  frontTitle("ABSTRACT"),
  P("Cables and strings that lose pretension behave as non-smooth systems: they carry no force inside a slack region (a dead zone) and stiffen sharply outside it. Their vibration frequency therefore depends on amplitude, and the linear digital twins proposed in the literature cannot track their condition. This project develops the identification and response-prediction components of a digital twin for a laboratory slack-string mass system: a block sliding on a guide rod, restrained by two elastic strings, and excited on an electrodynamic shaker."),
  P("A string force law with three regimes was derived from tensile tests on seven specimens and built into a dead-zone equation of motion with Coulomb friction and string damping. Calibration against measured free decays by differential evolution showed that the logger signal is best explained by an AC-coupled accelerometer with an effective out-of-plane axis, driven by string tension (validation NMSE 0.18–0.43, against 0.42–0.67 for an along-rod axis). Under forcing, the calibrated model matched the measured response level but under-predicted the burst rate, which is traced to the base-excited configuration of the rig."),
  P("The calibrated simulator was used to generate a labelled synthetic dataset of 2,300 runs: free decays, sine dwells, stepped sweeps, random excitation, replays of the measured excitation, and slow-time degradation sequences. A CNN deep ensemble identifies slack within 5–12 % and stiffness within 6–8 % from a single free decay, with well-calibrated uncertainty, and gives consistent near-nominal estimates on the real records. A Gaussian process is less accurate but flags real data outside its training range. For response prediction, an LSTM gives the most accurate frequency-response amplitude (16 % error, against 26 % for the nominal physics model), while the physics baseline remains strong on synthetic data."),
  P("The work provides a calibrated simulator, a reusable dataset and validated identification models. Base-excitation modelling, measurement of the remaining rig quantities, slow-time tracking and vibration control are identified as the next steps."),
  new Paragraph({ spacing: { before: 120 }, children: runs("**Keywords:** digital twin; slack string; dead-zone nonlinearity; system identification; synthetic data; Gaussian process; deep ensemble; LSTM") }),

  plainTitle("TABLE OF CONTENTS"),
  new TableOfContents("Table of Contents", { hyperlink: true, headingStyleRange: "1-3" }),
  frontTitle("LIST OF FIGURES"),
  new TableOfContents("List of Figures", { hyperlink: true, stylesWithLevels: [{ styleName: "Figure Caption", level: 1 }] }),
  frontTitle("LIST OF TABLES"),
  new TableOfContents("List of Tables", { hyperlink: true, stylesWithLevels: [{ styleName: "Table Caption", level: 1 }] }),
  frontTitle("NOMENCLATURE"),
];
const nom = [
  ["x, ẋ, ẍ", "Position, velocity and acceleration of the block along the guide"], ["M", "Moving mass (block and accelerometer)"],
  ["h_{i}", "Slack half-width (dead zone) of string i"], ["b_{i}", "Perpendicular distance from the guide to anchor i"],
  ["d_{i}", "Offset of anchor i along the guide"], ["a_{i}", "Natural length of string i, a_{i} = √(b_{i}² + h_{i}²)"],
  ["L_{i}, δ_{i}", "Current length and stretch of string i"], ["T_{i}", "Tension in string i"], ["ε, e", "String strain and extension"],
  ["G", "Gauge length of the tensile specimen (effective value)"], ["F_{0}, e_{0}, k_{1}, k_{2}, e_{lock}, w", "Parameters of the string force law"],
  ["c, c_{s}", "Viscous damping and internal string damping"], ["F_{c}", "Coulomb friction force on the guide rod"],
  ["f(t), u_{b}(t)", "External force; base displacement"], ["γ", "Out-of-plane coupling factor of the sensor model"],
  ["f_{c}", "Corner frequency of the sensor high-pass (AC coupling)"], ["g", "Acceleration due to gravity (9.81 m/s²)"],
  ["τ", "Normalised service (slow) time"], ["AZ", "Recorded accelerometer channel"],
  ["DT", "Digital twin"], ["NMSE", "Normalised mean-square error"], ["NRMSE", "Normalised root-mean-square error"],
  ["NRMSE_{dyn}", "NRMSE of the response after a 0.3 Hz high-pass filter"], ["MAPE", "Mean absolute percentage error"],
  ["FRC", "Frequency-response curve"], ["GP", "Gaussian process"], ["CNN", "Convolutional neural network"],
  ["MLP", "Multilayer perceptron"], ["FIR / NFIR", "(Nonlinear) finite-impulse-response model"], ["LSTM", "Long short-term memory network"],
  ["IEPE", "Integrated electronics piezo-electric (accelerometer type)"], ["RK4", "Fourth-order Runge–Kutta method"],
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
