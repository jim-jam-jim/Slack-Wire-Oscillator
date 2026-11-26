// Builds the BTP report (.docx). Run: node build.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, AlignmentType,
  HeadingLevel, PageBreak, Footer, PageNumber, NumberFormat, TableOfContents,   WidthType, BorderStyle, ShadingType, TabStopType, LevelFormat, VerticalAlign, SectionType,
} = require("docx");

const ROOT = path.resolve(__dirname, "..", "..");
const SIZES = JSON.parse(fs.readFileSync(path.join(__dirname, "imgsizes.json")));
const FONT = "Times New Roman";
const TEXTW = 9026; // A4 width 11906 - 2*1440
const PX = 96;

// ---------------------------------------------------------------- inline markup
// **bold**  *italic*  _{sub}  ^{sup}
function runs(text, base = {}) {
  const out = [];
  const re = /(\[\[[^\]|]+\|[^\]]+\]\]|\*\*[^*]+\*\*|\*[^*]+\*|_\{[^}]+\}|\^\{[^}]+\})/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, ...base }));
    const t = m[0];
    if (t.startsWith("[[")) { const [label, url] = t.slice(2, -2).split("|");
      out.push(new (require("docx").ExternalHyperlink)({ link: url, children: [new TextRun({ text: label, font: FONT, color: "0563C1", underline: {}, ...base })] })); }
    else if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, font: FONT, ...base }));
    else if (t.startsWith("*")) out.push(new TextRun({ text: t.slice(1, -1), italics: true, font: FONT, ...base }));
    else if (t.startsWith("_{")) out.push(new TextRun({ text: t.slice(2, -1), subScript: true, font: FONT, ...base }));
    else out.push(new TextRun({ text: t.slice(2, -1), superScript: true, font: FONT, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, ...base }));
  return out;
}

// ---------------------------------------------------------------- numbering of figures/tables/equations
const figNo = {}, tabNo = {}, eqNo = {};
function resolve(t) {
  return t.replace(/\{fig:(\w+)\}/g, (_, k) => { if (!figNo[k]) throw new Error("fig " + k); return figNo[k]; })
          .replace(/\{tab:(\w+)\}/g, (_, k) => { if (!tabNo[k]) throw new Error("tab " + k); return tabNo[k]; })
          .replace(/\{eq:(\w+)\}/g, (_, k) => { if (!eqNo[k]) throw new Error("eq " + k); return eqNo[k]; });
}

// ---------------------------------------------------------------- block constructors (return data)
const B = {
  h1: (t) => ({ k: "h1", t }), h2: (t) => ({ k: "h2", t }), h3: (t) => ({ k: "h3", t }),
  p: (t) => ({ k: "p", t }), bl: (items) => ({ k: "bl", items }), nl: (items) => ({ k: "nl", items }),
  fig: (key, file, w, cap) => ({ k: "fig", key, file, w, cap }),
  fig2: (key, files, w, cap, sub) => ({ k: "fig2", key, files, w, cap, sub }),
  tab: (key, cap, head, rows, widths, opts = {}) => ({ k: "tab", key, cap, head, rows, widths, opts }),
  eq: (key, t) => ({ k: "eq", key, t }),
  pb: () => ({ k: "pb" }),
};

// ---------------------------------------------------------------- renderers
function P(text, o = {}) {
  return new Paragraph({
    children: runs(resolve(text)), alignment: o.align ?? AlignmentType.JUSTIFIED,
    spacing: { after: o.after ?? 120, before: o.before ?? 0, line: o.line ?? 360 },
    indent: o.indent, keepNext: o.keepNext, style: o.style,
  });
}
function imgRun(file, wIn) {
  const [w, h] = SIZES[file];
  const W = Math.round(wIn * PX), H = Math.round(W * h / w);
  const ext = file.toLowerCase().endsWith(".jpg") ? "jpg" : "png";
  return new ImageRun({ type: ext, data: fs.readFileSync(path.join(ROOT, file)), transformation: { width: W, height: H } });
}
function caption(label, key, text) {
  const n = label === "Figure" ? figNo[key] : tabNo[key];
  return new Paragraph({
    style: label === "Figure" ? "FigureCaption" : "TableCaption", alignment: AlignmentType.CENTER, keepNext: label === "Table",
    spacing: { before: label === "Table" ? 160 : 60, after: label === "Table" ? 80 : 240, line: 276 },
    children: [
      new TextRun({ text: (label === "Figure" ? "Fig. " : "Table ") + n + ". ", bold: true, font: FONT }),
      ...runs(resolve(text)),
    ],
  });
}
const thin = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
function cell(text, w, o = {}) {
  return new TableCell({
    width: { size: w, type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    shading: o.head ? { type: ShadingType.CLEAR, color: "auto", fill: "E7E9EE" } : undefined,
    borders: o.noBorder ? { top: none, bottom: none, left: none, right: none } : { top: thin, bottom: thin, left: thin, right: thin },
    children: [new Paragraph({
      alignment: o.align ?? AlignmentType.LEFT, spacing: { after: 0, line: 252 },
      children: runs(resolve(String(text)), { size: 21, bold: o.head || undefined }),
    })],
  });
}

function render(blocks) {
  const out = [];
  for (const b of blocks) {
    switch (b.k) {
      case "h1":
        out.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: runs(b.t) })); break;
      case "h1np":
        out.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: runs(b.t) })); break;
      case "h2": out.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: runs(b.t) })); break;
      case "h3": out.push(new Paragraph({ heading: HeadingLevel.HEADING_3, children: runs(b.t) })); break;
      case "p": out.push(P(b.t)); break;
      case "pc": out.push(P(b.t, { align: AlignmentType.CENTER })); break;
      case "bl":
        b.items.forEach((t) => out.push(new Paragraph({ numbering: { reference: "bullets", level: 0 }, alignment: AlignmentType.JUSTIFIED,
          spacing: { after: 60, line: 360 }, children: runs(resolve(t)) }))); break;
      case "nl": {
        const ref = "num" + (render.n = (render.n || 0) + 1);
        render.numRefs.push(ref);
        b.items.forEach((t) => out.push(new Paragraph({ numbering: { reference: ref, level: 0 }, alignment: AlignmentType.JUSTIFIED,
          spacing: { after: 60, line: 360 }, children: runs(resolve(t)) }))); break;
      }
      case "fig":
        out.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 0 }, children: [imgRun(b.file, b.w)] }));
        out.push(caption("Figure", b.key, b.cap)); break;
      case "fig2": {
        const ws = Array.isArray(b.w) ? b.w : [b.w, b.w];
        const tot = ws[0] + ws[1];
        const cws = [Math.round(TEXTW * ws[0] / tot), TEXTW - Math.round(TEXTW * ws[0] / tot)];
        const row = new TableRow({ children: b.files.map((f, i) => new TableCell({ width: { size: cws[i], type: WidthType.DXA },
          verticalAlign: VerticalAlign.CENTER, borders: { top: none, bottom: none, left: none, right: none },
          children: [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 0 }, children: [imgRun(f, ws[i])] })] })) });
        const row2 = new TableRow({ children: b.sub.map((s, i) => cell(s, cws[i], { noBorder: true, align: AlignmentType.CENTER })) });
        out.push(new Table({ width: { size: TEXTW, type: WidthType.DXA }, columnWidths: cws, rows: [row, row2],
          borders: { top: none, bottom: none, left: none, right: none, insideHorizontal: none, insideVertical: none } }));
        out.push(caption("Figure", b.key, b.cap)); break;
      }
      case "tab": {
        out.push(caption("Table", b.key, b.cap));
        const tot = b.widths.reduce((a, c) => a + c, 0);
        const ws = b.widths.map((w) => Math.round(w * TEXTW / tot));
        ws[ws.length - 1] += TEXTW - ws.reduce((a, c) => a + c, 0);
        const al = b.opts.align || [];
        const rows = [new TableRow({ tableHeader: true, children: b.head.map((h, i) => cell(h, ws[i], { head: true, align: al[i] })) })];
        b.rows.forEach((r) => rows.push(new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, ws[i], { align: al[i] })) })));
        out.push(new Table({ width: { size: TEXTW, type: WidthType.DXA }, columnWidths: ws, rows }));
        out.push(new Paragraph({ spacing: { after: 120 }, children: [] })); break;
      }
      case "eq":
        out.push(new Paragraph({
          tabStops: [{ type: TabStopType.CENTER, position: TEXTW / 2 }, { type: TabStopType.RIGHT, position: TEXTW }],
          spacing: { before: 80, after: 120, line: 300 },
          children: [new TextRun({ text: "\t", font: FONT }), ...runs(b.t, { italics: false }), new TextRun({ text: `\t(${eqNo[b.key]})`, font: FONT })],
        })); break;
      case "pb": out.push(new Paragraph({ children: [new PageBreak()] })); break;
      case "raw": out.push(b.node); break;
    }
  }
  return out;
}
render.numRefs = [];

function number(blocks) {
  let f = 0, t = 0, e = 0;
  for (const b of blocks) {
    if (b.k === "fig" || b.k === "fig2") figNo[b.key] = ++f;
    if (b.k === "tab") tabNo[b.key] = ++t;
    if (b.k === "eq") eqNo[b.key] = ++e;
  }
}

module.exports = { B, render, number, runs, P, FONT, TEXTW, imgRun, cell, caption,
  docx: { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, AlignmentType, HeadingLevel, PageBreak, Footer,
    PageNumber, NumberFormat, TableOfContents, WidthType, BorderStyle, LevelFormat, SectionType } };
