// Helpers for an IEEE-style two-column Word report built with docx-js.
const fs = require("fs");
const d = require("docx");
const { Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, AlignmentType, BorderStyle,
        ShadingType, Math: OMath, MathRun, MathFraction, MathRadical, MathSubScript, MathSuperScript } = d;

const FONT = "Times New Roman";
const COL_W = 4896;                 // one column width in DXA (US Letter, 0.75in margins, 0.25in gap)

function run(text, o = {}) { return new TextRun({ text, font: FONT, size: o.size || 20, bold: o.bold, italics: o.italics, superScript: o.sup }); }

// body text supports **bold** and *italic* inline markup
function rich(text, o = {}) {
  const parts = text.split(/(\*\*[^*]+\*\*|\*[^*]+\*)/).filter(Boolean);
  return parts.map(p => p.startsWith("**") ? run(p.slice(2, -2), { ...o, bold: true })
    : p.startsWith("*") ? run(p.slice(1, -1), { ...o, italics: true }) : run(p, o));
}
function P(text, o = {}) {
  return new Paragraph({ alignment: o.align || AlignmentType.JUSTIFIED, spacing: { after: o.after ?? 60, line: 228 },
    indent: o.noIndent ? undefined : { firstLine: 202 }, children: rich(text, { size: o.size || 20 }), keepNext: o.keepNext });
}
let secN = 0, subN = 0;
const ROMAN = ["I","II","III","IV","V","VI","VII","VIII","IX","X","XI","XII"];
function H1(text) { secN++; subN = 0;
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 140, after: 60 }, keepNext: true,
    children: [run(`${ROMAN[secN-1]}. ${text.toUpperCase()}`, { size: 20 })] }); }
function H2(text) { subN++;
  return new Paragraph({ spacing: { before: 80, after: 40 }, keepNext: true,
    children: [run(`${String.fromCharCode(64 + subN)}. ${text}`, { italics: true, size: 20 })] }); }
function bullet(text) {
  return new Paragraph({ numbering: { reference: "bul", level: 0 }, alignment: AlignmentType.JUSTIFIED,
    spacing: { after: 30, line: 228 }, children: rich(text, { size: 20 }) });
}
let figN = 0, tabN = 0;
function figure(path, caption, widthPx = 320) {
  figN++;
  const buf = fs.readFileSync(path);
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60, after: 20 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: buf, transformation: { width: widthPx, height: Math.round(widthPx * h / w) },
        altText: { title: `Figure ${figN}`, description: caption, name: `fig${figN}` } })] }),
    new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 100 },
      children: [run(`Fig. ${figN}. `, { size: 16 }), ...rich(caption, { size: 16 })] }),
  ];
}
const thin = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
function table(caption, header, rows, colW, o = {}) {
  tabN++;
  const total = colW.reduce((a, b) => a + b, 0);
  const fs = o.size || 15;
  const mk = (cells, isHead, last) => new TableRow({ tableHeader: isHead, cantSplit: true,
    children: cells.map((c, i) => new TableCell({ width: { size: colW[i], type: WidthType.DXA },
      margins: { top: 20, bottom: 20, left: 50, right: 50 },
      borders: { top: isHead ? thin : none, bottom: (isHead || last) ? thin : none, left: none, right: none },
      shading: isHead ? { fill: "EDEDED", type: ShadingType.CLEAR, color: "auto" } : undefined,
      children: [new Paragraph({ alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
        children: [run(String(c), { size: fs, bold: isHead })] })] })) });
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 80, after: 30 }, keepNext: true,
      children: [run(`TABLE ${ROMAN[tabN-1]}`, { size: 16 })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 40 }, keepNext: true,
      children: [run(caption.toUpperCase(), { size: 14 })] }),
    new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: colW, alignment: AlignmentType.CENTER,
      rows: [mk(header, true, false), ...rows.map((r, i) => mk(r, false, i === rows.length - 1))] }),
    new Paragraph({ spacing: { after: 60 }, children: [] }),
  ];
}
// numbered display equation: children are docx Math components
let eqN = 0;
function equation(children) {
  eqN++;
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 40, after: 60 },
    tabStops: [{ type: d.TabStopType.RIGHT, position: COL_W }],
    children: [new OMath({ children }), new TextRun({ text: `\t(${eqN})`, font: FONT, size: 20 })] });
}
const M = (t) => new MathRun(t);
function frac(n, dd) { return new MathFraction({ numerator: n, denominator: dd }); }
function sub(b, s) { return new MathSubScript({ children: b, subScript: s }); }
function sup(b, s) { return new MathSuperScript({ children: b, superScript: s }); }
function sqrt(c) { return new MathRadical({ children: c }); }
function fmt(x, n = 3) { return (x === null || x === undefined || Number.isNaN(x)) ? "n/a" : Number(x).toFixed(n); }
function pct(x, n = 1) { return (x === null || x === undefined || Number.isNaN(x)) ? "n/a" : (100 * x).toFixed(n) + "%"; }
module.exports = { d, run, rich, P, H1, H2, bullet, figure, table, equation, M, frac, sub, sup, sqrt, fmt, pct, FONT, COL_W };
