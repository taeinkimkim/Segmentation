// ===================================================================
// 논문 표 docx 공통 스타일 (MDPI Electronics 형식)
//   Palatino Linotype 9pt, 3선 표(머리 위/아래 굵은 선, 맨 아래 굵은 선), 표 제목은 표 위, 주석 8pt
//   paper_tables.js / grouped_bootstrap_tables.js / ood_label_mapping.js가 함께 사용
// ===================================================================
const fs = require("fs");
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, BorderStyle,
        AlignmentType, VerticalAlign } = require("docx");

const FONT = "Palatino Linotype";
const SZ = 18, SZ_NOTE = 16;          // half-point 단위 (9pt / 8pt)
const L = AlignmentType.LEFT, C = AlignmentType.CENTER;

// 숫자 형식 (음수는 유니코드 마이너스)
const f4 = v => (v < 0 ? "−" : "") + Math.abs(v).toFixed(4);
const s4 = v => (v < 0 ? "−" : "+") + Math.abs(v).toFixed(4);     // 부호 항상 표시 (차이값)
const ms = (d, i) => i === undefined ? `${f4(d.mean)} ± ${d.std.toFixed(4)}` : `${f4(d.mean[i])} ± ${d.std[i].toFixed(4)}`;
const ci = c => `[${f4(c[0])}, ${f4(c[1])}]`;
const sci = c => `[${s4(c[0])}, ${s4(c[1])}]`;
const pct = v => (v * 100).toFixed(2);
const int = v => v.toLocaleString("en-US");

const line = { style: BorderStyle.SINGLE, size: 8, color: "000000" };
const thin = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };

// c: {text, bold, italic, rowSpan, columnSpan, align}
function cell(c, width, top, bottom) {
  return new TableCell({
    width: { size: width, type: WidthType.DXA }, rowSpan: c.rowSpan, columnSpan: c.columnSpan, verticalAlign: VerticalAlign.CENTER,
    margins: { top: 25, bottom: 25, left: 60, right: 60 },
    borders: { top: top || none, bottom: bottom || none, left: none, right: none },
    children: [new Paragraph({ alignment: c.align ?? C, spacing: { before: 0, after: 0 },
      children: [new TextRun({ text: c.text, bold: !!c.bold, italics: !!c.italic, font: FONT, size: SZ })] })],
  });
}

// rows: 셀 배열의 배열 (rowSpan으로 덮이는 자리는 생략)
// sepBefore: 위쪽에 얇은 선을 그을 행 번호 / spanCols: {행 번호: 실제 열 번호 배열} (rowSpan으로 앞 열이 빠진 행)
// columnSpan 셀은 그 뒤 셀의 열 번호를 밀어냄 (폭은 덮는 열들의 합)
function table(widths, header, rows, aligns, sepBefore = new Set(), spanCols = {}) {
  const head = new TableRow({ tableHeader: true,
    children: header.map((h, j) => cell({ text: h, bold: true, align: aligns[j] }, widths[j], line, line)) });
  const body = rows.map((r, i) => {
    let next = 0;
    const cols = spanCols[i] || r.map(c => { const j = next; next += c.columnSpan || 1; return j; });
    const last = i === rows.length - 1;
    return new TableRow({ cantSplit: true, children: r.map((c, k) => {
      const j = cols[k];
      const w = widths.slice(j, j + (c.columnSpan || 1)).reduce((a, b) => a + b);
      const spanLast = c.rowSpan && i + c.rowSpan - 1 === rows.length - 1;
      return cell({ align: aligns[j], ...c }, w, sepBefore.has(i) ? thin : null, (last || spanLast) ? line : null);
    }) });
  });
  return new Table({ width: { size: widths.reduce((a, b) => a + b), type: WidthType.DXA }, columnWidths: widths,
                     alignment: AlignmentType.CENTER, rows: [head, ...body] });
}

const caption = (n, t) => new Paragraph({ spacing: { before: 480, after: 120 }, keepNext: true,
  children: [new TextRun({ text: `Table ${n}. `, bold: true, font: FONT, size: SZ }), new TextRun({ text: t, font: FONT, size: SZ })] });
const note = t => new Paragraph({ spacing: { before: 60, after: 0 }, children: [new TextRun({ text: t, font: FONT, size: SZ_NOTE })] });

// A4, 여백 약 2 cm
function saveDoc(children, out) {
  const doc = new Document({ styles: { default: { document: { run: { font: FONT, size: SZ } } } },
    sections: [{ properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1134, bottom: 1134, left: 1000, right: 1000 } } }, children }] });
  return Packer.toBuffer(doc).then(b => { fs.writeFileSync(out, b); console.log(`Saved to ${out}`); });
}

const readJson = p => JSON.parse(fs.readFileSync(p, "utf8"));

module.exports = { FONT, SZ, SZ_NOTE, L, C, f4, s4, ms, ci, sci, pct, int, cell, table, caption, note, saveDoc, readJson };
