// ===================================================================
// 논문 Table 1~4 (make_paper_tables.py 결과 JSON → docx)
//   Table 1: ID test 클래스별 frequency / IoU / precision / recall (기본 구성 vs 최종)
//   Table 2: Caution Zone 하위 라벨별 frequency / recall (기본 구성 vs 최종)
//   Table 3: 외부 경량 모델 vs 최종 모델 ID / OOD mIoU (6 classes)
//   Table 4: 최종 모델 OOD 클래스별 frequency / IoU / precision / recall
// ===================================================================
const { L, C, ms, pct, int, table, caption, note, saveDoc, readJson } = require("./style");

const R = readJson(process.argv[2]);
const OUT = process.argv[3];
const BASE = "Baseline (64/3/64/3)", FINAL = "Final (96/3/32/1)";

// 두 모델 비교: 클래스마다 2행 (기본 구성 / 최종), 클래스·빈도 열은 rowSpan
function pairRows(names, freq, keys, base, fin, extra) {
  const rows = [], spanCols = {}, sep = new Set();
  names.forEach((name, i) => {
    const better = keys.map(k => fin[k].mean[i] > base[k].mean[i]);
    if (i > 0) sep.add(rows.length);
    rows.push([{ text: name, rowSpan: 2, align: L }, { text: int(freq[i].images), rowSpan: 2 }, { text: pct(freq[i].pixel_ratio), rowSpan: 2 },
               { text: BASE, align: L }, ...keys.map((k, j) => ({ text: ms(base[k], i), bold: !better[j] }))]);
    rows.push([{ text: FINAL, align: L }, ...keys.map((k, j) => ({ text: ms(fin[k], i), bold: better[j] }))]);
    spanCols[rows.length - 1] = [3, ...keys.map((_, j) => 4 + j)];
  });
  if (extra) extra(rows, spanCols, sep);
  return { rows, spanCols, sep };
}

const children = [];

// ---------------- Table 1 ----------------
{
  const t = R.table1;
  const { rows, spanCols, sep } = pairRows(t.classes, t.frequency, ["iou", "precision", "recall"], t.baseline, t.final,
    (rows, spanCols, sep) => {
      sep.add(rows.length);
      const b = t.baseline.mean, f = t.final.mean;
      const better = [0, 1, 2].map(j => f.mean[j] > b.mean[j]);
      rows.push([{ text: "Mean", rowSpan: 2, align: L }, { text: "–", rowSpan: 2 }, { text: "–", rowSpan: 2 },
                 { text: BASE, align: L }, ...[0, 1, 2].map(j => ({ text: ms(b, j), bold: !better[j] }))]);
      rows.push([{ text: FINAL, align: L }, ...[0, 1, 2].map(j => ({ text: ms(f, j), bold: better[j] }))]);
      spanCols[rows.length - 1] = [3, 4, 5, 6];
    });
  children.push(caption(1, `Per-class frequency, IoU, precision and recall of the baseline and final configurations on the in-distribution test split (${int(t.num_images)} images).`));
  children.push(table([1400, 760, 820, 1880, 1620, 1620, 1620], ["Class", "Images", "Pixels (%)", "Configuration", "IoU", "Precision", "Recall"],
    rows, [L, C, C, L, C, C, C], sep, spanCols));
  children.push(note("Configurations are given as W_bifpn/D_bifpn/W_class/D_class. Values are mean ± standard deviation over three training seeds (17, 42 and 73). Images: number of test images containing the class; Pixels: share of all test pixels at 512 × 512. Mean: mIoU and macro-averaged precision and recall over the eight classes. Bold: higher mean of the two configurations."));
}

// ---------------- Table 2 ----------------
{
  const t = R.table2;
  const rows = [], sep = new Set();
  t.subclasses.forEach((name, i) => {
    const better = t.final.subclass.mean[i] > t.baseline.subclass.mean[i];
    rows.push([{ text: name, align: L }, { text: int(t.frequency[i].images) }, { text: pct(t.frequency[i].pixel_ratio) },
               { text: ms(t.baseline.subclass, i), bold: !better }, { text: ms(t.final.subclass, i), bold: better }]);
  });
  sep.add(rows.length);
  const better = t.final.class.mean > t.baseline.class.mean;
  rows.push([{ text: "Caution Zone (all)", align: L }, { text: int(t.class_frequency.images) }, { text: pct(t.class_frequency.pixel_ratio) },
             { text: ms(t.baseline.class), bold: !better }, { text: ms(t.final.class), bold: better }]);
  children.push(caption(2, "Frequency and recall of the Caution Zone subclasses on the in-distribution test split."));
  children.push(table([2000, 900, 1000, 2400, 2400], ["Subclass", "Images", "Pixels (%)", `Recall, ${BASE}`, `Recall, ${FINAL}`],
    rows, [L, C, C, C, C], sep));
  children.push(note("Recall of a subclass is the fraction of its ground-truth pixels predicted as Caution Zone; the models are trained only with the merged Caution Zone label. Values are mean ± standard deviation over three seeds. Bold: higher mean of the two configurations."));
}

// ---------------- Table 3 ----------------
{
  const t = R.table3;
  const names = Object.keys(t);
  const label = n => n === "final" ? `EffDet-Seg, ${FINAL}` : n;
  const keys = ["id_miou_6", "ood_miou", "delta_miou"];
  const best = keys.map(k => Math.max(...names.map(n => t[n][k].mean)));
  const rows = names.map(n => [{ text: label(n), align: L }, ...keys.map((k, j) => ({ text: ms(t[n][k]), bold: t[n][k].mean === best[j] }))]);
  children.push(caption(3, `In-distribution (ID) and out-of-distribution (OOD) mIoU of the lightweight segmentation models and the final configuration over six classes.`));
  children.push(table([3200, 2100, 2100, 2100], ["Model", "ID mIoU", "OOD mIoU", "ΔmIoU (OOD − ID)"], rows, [L, C, C, C], new Set([names.length - 1])));
  children.push(note(`ID: test split of the pedestrian sidewalk dataset, with Sidewalk, Roadway and Alley merged in both ground truth and prediction. OOD: barrier-free dataset (${int(R.table4.num_images)} images, ${int(R.table4.num_sessions)} recording sessions), where the same three predicted classes are merged because the dataset does not distinguish them. ΔmIoU is computed for each seed. Values are mean ± standard deviation over three seeds. Bold: best value in each column (for ΔmIoU, the smallest drop).`));
}

// ---------------- Table 4 ----------------
{
  const t = R.table4, f = t.final;
  const rows = t.classes.map((name, i) => [{ text: name, align: L }, { text: int(t.frequency[i].images) }, { text: pct(t.frequency[i].pixel_ratio) },
    { text: ms(f.iou, i) }, { text: ms(f.precision, i) }, { text: ms(f.recall, i) }]);
  rows.push([{ text: "Mean", align: L }, { text: "–" }, { text: "–" }, ...[0, 1, 2].map(j => ({ text: ms(f.mean, j) }))]);
  children.push(caption(4, `Per-class frequency, IoU, precision and recall of the final configuration (96/3/32/1) on the OOD barrier-free dataset (${int(t.num_images)} images).`));
  children.push(table([2300, 900, 1000, 1850, 1850, 1850], ["Class", "Images", "Pixels (%)", "IoU", "Precision", "Recall"],
    rows, [L, C, C, C, C, C], new Set([rows.length - 1])));
  children.push(note("Values are mean ± standard deviation over three seeds. Images: number of images containing the class; Pixels: share of all ground-truth pixels at 512 × 512. Pixels without a surface annotation are treated as Background. Mean: mIoU and macro-averaged precision and recall over the six classes."));
}

saveDoc(children, OUT);


/*
실행 명령어 예시 (paper_docx 폴더에서 npm install 한 번):
    python make_paper_tables.py
    node paper_docx/paper_tables.js trained_models/pt/paper_tables.json trained_models/pt/paper_tables.docx
*/
