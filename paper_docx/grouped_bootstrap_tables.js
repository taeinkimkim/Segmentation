// ===================================================================
// Grouped bootstrap 표 3개 (grouped_bootstrap.py / scene_groups.py 결과 → docx)
//   Table X: ID test 장면 그룹 단위 paired bootstrap (8 classes)
//   Table Y: train / val과 거의 같은 장면이 있는 test 프레임을 뺀 mIoU (sensitivity)
//   Table Z: OOD 촬영 세션 단위 paired bootstrap (6 classes)
//   표 번호는 원고 위치에 맞게 바꿔서 사용
// ===================================================================
const { L, C, f4, s4, ms, ci, sci, int, table, caption, note, saveDoc, readJson } = require("./style");

const R = readJson(process.argv[2]);     // grouped_bootstrap.json
const S = readJson(process.argv[3]);     // scene_groups/<split>.json
const OUT = process.argv[4];

const REF = "Final (96/3/32/1)";
const label = n => n === REF ? `EffDet-Seg, ${REF}` : n.startsWith("Baseline") ? `EffDet-Seg, ${n}` : n;
const children = [];

// 모델별 행: mIoU (seed 평균 ± std) | 95% CI | Δ (Final − model) [95% CI] | P(Δ > 0)
function bootRows(res) {
  const names = Object.keys(res.models);
  const best = Math.max(...names.map(n => res.models[n].miou_mean));
  return names.map(n => {
    const m = res.models[n], d = m.diff_vs_reference;
    return [{ text: label(n), align: L }, { text: `${f4(m.miou_mean)} ± ${m.miou_std.toFixed(4)}`, bold: m.miou_mean === best },
            { text: ci(m.ci95) }, { text: d ? `${s4(d.mean)} ${sci(d.ci95)}` : "–" }];
  });
}
const W = [3300, 1800, 1800, 2700];
const HEAD = ["Model", "mIoU", "95% CI", "Δ (Final − model) [95% CI]"];
// 모든 반복에서 Δ > 0이면 note에 한 문장으로 (열로 두면 전부 1.0000)
const allPositive = res => Object.values(res.models).every(m => !m.diff_vs_reference || m.diff_vs_reference.p_positive === 1);
const posNote = res => allPositive(res) ? " Δ was positive in every bootstrap replicate for every comparison." : "";
const thr = R.id.threshold.toFixed(2), nd = S.near_duplicate[thr];

// ---------------- ID: 장면 그룹 bootstrap ----------------
{
  const rows = bootRows(R.id.miou_8);
  children.push(caption("X", `Scene-grouped bootstrap of the in-distribution (ID) test mIoU over eight classes.`));
  children.push(table(W, HEAD, rows, [L, C, C, C], new Set([rows.length - 1])));
  children.push(note(`The dataset provides no video, location or session identifiers, and the train/validation/test split is random at the frame level. Near-duplicate scenes were therefore grouped by connected components of DINOv2 image-embedding cosine similarity ≥ ${thr} over all ${int(S.num_images_all)} frames, giving ${int(R.id.miou_8.n_groups)} scene groups among the ${int(R.id.num_images)} test frames (${int(nd.images_with_train_match)} test frames, ${(nd.ratio * 100).toFixed(1)}%, have a training frame above this similarity). Scene groups were resampled with replacement (${int(R.id.miou_8.n_boot)} replicates), using the same replicates for all models (paired). In each replicate, mIoU is computed for each seed and averaged over the three seeds. mIoU: mean ± standard deviation over three seeds. 95% CI: percentile interval of the seed-averaged mIoU.${posNote(R.id.miou_8)} Bold: best mIoU.`));
}

// ---------------- ID: 장면 중복 제외 sensitivity (train / val 기준) ----------------
{
  // 열 = 유사도 기준 (전체, s < 0.94, 0.92, 0.90), 두 부분: (a) train과 비슷한 test 제외 (b) val과 비슷한 test 제외
  const panels = [["(a) Test frames similar to a training frame removed", R.id.scene_disjoint_8],
                  ["(b) Test frames similar to a validation frame removed", R.id.scene_disjoint_val_8]];
  const names = Object.keys(panels[0][1][0].models);
  const head = ["Model", "All", ...panels[0][1].slice(1).map(s => `s < ${s.threshold.toFixed(2)}`)];
  const rows = [], sep = new Set();

  panels.forEach(([title, subs]) => {
    sep.add(rows.length);
    rows.push([{ text: title, align: L, italic: true, columnSpan: head.length }]);
    rows.push([{ text: "Test frames", align: L }, ...subs.map(s => ({ text: int(s.num_images) }))]);
    names.forEach(n => rows.push([{ text: label(n), align: L }, ...subs.map(s => {
      const best = Math.max(...names.map(k => s.models[k].mean));
      return { text: ms(s.models[n]), bold: s.models[n].mean === best };
    })]));
  });
  sep.delete(0);

  children.push(caption("Y", `ID test mIoU over eight classes after removing test frames with a near-duplicate training or validation frame.`));
  children.push(table([3100, 1650, 1650, 1650, 1650], head, rows, [L, C, C, C, C], sep));
  children.push(note(`s: cosine similarity between a test frame and its most similar frame in the reference set (DINOv2 embedding); the reference set is the training set in (a) and the validation set, which was used for early stopping and configuration selection, in (b). Each column keeps only the test frames below the threshold. Removed frames also tend to show common scenes, so the absolute decrease is not attributable to leakage alone; the ranking of the models and the margin of the final configuration are the quantities of interest. Values are mean ± standard deviation over three seeds. Bold: best value in each column.`));
}

// ---------------- OOD: 촬영 세션 bootstrap ----------------
{
  const rows = bootRows(R.ood.miou_6);
  children.push(caption("Z", `Session-grouped bootstrap of the out-of-distribution (OOD) mIoU on the barrier-free dataset over six classes.`));
  children.push(table(W, HEAD, rows, [L, C, C, C], new Set([rows.length - 1])));
  children.push(note(`OOD: barrier-free dataset (${int(R.ood.num_images)} images, ${int(R.ood.miou_6.n_groups)} recording sessions; a session is one region, recording device and date). Recording sessions were resampled with replacement (${int(R.ood.miou_6.n_boot)} replicates), using the same replicates for all models (paired). In each replicate, mIoU is computed for each seed and averaged over the three seeds. Sidewalk, Roadway and Alley are merged in both ground truth and prediction. mIoU: mean ± standard deviation over three seeds. 95% CI: percentile interval of the seed-averaged mIoU.${posNote(R.ood.miou_6)} Bold: best mIoU.`));
}

saveDoc(children, OUT);


/*
실행 명령어 예시 (paper_docx 폴더에서 npm install 한 번):
    python scene_groups.py --data-root "/media/taein/PortableSSD/TaeinKim/인도보행 영상/서피스마스킹"
    python grouped_bootstrap.py
    node paper_docx/grouped_bootstrap_tables.js trained_models/pt/grouped_bootstrap.json \
        trained_models/pt/scene_groups/split_frame_seed42.json trained_models/pt/grouped_bootstrap_tables.docx
*/
