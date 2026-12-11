// ===================================================================
// OOD(베리어프리존) 라벨 매핑 표: 원본 라벨 → OOD 평가 6개 클래스
//   원고 Table 3(인도보행 영상 라벨 → 8개 클래스)과 같은 형식
//   내용은 seg/barrierfree.py의 OOD_CLASSES / FALLBACKS / OOD_DRAW_ORDER와 같아야 함 (바꾸면 여기도 수정)
// ===================================================================
const { C, table, caption, note, saveDoc } = require("./style");

const OUT = process.argv[2];

// 표시 이름은 Table 4 / Figure 3과 맞춤
const ROWS = [
  ["Background", "unlabeled pixels and all other labels"],
  ["Sidewalk/Roadway/Alley", "walkway_paved, walkway_block, block_state_normal ¹, bump_slow"],
  ["Braille Block", "brailleblock_dot, brailleblock_line, brailleblock_dot_broken, brailleblock_line_broken"],
  ["Crosswalk", "planecrosswalk_normal, planecrosswalk_broken"],
  ["Bike Lane", "bicycleroad_normal, bicycleroad_broken"],
  ["Caution Zone", "stair_normal, stair_broken, continuity_tree, continuity_manhole, sewer_cross, sewer_line"],
];

const children = [
  caption("X", "Semantic label mapping from the barrier-free dataset labels to the six classes used for out-of-distribution evaluation."),
  table([2400, 6400], ["Reorganized Class", "Original Dataset Labels"], ROWS.map(r => r.map(text => ({ text }))), [C, C]),
  note("Only polygon annotations are used; bounding-box annotations are ignored. Sidewalk, Roadway and Alley are merged because the barrier-free labels describe the surface material (paved or block) rather than whether the surface is a sidewalk, roadway or alley. Where polygons of different classes overlap, Caution Zone and Braille Block take precedence over Bike Lane and Crosswalk, which take precedence over Sidewalk/Roadway/Alley. Pixels that no listed polygon covers, including other barrier-free object labels such as ramps, parking spaces and flower beds, are treated as Background. The model's Sidewalk, Roadway and Alley predictions are merged in the same way."),
  note("¹ Used only in images without walkway_block, because block_state_normal mostly duplicates walkway_block regions in the remaining images."),
];

saveDoc(children, OUT);


/*
실행 명령어 예시 (paper_docx 폴더에서 npm install 한 번):
    node paper_docx/ood_label_mapping.js trained_models/pt/ood_label_mapping.docx
*/
