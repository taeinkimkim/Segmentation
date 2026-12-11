import colorsys
import hashlib
import json
import os
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import ttk
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

from .barrierfree import Annotation, BarrierFreeDataset


ALL = "(전체)"

STATUS_MARKS = {"ok": "✔", "ng": "✘", None: "·"}
STATUS_COLORS = {"ok": "#2e7d32", "ng": "#c62828", None: "#000000"}
STATUS_FILTERS = {"전체": "all", "미검토": None, "OK": "ok", "NG": "ng"}


def category_color(category: str) -> tuple:
    """category 이름으로 정해지는 고정 RGB 색 (실행할 때마다 동일)"""

    hue = int(hashlib.md5(category.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1.0)

    return int(r * 255), int(g * 255), int(b * 255)


def to_hex(rgb) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


# ===================================================================
# 검토 결과 저장 (OK / NG)
# ===================================================================
class ReviewStore:
    """이미지별 검토 결과를 JSON으로 저장. key는 dataset root 기준 라벨 상대 경로"""

    def __init__(self, path, root):
        self.path = Path(path)
        self.root = Path(root)
        self.reviews = {}

        if self.path.exists():
            self.reviews = json.loads(self.path.read_text(encoding="utf-8"))["reviews"]

    def key(self, label_path: Path) -> str:
        return label_path.relative_to(self.root).as_posix()

    def get(self, label_path: Path) -> Optional[str]:
        return self.reviews.get(self.key(label_path))

    def set(self, label_path: Path, status: Optional[str]):
        if status is None:
            self.reviews.pop(self.key(label_path), None)
        else:
            self.reviews[self.key(label_path)] = status

        self.save()

    def counts(self) -> dict:
        values = list(self.reviews.values())

        return {"ok": values.count("ok"), "ng": values.count("ng")}

    def save(self):
        data = {
            "root": str(self.root),
            "updated": datetime.now().isoformat(timespec="seconds"),
            "counts": self.counts(),
            "reviews": dict(sorted(self.reviews.items())),
        }

        self.path.parent.mkdir(parents=True, exist_ok=True)

        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)


# ===================================================================
# 오버레이 렌더링
# ===================================================================
def render_overlay(image: np.ndarray, annotations: List[Annotation], scale: float, alpha: float,
                   show_fill=True, show_outline=True, highlight: Optional[int] = None) -> np.ndarray:
    """
    이미 resize된 이미지(RGB) 위에 annotation을 그린다.

    - polygon  : 하나씩 차례로 alpha 블렌딩 → 겹친 영역은 색이 섞여 보임
    - rectangle: 테두리만
    - highlight: 선택된 annotation만 진하게, 나머지는 흐리게
    """

    out = image.astype(np.float32)
    h, w = image.shape[:2]

    for i, ann in enumerate(annotations):
        if ann.kind != "polygon" or not show_fill or len(ann.points) < 3:
            continue

        a = alpha if highlight is None or i == highlight else alpha * 0.25
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [np.round(ann.points * scale).astype(np.int32)], 1)

        region = mask.astype(bool)
        out[region] = out[region] * (1 - a) + np.array(category_color(ann.category)) * a

    out = out.astype(np.uint8)

    for i, ann in enumerate(annotations):
        selected = highlight is not None and i == highlight
        dimmed = highlight is not None and not selected
        color = (255, 255, 255) if selected else category_color(ann.category)
        thickness = 3 if selected else 1 if dimmed else 2
        pts = np.round(ann.points * scale).astype(np.int32)

        if ann.kind == "rectangle":
            cv2.rectangle(out, tuple(pts[0]), tuple(pts[1]), color, thickness, cv2.LINE_AA)
        elif show_outline or selected:
            cv2.polylines(out, [pts], True, color, thickness, cv2.LINE_AA)

    return out


# ===================================================================
# UI
# ===================================================================
class LabelViewer:
    """
    [원천] 이미지 위에 [라벨] annotation을 마스킹해서 보여주는 검토용 뷰어

    단축키:
        ← / →, A / D : 이전 / 다음 이미지
        Space        : 마스크 켜기 / 끄기 (원본과 비교)
        1 / O        : OK 표시 후 다음 이미지
        2 / X        : NG 표시 후 다음 이미지
        0            : 검토 표시 지우기
        Esc          : annotation 선택 해제
        이미지 클릭  : 클릭 위치의 annotation 선택 (겹치면 가장 작은 것)
    """

    def __init__(self, dataset: BarrierFreeDataset, review_path):
        self.dataset = dataset
        self.reviews = ReviewStore(review_path, dataset.root)
        self.category_stats = dataset.category_stats()

        self.visible_indices: List[int] = []
        self.pos = 0
        self.hidden_categories = set()
        self.highlight: Optional[int] = None

        self.image: Optional[np.ndarray] = None
        self.image_index: Optional[int] = None
        self.shown_annotations: List[Annotation] = []
        self.view = {"scale": 1.0, "ox": 0, "oy": 0}
        self.render_job = None

        self.root = tk.Tk()
        self.root.title("Barrier-free Label Viewer")
        self.root.geometry("1700x950")

        self.build_left_panel()
        self.build_right_panel()
        self.build_canvas()
        self.bind_keys()

        self.apply_filter(start_unreviewed=True)

    # ---------------------------------------------------------------
    # 레이아웃
    # ---------------------------------------------------------------
    def build_left_panel(self):
        panel = ttk.Frame(self.root, padding=6)
        panel.pack(side=tk.LEFT, fill=tk.Y)

        ttk.Label(panel, text="카테고리 필터").pack(anchor=tk.W)

        categories = [ALL] + [
            f"{cat} | {s['name']} ({s['images']})" for cat, s in self.category_stats.items()
        ]
        self.category_filter = ttk.Combobox(panel, values=categories, state="readonly", width=40)
        self.category_filter.set(ALL)
        self.category_filter.pack(fill=tk.X, pady=(0, 6))
        self.category_filter.bind("<<ComboboxSelected>>", lambda e: self.apply_filter())

        ttk.Label(panel, text="검토 상태 필터").pack(anchor=tk.W)

        self.status_filter = ttk.Combobox(panel, values=list(STATUS_FILTERS), state="readonly", width=40)
        self.status_filter.set("전체")
        self.status_filter.pack(fill=tk.X, pady=(0, 6))
        self.status_filter.bind("<<ComboboxSelected>>", lambda e: self.apply_filter())

        list_frame = ttk.Frame(panel)
        list_frame.pack(fill=tk.BOTH, expand=True)

        self.file_list = tk.Listbox(list_frame, width=42, activestyle="none", exportselection=False)
        scroll = ttk.Scrollbar(list_frame, command=self.file_list.yview)
        self.file_list.configure(yscrollcommand=scroll.set)

        self.file_list.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.file_list.bind("<<ListboxSelect>>", self.on_file_select)

        self.count_label = ttk.Label(panel, text="")
        self.count_label.pack(anchor=tk.W, pady=(6, 0))

    def build_right_panel(self):
        panel = ttk.Frame(self.root, padding=6, width=320)
        panel.pack(side=tk.RIGHT, fill=tk.Y)

        # 표시 옵션
        options = ttk.LabelFrame(panel, text="표시 옵션", padding=6)
        options.pack(fill=tk.X)

        self.overlay_on = tk.BooleanVar(value=True)
        self.show_fill = tk.BooleanVar(value=True)
        self.show_outline = tk.BooleanVar(value=True)
        self.show_rect = tk.BooleanVar(value=False)
        self.show_names = tk.BooleanVar(value=True)
        self.alpha = tk.DoubleVar(value=0.45)

        for text, var in [("마스크 표시 (Space)", self.overlay_on),
                          ("polygon 채우기", self.show_fill),
                          ("polygon 테두리", self.show_outline),
                          ("rectangle (bbox) 표시", self.show_rect),
                          ("카테고리 이름 표시", self.show_names)]:
            ttk.Checkbutton(options, text=text, variable=var, command=self.refresh_annotations).pack(anchor=tk.W)

        ttk.Label(options, text="투명도").pack(anchor=tk.W, pady=(6, 0))
        ttk.Scale(options, from_=0.05, to=1.0, variable=self.alpha,
                  command=lambda v: self.schedule_render()).pack(fill=tk.X)

        # 검토 버튼
        review = ttk.LabelFrame(panel, text="검토", padding=6)
        review.pack(fill=tk.X, pady=(8, 0))

        ttk.Button(review, text="OK (1)", command=lambda: self.mark("ok")).pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Button(review, text="NG (2)", command=lambda: self.mark("ng")).pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Button(review, text="지우기 (0)", command=lambda: self.mark(None)).pack(side=tk.LEFT, expand=True, fill=tk.X)

        # 현재 이미지의 카테고리 on/off
        categories = ttk.LabelFrame(panel, text="카테고리 (현재 이미지)", padding=6)
        categories.pack(fill=tk.BOTH, expand=True, pady=(8, 0))

        buttons = ttk.Frame(categories)
        buttons.pack(fill=tk.X)
        ttk.Button(buttons, text="모두 보기", command=lambda: self.set_all_categories(True)).pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Button(buttons, text="모두 숨기기", command=lambda: self.set_all_categories(False)).pack(side=tk.LEFT, expand=True, fill=tk.X)

        self.category_frame = ttk.Frame(categories)
        self.category_frame.pack(fill=tk.BOTH, expand=True, pady=(4, 0))
        self.category_vars = {}

        # 현재 이미지의 annotation 목록
        anns = ttk.LabelFrame(panel, text="Annotation (클릭하면 강조)", padding=6)
        anns.pack(fill=tk.BOTH, expand=True, pady=(8, 0))

        self.ann_list = tk.Listbox(anns, width=40, height=14, activestyle="none", exportselection=False)
        self.ann_list.pack(fill=tk.BOTH, expand=True)
        self.ann_list.bind("<<ListboxSelect>>", self.on_ann_select)

    def build_canvas(self):
        center = ttk.Frame(self.root)
        center.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(center, bg="#202020", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda e: self.schedule_render())
        self.canvas.bind("<Button-1>", self.on_canvas_click)

        self.status_bar = ttk.Label(center, text="", anchor=tk.W, padding=(6, 3))
        self.status_bar.pack(fill=tk.X)

    def bind_keys(self):
        bindings = {
            "<Left>": lambda e: self.move(-1), "<a>": lambda e: self.move(-1),
            "<Right>": lambda e: self.move(1), "<d>": lambda e: self.move(1),
            "<space>": lambda e: self.toggle_overlay(),
            "<Key-1>": lambda e: self.mark("ok"), "<o>": lambda e: self.mark("ok"),
            "<Key-2>": lambda e: self.mark("ng"), "<x>": lambda e: self.mark("ng"),
            "<Key-0>": lambda e: self.mark(None),
            "<Escape>": lambda e: self.select_annotation(None),
        }

        # 체크박스 / 버튼에 포커스가 있을 때 Space가 해당 위젯까지 눌러버리지 않도록
        for widget_class in ("TCheckbutton", "TButton"):
            self.root.unbind_class(widget_class, "<Key-space>")

        for key, fn in bindings.items():
            self.root.bind_all(key, lambda e, fn=fn: (fn(e), "break")[1])

    # ---------------------------------------------------------------
    # 이미지 목록 / 이동
    # ---------------------------------------------------------------
    def apply_filter(self, start_unreviewed=False):
        category = self.category_filter.get().split(" | ")[0]
        status = STATUS_FILTERS[self.status_filter.get()]

        self.visible_indices = [
            i for i, sample in enumerate(self.dataset.samples)
            if (category == ALL or category in sample.categories)
            and (status == "all" or self.reviews.get(sample.label_path) == status)
        ]

        self.file_list.delete(0, tk.END)

        for i in self.visible_indices:
            self.file_list.insert(tk.END, "")
            self.update_list_entry(self.file_list.size() - 1)

        self.pos = 0

        if start_unreviewed:
            self.pos = next((p for p, i in enumerate(self.visible_indices)
                             if self.reviews.get(self.dataset[i].label_path) is None), 0)

        self.show_current()

    def update_list_entry(self, pos):
        sample = self.dataset[self.visible_indices[pos]]
        status = self.reviews.get(sample.label_path)

        self.file_list.delete(pos)
        self.file_list.insert(pos, f"{STATUS_MARKS[status]} {sample.image_path.name}")
        self.file_list.itemconfig(pos, foreground=STATUS_COLORS[status])

    def move(self, step):
        if not self.visible_indices:
            return

        self.pos = max(0, min(len(self.visible_indices) - 1, self.pos + step))
        self.show_current()

    def on_file_select(self, event):
        selection = self.file_list.curselection()

        if selection and selection[0] != self.pos:
            self.pos = selection[0]
            self.show_current()

    def show_current(self):
        self.highlight = None

        if not self.visible_indices:
            self.image = None
            self.image_index = None
            self.canvas.delete("all")
            self.rebuild_category_panel()
            self.refresh_annotations()
            return

        self.file_list.selection_clear(0, tk.END)
        self.file_list.selection_set(self.pos)
        self.file_list.see(self.pos)

        index = self.visible_indices[self.pos]

        if index != self.image_index:
            sample = self.dataset[index]
            self.image = np.array(Image.open(sample.image_path).convert("RGB"))
            self.image_index = index

        self.rebuild_category_panel()
        self.refresh_annotations()

    # ---------------------------------------------------------------
    # 카테고리 / annotation 선택
    # ---------------------------------------------------------------
    def current_sample(self):
        return self.dataset[self.image_index] if self.image_index is not None else None

    def rebuild_category_panel(self):
        for child in self.category_frame.winfo_children():
            child.destroy()

        self.category_vars = {}
        sample = self.current_sample()

        if sample is None:
            return

        counts = {}

        for ann in sample.annotations:
            counts.setdefault((ann.category, ann.name), {"polygon": 0, "rectangle": 0})[ann.kind] += 1

        for (category, name), kinds in sorted(counts.items()):
            row = ttk.Frame(self.category_frame)
            row.pack(fill=tk.X)

            tk.Label(row, bg=to_hex(category_color(category)), width=2).pack(side=tk.LEFT, padx=(0, 4))

            kind_text = ", ".join(f"{k[0].upper()}{n}" for k, n in kinds.items() if n)
            var = tk.BooleanVar(value=category not in self.hidden_categories)
            self.category_vars[category] = var

            ttk.Checkbutton(row, text=f"{name} ({category}) [{kind_text}]", variable=var,
                            command=lambda c=category: self.toggle_category(c)).pack(side=tk.LEFT, anchor=tk.W)

    def toggle_category(self, category):
        if self.category_vars[category].get():
            self.hidden_categories.discard(category)
        else:
            self.hidden_categories.add(category)

        self.refresh_annotations()

    def set_all_categories(self, visible: bool):
        for category, var in self.category_vars.items():
            var.set(visible)

            if visible:
                self.hidden_categories.discard(category)
            else:
                self.hidden_categories.add(category)

        self.refresh_annotations()

    def refresh_annotations(self):
        """표시 대상 annotation 목록을 다시 계산하고 다시 그린다."""

        sample = self.current_sample()
        self.shown_annotations = []

        if sample is not None:
            self.shown_annotations = [
                ann for ann in sample.annotations
                if ann.category not in self.hidden_categories
                and (ann.kind == "polygon" or self.show_rect.get())
            ]

        self.highlight = None
        self.ann_list.delete(0, tk.END)

        for ann in self.shown_annotations:
            self.ann_list.insert(tk.END, f"{ann.ann_id:<14} {ann.name}")
            self.ann_list.itemconfig(tk.END, foreground=to_hex([int(c * 0.6) for c in category_color(ann.category)]))

        self.update_status()
        self.schedule_render()

    def select_annotation(self, index: Optional[int]):
        self.highlight = index
        self.ann_list.selection_clear(0, tk.END)

        if index is not None:
            self.ann_list.selection_set(index)
            self.ann_list.see(index)

        self.schedule_render()

    def on_ann_select(self, event):
        selection = self.ann_list.curselection()
        index = selection[0] if selection else None

        self.select_annotation(None if index == self.highlight else index)

    def on_canvas_click(self, event):
        """클릭 위치를 포함하는 annotation 중 면적이 가장 작은 것을 선택"""

        if self.image is None or not self.overlay_on.get():
            return

        x = (event.x - self.view["ox"]) / self.view["scale"]
        y = (event.y - self.view["oy"]) / self.view["scale"]

        hits = []

        for i, ann in enumerate(self.shown_annotations):
            if ann.kind == "rectangle":
                (x1, y1), (x2, y2) = ann.points
                inside = x1 <= x <= x2 and y1 <= y <= y2
            else:
                inside = len(ann.points) >= 3 and cv2.pointPolygonTest(ann.points, (x, y), False) >= 0

            if inside:
                hits.append((ann.area, i))

        self.select_annotation(min(hits)[1] if hits else None)

    # ---------------------------------------------------------------
    # 검토 표시
    # ---------------------------------------------------------------
    def mark(self, status: Optional[str]):
        sample = self.current_sample()

        if sample is None:
            return

        self.reviews.set(sample.label_path, status)
        self.update_list_entry(self.pos)

        if status is not None and self.pos < len(self.visible_indices) - 1:
            self.move(1)
        else:
            self.show_current()

    def toggle_overlay(self):
        self.overlay_on.set(not self.overlay_on.get())
        self.schedule_render()

    def update_status(self):
        counts = self.reviews.counts()
        total = len(self.dataset)

        self.count_label.configure(
            text=f"표시 {len(self.visible_indices)} / 전체 {total}  |  OK {counts['ok']}  NG {counts['ng']}  "
                 f"미검토 {total - counts['ok'] - counts['ng']}"
        )

        sample = self.current_sample()

        if sample is None:
            self.status_bar.configure(text="조건에 맞는 이미지가 없습니다.")
            return

        n_poly = sum(ann.kind == "polygon" for ann in sample.annotations)
        n_rect = len(sample.annotations) - n_poly
        status = self.reviews.get(sample.label_path) or "미검토"

        self.status_bar.configure(
            text=f"[{self.pos + 1}/{len(self.visible_indices)}]  {sample.image_path.parent.name}/{sample.image_path.name}"
                 f"  |  polygon {n_poly}, rectangle {n_rect}  |  검토: {status.upper()}"
        )

    # ---------------------------------------------------------------
    # 그리기
    # ---------------------------------------------------------------
    def schedule_render(self):
        """창 크기 변경 / 슬라이더 이동 시 렌더링이 몰리지 않도록 묶어서 1번만 실행"""

        if self.render_job is not None:
            self.root.after_cancel(self.render_job)

        self.render_job = self.root.after(30, self.render)

    def render(self):
        self.render_job = None
        self.canvas.delete("all")

        if self.image is None:
            return

        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        h, w = self.image.shape[:2]
        scale = min(cw / w, ch / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))

        self.view = {"scale": scale, "ox": (cw - nw) // 2, "oy": (ch - nh) // 2}

        resized = cv2.resize(self.image, (nw, nh), interpolation=cv2.INTER_AREA)

        if self.overlay_on.get():
            resized = render_overlay(resized, self.shown_annotations, scale, self.alpha.get(),
                                     show_fill=self.show_fill.get(), show_outline=self.show_outline.get(),
                                     highlight=self.highlight)

        self.photo = ImageTk.PhotoImage(Image.fromarray(resized))
        self.canvas.create_image(self.view["ox"], self.view["oy"], image=self.photo, anchor=tk.NW)

        if self.overlay_on.get() and self.show_names.get():
            self.draw_names()

    def draw_names(self):
        scale, ox, oy = self.view["scale"], self.view["ox"], self.view["oy"]

        for i, ann in enumerate(self.shown_annotations):
            if self.highlight is not None and i != self.highlight:
                continue

            x, y = ann.points[0] if ann.kind == "rectangle" else ann.points.mean(axis=0)
            anchor = tk.NW if ann.kind == "rectangle" else tk.CENTER

            text = self.canvas.create_text(ox + x * scale, oy + y * scale, text=ann.name,
                                           fill="white", anchor=anchor, font=("TkDefaultFont", 10, "bold"))
            bg = self.canvas.create_rectangle(self.canvas.bbox(text), fill=to_hex(category_color(ann.category)),
                                              outline="")
            self.canvas.tag_lower(bg, text)

    def run(self):
        self.root.mainloop()
