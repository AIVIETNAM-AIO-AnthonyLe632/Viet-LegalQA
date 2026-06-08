"""Populate a few answer_ground_truth reference answers in the gold set.

These are ASSISTED DRAFTS, grounded in the content of the labeled source docs
(and standard Vietnamese law). They are marked answer_source="assisted_draft"
and should be expert-reviewed before being cited — same discipline as the doc
labels. Only queries whose source law is actually in the corpus are populated.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from configs import config

REFERENCES: dict[str, str] = {
    "topic_002": (
        "Theo Luật Doanh nghiệp 2020, có bốn loại hình doanh nghiệp: "
        "(1) Công ty trách nhiệm hữu hạn (gồm công ty TNHH một thành viên và "
        "công ty TNHH hai thành viên trở lên); (2) Công ty cổ phần; "
        "(3) Công ty hợp danh; (4) Doanh nghiệp tư nhân."
    ),
    "topic_004": (
        "Theo Luật Doanh nghiệp 2020 (Điều 112), vốn điều lệ của công ty cổ phần "
        "là tổng mệnh giá cổ phần các loại đã bán. Khi đăng ký thành lập, vốn điều lệ "
        "là tổng mệnh giá cổ phần các loại đã được đăng ký mua và ghi trong Điều lệ "
        "công ty. Luật không quy định mức vốn điều lệ tối thiểu chung, trừ một số "
        "ngành, nghề kinh doanh có điều kiện."
    ),
    "topic_014": (
        "Theo Nghị định 74/2024/NĐ-CP, mức lương tối thiểu vùng theo tháng: "
        "Vùng I: 4.960.000 đồng; Vùng II: 4.410.000 đồng; Vùng III: 3.860.000 đồng; "
        "Vùng IV: 3.450.000 đồng."
    ),
    "topic_023": (
        "Theo Bộ luật Dân sự 2015, thời hiệu khởi kiện vụ án dân sự được tính từ ngày "
        "người có quyền yêu cầu biết hoặc phải biết quyền, lợi ích hợp pháp của mình "
        "bị xâm phạm. Thời hiệu cụ thể tùy loại tranh chấp; ví dụ thời hiệu khởi kiện "
        "về hợp đồng là 03 năm (Điều 429)."
    ),
    "topic_024": (
        "Theo Điều 117 Bộ luật Dân sự 2015, giao dịch dân sự có hiệu lực khi đáp ứng "
        "các điều kiện: (a) chủ thể có năng lực pháp luật dân sự, năng lực hành vi dân "
        "sự phù hợp với giao dịch; (b) chủ thể tham gia hoàn toàn tự nguyện; (c) mục "
        "đích và nội dung của giao dịch không vi phạm điều cấm của luật, không trái đạo "
        "đức xã hội. Hình thức của giao dịch là điều kiện có hiệu lực khi luật có quy định."
    ),
}

path = Path(config.paths.data_eval) / "gold_set.json"
gold = json.loads(path.read_text(encoding="utf-8"))

n = 0
for e in gold:
    if e.get("id") in REFERENCES:
        e["answer_ground_truth"] = REFERENCES[e["id"]]
        e["answer_source"] = "assisted_draft"
        n += 1

path.write_text(json.dumps(gold, ensure_ascii=False, indent=2), encoding="utf-8")

# Re-read to confirm persistence
check = json.loads(path.read_text(encoding="utf-8"))
have = [e["id"] for e in check if e.get("answer_ground_truth")]
print(f"reference answers written this pass: {n}")
print(f"entries with answer_ground_truth now: {len(have)} -> {have}")
