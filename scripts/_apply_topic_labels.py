"""Apply assisted human-review labels to the 31 topic rows of the gold set.

Labels were derived by reading each candidate's title + authority + issue_date
+ excerpt and selecting the genuine canonical source(s). Queries where no
candidate was a confident canonical source are left empty (needs_review) on
purpose — mislabeling a superseded/tangential doc as gold is worse than leaving
it for a human.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from configs import config

# id -> expected_doc_ids  (empty list = still needs_review)
LABELS: dict[str, list[str]] = {
    "topic_000": ["142881", "153870"],   # Luật DN 2020 + NĐ 01/2021 đăng ký DN
    "topic_001": ["153870", "81326"],    # đăng ký DN decrees (hồ sơ DNTN, Điều 21)
    "topic_002": ["142881"],             # Luật DN 2020 (loại hình DN)
    "topic_003": ["142881", "153870"],   # Luật DN Điều 27 + NĐ 01/2021
    "topic_004": ["142881"],             # Luật DN Điều 112 (vốn CP)
    "topic_005": [],                     # no canonical TNDN rate doc in candidates
    "topic_006": [],                     # VAT law not in candidates
    "topic_007": [],                     # PIT law (Điều 4 miễn thuế) not in candidates
    "topic_008": [],                     # Luật Quản lý thuế not in candidates
    "topic_009": ["153870", "81326"],    # đăng ký DN = mã số DN (=MST)
    "topic_010": [],                     # BLLĐ 2019 (48h/tuần) not in candidates
    "topic_011": ["152668"],             # NĐ 145/2020 Điều 66 (nghỉ hằng năm)
    "topic_012": [],                     # BLLĐ Điều 20 (loại HĐLĐ) not in candidates
    "topic_013": ["152668"],             # NĐ 145/2020 (trợ cấp thôi việc)
    "topic_014": ["183939", "168670"],   # NĐ lương tối thiểu vùng (2025, 2024)
    "topic_015": ["142867", "147720"],   # Luật Đầu tư 2020 + NĐ 31/2021
    "topic_016": ["173412", "140555"],   # NĐ vận tải đường bộ 2024 + NĐ 10/2020
    "topic_017": ["129350"],             # Luật Du lịch 2017 (Điều 31)
    "topic_018": ["105742"],             # thủ tục cấp GCN đủ điều kiện ATTP
    "topic_019": ["146648", "148327"],   # Luật Cư trú Điều 22 + quy trình ĐK cư trú
    "topic_020": ["113113"],             # national cơ chế một cửa definition
    "topic_021": ["95309"],              # excerpt = "30 ngày" (Luật Khiếu nại)
    "topic_022": ["151943"],             # NĐ 118/2021 chi tiết Luật XLVPHC
    "topic_023": ["95942", "96115"],     # BLDS 2015 + BLTTDS 2015
    "topic_024": ["95942"],              # BLDS Điều 117
    "topic_025": ["95942"],              # BLDS thừa kế theo pháp luật
    "topic_026": ["95942"],              # BLDS (HĐ mua bán tài sản)
    "topic_027": [],                     # Luật Thương mại 2005 not present (only 1997)
    "topic_028": ["129582", "172466"],   # NĐ 81/2018 + NĐ 2024 xúc tiến TM (khuyến mại)
    "topic_029": ["126384"],             # TANDTC guidance on Luật Trọng tài TM (procedure)
    "topic_030": [],                     # Luật TM 2005 (8%) not in candidates
}

path = Path(config.paths.data_eval) / "gold_set.json"
gold = json.loads(path.read_text(encoding="utf-8"))

updated = 0
for e in gold:
    eid = e.get("id")
    if eid in LABELS:
        ids = LABELS[eid]
        e["expected_doc_ids"] = ids
        e["label_status"] = "labeled" if ids else "needs_review"
        if ids:
            updated += 1

path.write_text(json.dumps(gold, ensure_ascii=False, indent=2), encoding="utf-8")

# Re-read from disk to confirm persistence (guards against external revert)
check = json.loads(path.read_text(encoding="utf-8"))
from collections import Counter
grounded = sum(1 for e in check if e.get("expected_doc_ids"))
by_status = Counter(e.get("label_status", "?") for e in check)
print(f"topic rows labeled this pass: {updated}")
print(f"total grounded now: {grounded}/{len(check)}")
print(f"label_status: {dict(by_status)}")
print(f"still needs_review: {[e['id'] for e in check if not e.get('expected_doc_ids')]}")
