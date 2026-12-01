"""Rule-based bilingual report/Q&A; no generation service or model required."""
from dataclasses import dataclass
import json
import re
import unicodedata

from .evidence import EvidenceClaim, extract_evidence_claims


@dataclass(frozen=True)
class AnalystAnswer:
    supported: bool
    answer: str
    claims: list[EvidenceClaim]
    refusal_reason: str | None


def _language(language):
    if language not in ("vi", "en"):
        raise ValueError("language must be 'vi' or 'en'")


def _normalize(text):
    text = unicodedata.normalize("NFKD", text.casefold()).replace("đ", "d")
    return " ".join("".join(c for c in text if not unicodedata.combining(c)).split())


LABELS = {
    "vi": {
        "data_quality": "Tổng quan đoạn video",
        "team_shape": "Hình khối đội bóng",
        "spatial": "Chiếm lĩnh không gian & các tuyến",
        "possession": "Kiểm soát bóng",
        "player_workload": "Vận động cầu thủ",
        "events": "Tình huống đáng chú ý",
    },
    "en": {
        "data_quality": "Observation window and calibration status",
        "team_shape": "Visible team geometry",
        "spatial": "Geometric Voronoi / reference-axis lines",
        "possession": "Proximity possession",
        "player_workload": "Observed track workload",
        "events": "Candidate events",
    },
}


def _num(val, default=None):
    return val if isinstance(val, (int, float)) and not isinstance(val, bool) else default


def _render_vi(claim: EvidenceClaim) -> str:
    m = claim.metrics
    cat = claim.category
    if cat == "data_quality":
        fc = _num(m.get("frame_count"), 0)
        st = _num(m.get("start_time_s"))
        et = _num(m.get("end_time_s"))
        counts = m.get("calibration_status_counts")
        parts = []
        if st is not None and et is not None:
            parts.append(f"Đoạn video dài **{et - st:.1f} giây** ({st:.1f}s – {et:.1f}s)")
        parts.append(f"đã phân tích **{int(fc)} khung hình**")
        if isinstance(counts, dict) and counts:
            total = sum(v for v in counts.values() if isinstance(v, (int, float)))
            ok = (_num(counts.get("OK"), 0) or 0) + (_num(counts.get("RECOVERED_FLOW"), 0) or 0)
            if total > 0:
                parts.append(f"tỷ lệ định vị sân thành công đạt **{ok / total * 100:.1f}%**")
        return "- " + ", ".join(parts) + "."

    if cat == "possession":
        t0 = _num(m.get("team0_share_of_controlled_pct"), 0.0)
        t1 = _num(m.get("team1_share_of_controlled_pct"), 0.0)
        t0f = int(_num(m.get("team0_frames"), 0))
        t1f = int(_num(m.get("team1_frames"), 0))
        ctrl = int(_num(m.get("controlled_frames"), 0))
        contested = int(_num(m.get("contested_frames"), 0))
        free = int(_num(m.get("free_ball_frames"), 0))
        ball_rate = _num(m.get("known_ball_rate_pct"))
        if abs(t0 - t1) < 2.0:
            lead = "Hai đội kiểm soát bóng khá cân bằng"
        elif t0 > t1:
            lead = "Đội 0 kiểm soát bóng nhiều hơn"
        else:
            lead = "Đội 1 kiểm soát bóng nhiều hơn"
        extra = f", tỷ lệ nhận diện thấy bóng đạt **{ball_rate:.1f}%**" if ball_rate is not None else ""
        return (
            f"- **{lead}**: Đội 0 giữ bóng **{t0:.1f}%** ({t0f} khung hình), "
            f"Đội 1 giữ bóng **{t1:.1f}%** ({t1f} khung hình) trên tổng {ctrl} khung hình có đội kiểm soát "
            f"(tranh chấp: {contested}, bóng tự do: {free}{extra})."
        )

    if cat == "team_shape":
        tid = m.get("team_id", "?")
        vf = int(_num(m.get("valid_frames"), 0))
        details = []
        if _num(m.get("median_length_m")) is not None:
            details.append(f"chiều dài **{m['median_length_m']:.1f} m**")
        if _num(m.get("median_width_m")) is not None:
            details.append(f"độ rộng **{m['median_width_m']:.1f} m**")
        if _num(m.get("median_compactness_m")) is not None:
            details.append(f"độ gắn kết **{m['median_compactness_m']:.1f} m**")
        if _num(m.get("median_convex_hull_area_m2")) is not None:
            details.append(f"diện tích bao phủ **{m['median_convex_hull_area_m2']:.1f} m²**")
        return f"- **Đội {tid}** (quan sát rõ ở {vf} khung hình): " + ", ".join(details) + "."

    if cat == "spatial":
        if m.get("method") == "voronoi":
            vf = int(_num(m.get("valid_frames"), 0))
            t0 = _num(m.get("team0_mean_share"), 0.0) * 100.0
            t1 = _num(m.get("team1_mean_share"), 0.0) * 100.0
            return (
                f"- **Tỷ lệ chiếm lĩnh không gian sân**: Đội 0 chiếm **{t0:.1f}%**, "
                f"Đội 1 chiếm **{t1:.1f}%** (trên {vf} khung hình quan sát rõ)."
            )
        tid = m.get("team_id", "?")
        parts = []
        if _num(m.get("median_defensive_line_x_m")) is not None:
            parts.append(f"hàng thủ **{m['median_defensive_line_x_m']:.1f} m**")
        if _num(m.get("median_midfield_x_m")) is not None:
            parts.append(f"tuyến giữa **{m['median_midfield_x_m']:.1f} m**")
        if _num(m.get("median_attacking_line_x_m")) is not None:
            parts.append(f"hàng công **{m['median_attacking_line_x_m']:.1f} m**")
        if _num(m.get("median_block_depth_m")) is not None:
            parts.append(f"độ sâu khối đội hình **{m['median_block_depth_m']:.1f} m**")
        return f"- **Vị trí trung bình các tuyến của Đội {tid}**: " + ", ".join(parts) + "."

    if cat == "player_workload":
        tid = m.get("track_id", "?")
        parts = []
        if _num(m.get("total_distance_m")) is not None:
            parts.append(f"quãng đường **{m['total_distance_m']:.1f} m**")
        if _num(m.get("max_speed_mps")) is not None:
            parts.append(f"tốc độ tối đa **{m['max_speed_mps']:.1f} m/s**")
        if _num(m.get("sprint_count")) is not None:
            parts.append(f"tăng tốc **{int(m['sprint_count'])} lần**")
        if _num(m.get("observed_duration_s")) is not None:
            parts.append(f"thời gian quan sát {m['observed_duration_s']:.1f} giây")
        return f"- **Cầu thủ #{tid}**: " + ", ".join(parts) + "."

    if cat == "events":
        ev_label = "Chuyền bóng" if m.get("event_type") == "PASS" else "Mất bóng"
        st = _num(m.get("start_time_s"), 0.0)
        et = _num(m.get("end_time_s"), 0.0)
        fid = int(_num(m.get("from_track_id"), 0))
        tid = int(_num(m.get("to_track_id"), 0))
        ft = int(_num(m.get("from_team_id"), 0))
        tt = int(_num(m.get("to_team_id"), 0))
        dist = _num(m.get("distance_m"))
        dist_txt = f", cự ly **{dist:.1f} m**" if dist is not None else ""
        return (
            f"- **{ev_label}** ({st:.1f}s → {et:.1f}s): từ cầu thủ **#{fid}** (Đội {ft}) "
            f"sang cầu thủ **#{tid}** (Đội {tt}){dist_txt}."
        )

    return f"- {LABELS['vi'].get(cat, cat)}."


def _render(claim, language):
    if language == "vi":
        return _render_vi(claim)
    label = LABELS[language][claim.category]
    times = ""
    if len(claim.timestamps_s) == 2:
        times = f" [{claim.timestamps_s[0]} -> {claim.timestamps_s[1]} s]"
    metrics = json.dumps(claim.metrics, ensure_ascii=False, allow_nan=False, sort_keys=True)
    caveat = "Observed window only; evidence support " + claim.confidence + "; accuracy is not verified."
    return f"- {label}{times}: `{metrics}`. {caveat}"


def _scope(language):
    if language == "vi":
        return (
            "Các số liệu trên chỉ phản ánh những gì quan sát được trong đoạn video này, "
            "chưa đại diện cho cả trận đấu 90 phút hay tên thật của cầu thủ. "
            "Mã số #ID được hệ thống gán tự động để theo dõi chuyển động, "
            "còn tỷ lệ giữ bóng và đường chuyền được ước lượng từ vị trí cầu thủ và quả bóng trên sân."
        )
    return (
        "Supplied observed track window only, not full-match totals or real player identity. "
        "Track IDs are not real names. Geometry covers visible players only, not formations. "
        "Voronoi is geometric nearest-player partition, not velocity-based Pitch Control. "
        "Lines use the +X reference axis, not inferred actual attack direction. "
        "Proximity possession and PASS/TURNOVER are candidates, not verified touches. "
        "ESTIMATED coordinates, gaps, EMA and calibration errors affect results; confidence grades support, not correctness probability."
    )


def generate_tactical_report_markdown(report: dict, language: str = "vi") -> str:
    _language(language)
    claims = extract_evidence_claims(report)
    if language == "vi":
        groups = [
            ("1. Tổng quan đoạn video", {"data_quality"}),
            ("2. Thế trận & Kiểm soát bóng", {"possession"}),
            ("3. Đội hình & Chiếm lĩnh không gian", {"team_shape", "spatial"}),
            ("4. Các tình huống đáng chú ý", {"events"}),
            ("5. Cầu thủ hoạt động nổi bật", {"player_workload"}),
        ]
        text = ["# Báo cáo phân tích trận đấu"]
        for title, categories in groups:
            text.extend(["", "## " + title, ""])
            selected = [claim for claim in claims if claim.category in categories]
            text.extend([_render(claim, "vi") for claim in selected] or ["Chưa có dữ liệu trong đoạn video này."])
        text.extend(["", "## Lưu ý phạm vi dữ liệu", "", _scope("vi")])
        return "\n".join(text) + "\n"

    groups_en = [
        ("Observation Window & Data Quality", {"data_quality"}),
        ("Team & Spatial Summary", {"team_shape", "spatial"}),
        ("Possession & Candidate Events Timeline", {"possession", "events"}),
        ("Top Observed Tracks (not real identities)", {"player_workload"}),
    ]
    text = ["# Evidence-Based Tactical Report"]
    for en, categories in groups_en:
        text.extend(["", "## " + en, ""])
        selected = [claim for claim in claims if claim.category in categories]
        text.extend([_render(claim, "en") for claim in selected] or ["Insufficient evidence in the report."])
    text.extend(["", "## Mandatory Scope & Limitations", "", _scope("en")])
    limitations = sorted({limit for claim in claims for limit in claim.limitations})
    if limitations:
        text.extend(["", "Evidence limitations (verbatim):", ""])
        text.extend("- " + limit.replace("\n", " ") for limit in limitations)
    return "\n".join(text) + "\n"


def answer_question(report: dict, question: str, language: str = "vi") -> AnalystAnswer:
    _language(language)
    if not isinstance(question, str):
        raise ValueError("question must be a string")
    q = _normalize(question)
    # Guard before extraction/routing; mixed supported/unsupported queries refuse.
    # Vietnamese 'bao xa' means 'how far', not the expected-assists metric xA.
    guard_q = re.sub(r"\bbao xa\b", "bao distance", q)
    forbidden = (
        r"\b(xg|xa|offside|formation|formations)\b|expected goals|expected assists",
        r"\bviet vi\b",
        r"\b[345]\s*[-–—]\s*[12345]\s*[-–—]\s*[12345]\b",
        r"referee decision|refereeing|quyet dinh (cua )?trong tai|the phat|phat den|penalty decision|red card|yellow card",
        r"full[ -]?match|whole match|entire match|ca tran|toan tran|90 phut|90 minutes",
        r"real player|real name|player identit|ten that|danh tinh|ten cau thu|who is (track|player)",
    )
    if any(re.search(pattern, guard_q) for pattern in forbidden):
        reason = (
            "Hệ thống hiện chỉ phân tích dữ liệu vị trí và di chuyển thực tế trong đoạn video này, "
            "chưa hỗ trợ tính bàn thắng kỳ vọng (xG/xA), bắt việt vị, nhận định trọng tài, "
            "sơ đồ đội hình cố định, thống kê cả trận 90 phút hay nhận diện tên thật cầu thủ."
            if language == "vi"
            else "Master §18: evidence does not support xG/xA, offside, formations, referee decisions, full-match totals or real identities."
        )
        return AnalystAnswer(False, reason, [], reason)

    routes = [
        ({"possession"}, r"possession|kiem soat bong|giu bong|cam bong|the tran"),
        ({"player_workload"}, r"distance|speed|sprint|workload|chay|toc do|quang duong|di chuyen|tang toc|noi bat"),
        ({"team_shape"}, r"shape|width|length|compact|do rong|chieu rong|chieu dai|doi hinh|bao phu"),
        ({"spatial"}, r"voronoi|space|spatial|khong gian|team lines|duong tuyen|chiem linh|cac tuyen"),
        ({"events"}, r"\bpass\b|passes|turnover|(?<!di )\bchuyen\b|chuyen bong|duong chuyen|mat bong|tinh huong"),
        ({"data_quality"}, r"quality|calibration|tin cay|chat luong|du lieu|tong quan"),
        ({"data_quality", "possession", "team_shape"}, r"tom tat|tong ket|summary"),
    ]
    categories = set()
    for matched, pattern in routes:
        if re.search(pattern, q):
            categories.update(matched)
    claims = [claim for claim in extract_evidence_claims(report) if claim.category in categories]
    # Explicit entity references may narrow results, never substitute another track/team.
    track = re.search(r"\b(?:track(?:_id)?|cau thu)\s*#?\s*(\d+)\b", q)
    team = re.search(r"\b(?:team|doi)\s*#?\s*([01])\b", q)
    if track:
        claims = [
            c for c in claims
            if str(c.metrics.get("track_id")) == track[1]
            or any(str(c.metrics.get(k)) == track[1] for k in ("from_track_id", "to_track_id"))
        ]
    if team:
        claims = [
            c for c in claims
            if c.category in ("possession", "data_quality")
            or c.metrics.get("method") == "voronoi"
            or str(c.metrics.get("team_id")) == team[1]
        ]
    if "voronoi" in q:
        claims = [c for c in claims if c.metrics.get("method") == "voronoi"]
    if re.search(r"speed|toc do|chay nhanh", q):
        claims = [c for c in claims if "max_speed_mps" in c.metrics]
    if re.search(r"sprint|tang toc", q):
        claims = [c for c in claims if "sprint_count" in c.metrics]
    for pattern, field in (
        (r"width|do rong|chieu rong", "median_width_m"),
        (r"length|chieu dai", "median_length_m"),
        (r"compact|gan ket", "median_compactness_m"),
    ):
        if re.search(pattern, q):
            claims = [c for c in claims if field in c.metrics]
    if re.search(r"turnover|mat bong", q) and not re.search(r"\bpass\b|passes|(?<!di )\bchuyen\b|chuyen bong", q):
        claims = [c for c in claims if c.metrics.get("event_type") == "TURNOVER"]
    elif re.search(r"\bpass\b|passes|(?<!di )\bchuyen\b|chuyen bong", q) and not re.search(r"turnover|mat bong", q):
        claims = [c for c in claims if c.metrics.get("event_type") == "PASS"]
    if not claims:
        reason = (
            "Chưa có đủ dữ liệu phù hợp trong đoạn video này để trả lời câu hỏi; hệ thống không tự suy đoán số liệu còn thiếu."
            if language == "vi"
            else "Insufficient matching evidence in the report; missing metrics are not inferred."
        )
        return AnalystAnswer(False, reason, [], reason)
    return AnalystAnswer(True, "\n".join(_render(c, language) for c in claims) + "\n\n" + _scope(language), claims, None)
