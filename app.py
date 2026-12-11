"""AquaWatch AI: transparent, rule-first marine decision support dashboard."""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from aquawatch.core.assess import assess_one
from aquawatch.core.columns import column_map, resolve_column
from aquawatch.core.db import MarineDB, default_data_dir
from aquawatch.core.forecast import forecast_next
from aquawatch.core.rules import level_for

DATA_DIR = default_data_dir()
st.set_page_config(page_title="AquaWatch AI", page_icon="🌊", layout="wide")
st.markdown("""
<style>
.stApp{background:linear-gradient(135deg,#f3f8fb 0%,#eef5f7 55%,#f7f9fc 100%)}
[data-testid="stAppViewContainer"],.stApp [data-testid="stMarkdownContainer"],.stApp [data-testid="stWidgetLabel"],.stApp [data-testid="stCaptionContainer"],.stApp label{color:#183447!important}
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp h5,.stApp h6{color:#12354a!important}
.stApp p,.stApp li,.stApp small{color:#29485b}
.stTabs [data-baseweb="tab"]{color:#355469!important;opacity:1!important}
.stTabs [data-baseweb="tab"][aria-selected="true"]{color:#087e8b!important;font-weight:700}
[data-testid="stSidebar"]{background:#092b3d;color:#f8fbff!important}
[data-testid="stSidebar"] *{color:#f8fbff!important}
.hero{padding:1.05rem 1.4rem;border-radius:18px;background:linear-gradient(110deg,#06364b,#087e8b);color:#fff;margin-bottom:1rem}
.hero h1{margin:0;color:#fff!important}.hero p{margin:.3rem 0 0;color:#d7edf0!important}
.level-card{padding:14px 18px;background:white;border-radius:14px;border-left:7px solid #78909c;margin:4px 0 12px}
div[data-testid="stMetric"]{background:white;border:1px solid #dbe8ed;padding:14px 16px;border-radius:16px;box-shadow:0 5px 18px #17394b0c}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_db() -> MarineDB:
    return MarineDB()


@st.cache_data
def get_eval_report() -> dict[str, Any]:
    path = ROOT / "reports" / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _species_codes(choice: str) -> list[str]:
    return ["oyster", "cobia"] if choice == "Cả hai" else ["cobia" if choice.startswith("Cá") else "oyster"]


def _unit_label(parameter: dict[str, Any]) -> str:
    return f"{parameter['name_vi']} ({parameter['unit']})" if parameter.get("unit") else parameter["name_vi"]


def _defaults(code: str) -> float:
    return {"cod": 40.0, "nh4": .03, "ph": 8.0, "temp_water": 27.0,
            "tss": 20.0, "do": 6.0}.get(code, 0.0)


def _run_assessment(observed: dict[str, float], species_codes: list[str], profile: str,
                    station: str, history: list[dict[str, Any]] | None = None,
                    when: datetime | None = None, simulated: bool = False) -> list[dict[str, Any]]:
    db = get_db()
    qc_history = history[:-1] if history else None  # the current replay row is not its own prior
    results = [assess_one(db, s, profile, observed, station, when, qc_history) for s in species_codes]
    for result in results:
        result["is_simulated"] = simulated
    st.session_state["assessments"] = results
    st.session_state["history"] = history or []
    st.session_state["observed_now"] = observed
    st.session_state["active_profile"] = profile
    st.session_state["active_species"] = species_codes
    return results


def _level_label(level: str) -> str:
    return {"green": "AN TOÀN", "yellow": "CẢNH BÁO", "red": "NGUY HIỂM", "gray": "CHƯA ĐỦ DỮ LIỆU"}.get(level, level)


def _level_color(level: str) -> str:
    return {"green": "#16834a", "yellow": "#a86b00", "red": "#c33333", "gray": "#526979"}.get(level, "#526979")


def _threshold_text(ranges: list[dict[str, Any]]) -> str:
    names = {"very_suitable": "Rất phù hợp", "suitable": "Phù hợp", "very_unsuitable": "Không phù hợp"}
    chunks = []
    for row in ranges:
        lo, hi = row["min_value"], row["max_value"]
        if lo is None:
            interval = f"≤ {hi}" if row["max_inclusive"] else f"< {hi}"
        elif hi is None:
            interval = f"≥ {lo}" if row["min_inclusive"] else f"> {lo}"
        else:
            left = "[" if row["min_inclusive"] else "("
            right = "]" if row["max_inclusive"] else ")"
            interval = f"{left}{lo}, {hi}{right}"
        chunks.append(f"{names[row['level']]}: {interval}")
    return " · ".join(chunks)


st.markdown('<div class="hero"><h1>🌊 AquaWatch AI</h1><p>Đánh giá theo tiêu chí · Hoàn thiện có nguồn · Cảnh báo minh bạch</p></div>', unsafe_allow_html=True)
try:
    db = get_db()
    species_options = {r["code"]: r["name_vi"] for r in db.species()}
    profile_rows = db.profile_codes()
    profile_names = {r["code"]: r["name_vi"] for r in profile_rows}
    stations = db.stations()
except Exception as exc:
    st.error(f"Không mở được dữ liệu DSS: {exc}")
    st.stop()

with st.sidebar:
    st.title("Thiết lập phiên")
    species_choice = st.radio("Đối tượng nuôi", ["Cá giò", "Hàu", "Cả hai"], horizontal=False)
    profile_code = st.selectbox("Bộ cảm biến", list(profile_names), format_func=lambda c: profile_names[c])
    source_mode = st.radio("Nguồn dữ liệu", ["Nhập sensor", "Phát lại HK thật"])
    station_labels = [f"{s['code']} — {s['name']}" for s in stations]
    station_by_label = dict(zip(station_labels, [s["code"] for s in stations]))
    station_label = st.selectbox("Trạm / nguồn tiên nghiệm", station_labels) if station_labels else None
    station_code = station_by_label.get(station_label) if station_label else None
    st.caption(f"Dữ liệu: `{DATA_DIR}`")

species_codes = _species_codes(species_choice)
profile = db.profile(profile_code)
profile_params = profile["params"]
tabs = st.tabs(["Giám sát", "Dự báo", "Dữ liệu", "Đánh giá", "Hàng loạt CSV"])

with tabs[0]:
    left, right = st.columns([1, 1.6])
    observed: dict[str, float] = {}
    current_history: list[dict[str, Any]] = []
    current_time = datetime.now()
    simulated = False
    with left:
        if source_mode == "Nhập sensor":
            st.subheader("Nhập số đo hiện tại")
            with st.form("sensor_input"):
                for parameter in profile_params:
                    code = parameter["param_code"]
                    has_value = st.checkbox(f"Có số đo: {_unit_label(parameter)}", value=True, key=f"present_{code}")
                    if has_value:
                        observed[code] = st.number_input(_unit_label(parameter), value=_defaults(code), step=.1,
                                                         key=f"value_{code}")
                submitted = st.form_submit_button("Đánh giá môi trường", type="primary", use_container_width=True)
            if submitted:
                _run_assessment(observed, species_codes, profile_code, station_code or "", None, current_time)
        else:
            # HK playback is water-only and depth-specific. Sensor profile is still read from DB.
            replay_profile = "vandon_daily"
            if profile_code != replay_profile:
                st.info("Phát lại HK dùng profile tương thích `vandon_daily` (DO, pH, nhiệt độ, TSS).")
            if not station_code:
                st.warning("Chọn trạm HK ở thanh bên.")
            else:
                depths = db.replay_depths(station_code)
                depth = st.selectbox("Tầng nước", depths) if depths else None
                rows = db.replay_rows(station_code, depth, limit=5000) if depth else []
                if rows:
                    index = st.slider("Bản ghi lịch sử (đã sắp theo ngày)", 1, len(rows), len(rows)) - 1
                    selected = rows[index]
                    current_time = datetime.fromisoformat(selected["obs_date"])
                    observed = {p["param_code"]: float(selected[p["param_code"]])
                                for p in db.profile(replay_profile)["params"]
                                if selected.get(p["param_code"]) is not None}
                    st.caption(f"{station_code} · {depth} · {selected['obs_date']} · nguồn HK EPD")
                    st.dataframe(pd.DataFrame([{"Sensor": db.parameters()[k]["name_vi"], "Giá trị": v,
                                                "Đơn vị": db.parameters()[k]["unit"]}
                                               for k,v in observed.items()]), use_container_width=True, hide_index=True)
                    recent = rows[:index+1]
                    current_history = [{"ts": r["obs_date"], **{p["param_code"]: r.get(p["param_code"])
                                      for p in db.profile(replay_profile)["params"]}} for r in recent]
                    incident = st.selectbox("Tiêm sự cố demo (được đánh dấu mô phỏng)",
                        ["Không", "Giảm DO xuống 2 mg/L", "Tăng TSS lên 80 mg/L"])
                    if st.button("Đánh giá bản ghi HK", type="primary", use_container_width=True):
                        if incident.startswith("Giảm DO"):
                            observed["do"] = 2.0
                            simulated = True
                        elif incident.startswith("Tăng TSS"):
                            observed["tss"] = 80.0
                            simulated = True
                        _run_assessment(observed, species_codes, replay_profile, station_code,
                                        current_history, current_time, simulated)
                else:
                    st.info("Không có bản ghi HK cho trạm/tầng đã chọn.")
    current_results = st.session_state.get("assessments", [])
    with right:
        if current_results:
            if any(r.get("sensor_fault") for r in current_results):
                for result in current_results:
                    if result.get("sensor_fault"):
                        st.error(f"Lỗi cảm biến; đã dừng suy luận: {result['rejected_values']}")
            for result in current_results:
                level = result["final_level"]
                label = species_options.get(result["species"], result["species"])
                sim = " · MÔ PHỎNG" if result.get("is_simulated") else ""
                st.markdown(f'<div class="level-card" style="border-left-color:{_level_color(level)}"><b>{label}{sim}</b><h2 style="margin:.25rem 0;color:{_level_color(level)}!important">{_level_label(level)}</h2><span>Điểm luật: {result.get("rule_score") if result.get("rule_score") is not None else "—"} · Độ phủ: {result.get("coverage",0):.0%}</span></div>', unsafe_allow_html=True)
                if result.get("sensor_fault"):
                    continue
                if result["coverage_warning"]:
                    st.warning("Đánh giá dựa trên dữ liệu không đầy đủ; các tiêu chí chưa có không được điền median.")
                values = result["values"]
                criteria = {c["code"]: c for c in db.criteria(result["species"])}
                table = []
                source_counts = {"sensor":0,"ai_estimated":0,"physics":0,"station_prior":0,"lab_latest":0,"missing":0}
                for code, value in values.items():
                    criterion = criteria[code]
                    source = value["source_tag"]
                    source_counts[source] = source_counts.get(source, 0) + 1
                    if value["value"] is None:
                        level_text, shown = "Chưa có", "—"
                    else:
                        level_code, _ = level_for(float(value["value"]), criterion["ranges"])
                        level_text = {"very_suitable":"Rất phù hợp","suitable":"Phù hợp","very_unsuitable":"Rất không phù hợp"}[level_code]
                        shown = value["value"]
                    table.append({"Thông số": criterion["name_vi"], "Giá trị": shown,
                                  "Đơn vị": criterion["unit"] or "—", "Mức": level_text,
                                  "Nguồn": source, "Độ tin cậy": value.get("confidence") or "—",
                                  "Ngưỡng DB": _threshold_text(criterion["ranges"]), "Khoảng p10–p90":
                                      f"{value.get('ci_low'):.3g}–{value.get('ci_high'):.3g}" if value.get("ci_low") is not None and value.get("ci_high") is not None else "—"})
                st.caption("Nguồn: " + " · ".join(f"{k}: {v}" for k,v in source_counts.items()))
                st.dataframe(pd.DataFrame(table), use_container_width=True, hide_index=True)
                if result["top_factors"]:
                    st.markdown("**Yếu tố làm giảm mức phù hợp**")
                    for item in result["top_factors"]:
                        st.warning(f"{item['name_vi']}: {item['value']:.4g} {item.get('unit') or ''} · {item['level']} · nguồn {item.get('source_tag')} — {item['recommendation']}")
                if result.get("overrides_applied"):
                    st.error(f"Quy tắc ghi đè: {result['overrides_applied']}")
                st.caption("Tầng ML phụ chưa được dùng làm nhãn quyết định; nhãn chính dựa trên tiêu chí chuyên gia đã số hóa trong DB.")
        else:
            st.info("Nhập số sensor hoặc phát lại một bản ghi HK để đánh giá. Mỗi chỉ số sẽ kèm nguồn dữ liệu.")

with tabs[1]:
    st.subheader("Dự báo theo chuỗi quan sát thực")
    history = st.session_state.get("history", [])
    active_profile = st.session_state.get("active_profile")
    if history and active_profile:
        profile_codes = [p["param_code"] for p in db.profile(active_profile)["params"]]
        result = forecast_next(history, profile_codes)
        st.info(f"Horizon: **{result['horizon_label']}**. HK/EEA là dữ liệu thưa; không gán nhãn giờ/ngày cho các mẫu này.")
        if result["status"] == "unavailable":
            st.warning(result["reason"])
        else:
            gap = result.get("median_gap_seconds")
            if gap:
                st.caption(f"Khoảng giữa các bản ghi liên tiếp trong chuỗi đã chọn: median {gap/86400:.1f} ngày. Dải hiển thị là p10–p90 lịch sử, chưa phải khoảng dự báo đã hiệu chuẩn.")
            forecast_table = []
            params = db.parameters()
            for row in result["variables"]:
                forecast_table.append({"Thông số": params[row["code"]]["name_vi"],
                    "Dự báo persistence": row["value"], "Đơn vị": params[row["code"]]["unit"] or "—",
                    "p10 lịch sử": row["ci_low"], "p90 lịch sử": row["ci_high"], "Mô hình": row["method"]})
            st.dataframe(pd.DataFrame(forecast_table), use_container_width=True, hide_index=True)
            chart = pd.DataFrame([{"Thông số": db.parameters()[r["code"]]["name_vi"], "Giá trị": r["value"]}
                                  for r in result["variables"]])
            st.plotly_chart(px.bar(chart, x="Thông số", y="Giá trị", title="Giá trị persistence cho mẫu kế tiếp"), use_container_width=True)
            st.caption(result["reason"])
    else:
        st.info("Chưa có lịch sử chuỗi. Dự báo giờ/ngày cần feed IoT liên tục hoặc `data/vandon_daily.csv`; các file Vân Đồn chưa có trong gói hiện tại.")

with tabs[2]:
    st.subheader("Nguồn và độ phủ dữ liệu")
    results = st.session_state.get("assessments", [])
    if results:
        counts = []
        for result in results:
            for source in ("sensor","ai_estimated","physics","station_prior","lab_latest","missing"):
                counts.append({"Loài": species_options.get(result["species"], result["species"]),
                               "Nguồn": source, "Số tiêu chí": sum(v["source_tag"] == source for v in result.get("values",{}).values())})
        st.plotly_chart(px.bar(pd.DataFrame(counts), x="Nguồn", y="Số tiêu chí", color="Loài", barmode="group", title="Số tiêu chí theo nguồn dữ liệu"), use_container_width=True)
        st.caption("`station_prior` lấy từ climatology HK theo trạm và tháng. Các kim loại/COD trầm tích không được dùng làm giá trị nước.")
    else:
        st.info("Chạy đánh giá trước để xem độ phủ và nguồn từng tiêu chí.")
    report = get_eval_report()
    if report:
        st.markdown("**Hiệu năng hoàn thiện đã kiểm chứng**")
        st.caption(report.get("completion_note", ""))
        st.dataframe(pd.DataFrame.from_dict(report.get("completion_by_parameter", {}), orient="index"), use_container_width=True)

with tabs[3]:
    st.subheader("Đánh giá bằng báo cáo tái lập")
    report = get_eval_report()
    if not report:
        st.info("Chưa có báo cáo. Chạy `python train_all.py` để dựng `reports/metrics.json`.")
    else:
        st.markdown("**Tái tạo luật trên tập test augment (chỉ xác nhận code khớp bộ sinh nhãn)**")
        st.dataframe(pd.DataFrame.from_dict(report.get("rule_reconstruction", {}), orient="index"), use_container_width=True)
        st.markdown("**Đối chiếu độc lập trên HK Evaluation_Label**")
        st.dataframe(pd.DataFrame.from_dict(report.get("hk_independent_check", {}), orient="index"), use_container_width=True)
        st.markdown("**Baseline chuỗi thời gian HK**")
        temporal = report.get("forecast_baseline", {})
        st.json(temporal)
        st.caption("Điểm augment gần 100% chỉ chứng minh tái tạo luật; HK có nhãn khác nguồn và độ phủ được báo riêng.")

with tabs[4]:
    st.subheader("Đánh giá CSV hàng loạt")
    uploaded = st.file_uploader("CSV sensor — tên cột được ánh xạ chính xác qua config/columns.yaml", type=["csv"])
    if uploaded:
        try:
            frame = pd.read_csv(uploaded)
            mapping = column_map()
            allowed = {p["param_code"] for p in profile_params}
            records = []
            for _, row in frame.iterrows():
                observed_row = {}
                for header, raw in row.items():
                    code = resolve_column(str(header), mapping)
                    if code in allowed and pd.notna(raw):
                        observed_row[code] = float(raw)
                per_species = [assess_one(db, code, profile_code, observed_row, station_code or "") for code in species_codes]
                record: dict[str, Any] = {"profile": profile_code, "station": station_code}
                for assessment in per_species:
                    prefix = assessment["species"]
                    record[f"{prefix}_level"] = assessment["final_level"]
                    record[f"{prefix}_score"] = assessment["rule_score"]
                    record[f"{prefix}_coverage"] = assessment["coverage"]
                    record[f"{prefix}_sensor_fault"] = assessment.get("sensor_fault", False)
                    record[f"{prefix}_qc_flags"] = json.dumps(assessment["qc_flags"], ensure_ascii=False)
                    for param, item in assessment["values"].items():
                        record[f"{prefix}_{param}"] = item["value"]
                        record[f"{prefix}_{param}_source"] = item["source_tag"]
                records.append(record)
            output = pd.concat([frame.reset_index(drop=True), pd.DataFrame(records)], axis=1)
            st.write(f"{len(frame):,} dòng · profile {profile_code} · loài: {', '.join(species_codes)}")
            st.dataframe(output.head(100), use_container_width=True)
            st.download_button("Tải CSV kết quả", output.to_csv(index=False).encode("utf-8-sig"),
                               "aquawatch_assessments.csv", "text/csv")
        except Exception as exc:
            st.error(f"Không thể xử lý CSV: {exc}")
