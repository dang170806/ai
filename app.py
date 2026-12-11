"""Streamlit dashboard for virtual sensing, forecasts, alerts and batch inference."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT.parent
sys.path.insert(0, str(ROOT))
from src.data_inspector import inspect_tree
from src.inference_pipeline import AquaculturePredictor
from src.preprocessing import read_csv, species_files
from src.recommendations import risk_text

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
.hero{padding:1.15rem 1.5rem;border-radius:20px;background:linear-gradient(110deg,#06364b,#087e8b);color:#fff;margin-bottom:1rem}
.hero h1{margin:0;color:#fff!important}.hero p{margin:.3rem 0 0;color:#d7edf0!important}
div[data-testid="stMetric"]{background:white;border:1px solid #dbe8ed;padding:14px 16px;border-radius:16px;box-shadow:0 5px 18px #17394b0c}
.small-note{color:#55707e;font-size:.9rem}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def predictor():
    return AquaculturePredictor(data_dir=DATA_DIR)

@st.cache_data
def metrics():
    path = ROOT / "models" / "metrics_report.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

def card_color(level: str) -> str:
    return {"An toàn":"#15803d","Cảnh báo":"#b77900","Nguy hiểm":"#c73535"}.get(level,"#49616c")

st.markdown('<div class="hero"><h1>🌊 AquaWatch AI</h1><p>Quan trắc thông minh · Hoàn tất dữ liệu · Dự báo và cảnh báo sớm</p></div>', unsafe_allow_html=True)
with st.sidebar:
    st.title("Bảng điều khiển")
    species_label = st.radio("Đối tượng nuôi", ["Cá giò (Cobia)", "Hàu (Oyster)"])
    species = "hau" if species_label.startswith("Hàu") else "cagio"
    mode = st.radio("Nguồn dữ liệu", ["Nhập sensor", "Mô phỏng luồng sensor"])
    st.caption(f"Nguồn CSV: `{DATA_DIR}`")

tabs = st.tabs(["Giám sát & nội suy", "Dự báo & cảnh báo", "Đánh giá mô hình", "Kiểm thử CSV"])

with tabs[0]:
    st.subheader("Trạng thái chất lượng nước")
    left, right = st.columns([1, 1.4])
    selected = None
    with left:
        if mode == "Nhập sensor":
            st.markdown("Nhập các thông số sensor hiện có. Các chỉ số còn thiếu được AI ước tính.")
            values = {
                "Nhiệt độ nước biển": st.number_input("Nhiệt độ (°C)", value=27.0, step=.1),
                "Độ mặn": st.number_input("Độ mặn (psu)", value=30.0, step=.1),
                "pH": st.number_input("pH", value=8.0, step=.01),
                "DO": st.number_input("Oxy hòa tan (mg/L)", value=6.0, step=.1),
                "Turbidity": st.number_input("Độ đục (NTU)", value=10.0, step=.1),
            }
            run = st.button("Phân tích mẫu", type="primary", use_container_width=True)
            if run:
                fault = []
                if values["pH"] > 14 or values["pH"] < 0: fault.append("pH ngoài khoảng vật lý")
                if values["DO"] < 0: fault.append("DO âm")
                if not -2 <= values["Nhiệt độ nước biển"] <= 50: fault.append("nhiệt độ ngoài khoảng vật lý")
                if not 0 <= values["Độ mặn"] <= 50: fault.append("độ mặn ngoài khoảng vật lý")
                if values["Turbidity"] < 0: fault.append("độ đục âm")
                if fault: st.error("Lỗi cảm biến: " + ", ".join(fault))
                else:
                    try: st.session_state["prediction"] = predictor().predict(values, species)
                    except FileNotFoundError as e: st.warning(str(e))
        else:
            try:
                _, test_path = species_files(DATA_DIR, species)
                df = read_csv(test_path)
                n = st.slider("Chọn mẫu trong tập test", 1, min(len(df), 10000), 1)
                selected = df.iloc[n-1].to_dict()
                st.dataframe(pd.DataFrame([selected]).T.rename(columns={0:"Giá trị mẫu"}), height=300)
                if st.button("Chạy bước thời gian tiếp theo (+6h)", type="primary", use_container_width=True):
                    previous = df.iloc[max(0,n-7):n-1].to_dict(orient="records")
                    st.session_state["prediction"] = predictor().predict(selected, species, previous)
            except Exception as e: st.error(f"Không đọc được tập test: {e}")
    result = st.session_state.get("prediction")
    with right:
        if result:
            risk = risk_text(result.get("risk_label", ""))
            st.markdown(f'<div style="padding:16px 20px;background:white;border-radius:16px;border-left:7px solid {card_color(risk)}"><b>Trạng thái</b><h2 style="color:{card_color(risk)};margin:.2rem 0">{risk}</h2><span>{result.get("risk_label", "")}</span></div>', unsafe_allow_html=True)
            m1,m2,m3=st.columns(3)
            m1.metric("Chỉ số quan sát",len(result.get("observed",{})))
            m2.metric("AI nội suy",len(result.get("imputed",{})))
            m3.metric("Dự báo",len(result.get("forecast",{})))
            actual=result.get("observed",{}); imputed=result.get("imputed",{})
            table=[{"Chỉ số":k,"Giá trị":v,"Nguồn":"Sensor"} for k,v in actual.items()]
            table += [{"Chỉ số":k,"Giá trị":v,"Sai số MAE (val)":predictor().stage1.get("mae_by_column",{}).get(k) if predictor().stage1 else None,"Nguồn":"AI nội suy"} for k,v in imputed.items()]
            if table: st.dataframe(pd.DataFrame(table), use_container_width=True, hide_index=True)
            if result.get("risk_probabilities"):
                st.plotly_chart(px.bar(x=list(result["risk_probabilities"].values()),y=list(result["risk_probabilities"].keys()),orientation="h",labels={"x":"Xác suất","y":"Nhãn"},title="Xác suất theo lớp rủi ro"),use_container_width=True)
        else:
            st.info("Nhập hoặc chọn mẫu sensor để xem kết quả nội suy, cảnh báo và giải thích.")

with tabs[1]:
    st.subheader("Dự báo chỉ số và nguyên nhân cảnh báo")
    result=st.session_state.get("prediction")
    if result and result.get("forecast"):
        rows=[{"Chỉ số":name,"Thời điểm":h,"Dự báo":v} for name,vals in result["forecast"].items() for h,v in vals.items()]
        fdf=pd.DataFrame(rows)
        st.plotly_chart(px.line(fdf,x="Thời điểm",y="Dự báo",color="Chỉ số",markers=True,title="Dự báo +6h, +12h, +24h"),use_container_width=True)
    else: st.info("Chạy một mẫu ở tab Giám sát để xem dự báo. Nếu không có lịch sử, mô hình dùng đầu vào hiện tại làm mốc khởi tạo.")
    if result and result.get("explanations"):
        st.markdown("#### Yếu tố lệch ngưỡng và khuyến nghị")
        exp=pd.DataFrame(result["explanations"])
        st.plotly_chart(px.bar(exp,x="impact",y="feature",orientation="h",title="Mức lệch tương đối theo ngưỡng tham khảo",labels={"impact":"Mức lệch","feature":"Chỉ số"}),use_container_width=True)
        for item in result["explanations"]: st.warning(f"**{item['feature']} = {item['value']:.3g}** — {item['recommendation']}")
    elif result: st.success("Không phát hiện thông số lệch khỏi các ngưỡng tham khảo đã cấu hình.")

with tabs[2]:
    st.subheader("Benchmark và dữ liệu huấn luyện")
    report=metrics()
    if not report: st.info("Chưa có metrics_report.json. Chạy `python train_all.py` để huấn luyện.")
    else:
        st.caption(f"Bộ dữ liệu: {report.get('training_size','—')} · {report.get('data_dir','')}")
        for key,title in [("stage1","Hoàn tất dữ liệu"),("forecast","Dự báo chuỗi thời gian"),("risk_cagio","Cảnh báo cá giò"),("risk_hau","Cảnh báo hàu")]:
            block=report.get(key)
            if not block: continue
            with st.expander(title,expanded=True):
                if key=="stage1":
                    st.json({"AI model":block.get("model"),"Mean baseline":block.get("baseline_mean"),"KNN baseline":block.get("baseline_knn"),"features":block.get("columns")})
                elif key=="forecast": st.json(block)
                else:
                    a,b,c=st.columns(3); a.metric("Accuracy",f"{block.get('accuracy',0):.3f}"); b.metric("Macro F1",f"{block.get('macro_f1',0):.3f}"); c.metric("Recall lớp rủi ro cao",f"{block.get('danger_recall',0):.3f}")
                    labels=block.get("classes",[]); matrix=block.get("confusion_matrix",[])
                    if matrix: st.plotly_chart(px.imshow(matrix,x=labels,y=labels,text_auto=True,color_continuous_scale="Blues",labels={"x":"Dự đoán","y":"Thực tế","color":"Số mẫu"},title="Confusion matrix"),use_container_width=True)

with tabs[3]:
    st.subheader("Phân tích hàng loạt")
    uploaded=st.file_uploader("Tải CSV chỉ chứa các cột sensor",type=["csv"])
    if uploaded:
        try:
            frame=pd.read_csv(uploaded)
            st.write(f"{len(frame):,} dòng · {len(frame.columns)} cột nhận diện")
            st.dataframe(frame.head(10),use_container_width=True)
            if st.button("Chạy batch inference",type="primary"):
                pred=predictor().predict_frame(frame,species)
                st.dataframe(pred.head(100),use_container_width=True)
                st.download_button("Tải CSV kết quả",pred.to_csv(index=False).encode("utf-8-sig"),"aquaculture_predictions.csv","text/csv")
        except Exception as e: st.error(f"Không đọc hoặc phân tích được CSV: {e}")
    with st.expander("Kiểm tra schema CSV nguồn"):
        if st.button("Quét tiêu đề cột thực tế"):
            try:
                schema=inspect_tree(DATA_DIR)
                st.write(f"Đã quét {len(schema['files'])} file; cột chung: {len(schema['common_columns'])}")
                for item in schema["files"]: st.markdown(f"**{item['file']}** — {item['column_count']} cột: {', '.join(item['columns'])}")
            except Exception as e: st.error(str(e))
