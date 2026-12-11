#!/usr/bin/env python3
"""Build marine_dss.db from schema.sql + seed data + HK-dataset-final.csv.

Usage:  python build_db.py <repo_root> <output_db>
Example: python build_db.py .. marine_dss.db
"""
import os
import sqlite3
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.dirname(HERE)
OUT = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(HERE, "marine_dss.db")

W = {"very_unsuitable": 0.0, "suitable": 0.75, "very_suitable": 1.0}

# ---------------------------------------------------------------- parameters
# (code, name_vi, unit, group, source_type, estimation_method, notes)
PARAMS = [
    # --- measured by the real sensors
    ("cod", "COD", "mg/L", "organic", "sensor", "sensor", None),
    ("nh4", "Amoni (NH4+)", "mg/L", "nutrient", "sensor", "sensor", "Sensor value; also the base for NH3"),
    ("ph", "pH", None, "chemical", "sensor", "sensor", None),
    ("temp_water", "Nhiệt độ nước biển", "°C", "physical", "sensor", "sensor", None),
    ("tss", "Tổng chất rắn lơ lửng (TSS)", "mg/L", "physical", "sensor", "sensor", None),
    # --- can be inferred from the 5 sensor values (ML / physics)
    ("do", "Oxy hòa tan (DO)", "mg/L", "chemical", "estimated", "ml_regression", "Highest-ranked criterion for both species"),
    ("salinity", "Độ mặn", "‰", "physical", "estimated", "ml_regression", None),
    ("transparency", "Độ trong", "cm", "physical", "estimated", "ml_regression", "HK Secchi depth is in metres: multiply by 100"),
    ("phosphate", "Phosphat (PO4 tính theo P)", "mg/L", "nutrient", "estimated", "ml_regression", None),
    ("bod5", "BOD5 (20°C)", "mg/L", "organic", "estimated", "ml_regression", None),
    ("nh3", "NH3 (amoniac tự do)", "mg/L", "nutrient", "estimated", "physics_formula",
     "Un-ionised fraction from total ammonia, pH, temperature, salinity (Emerson et al. 1975)"),
    ("air_temp", "Nhiệt độ không khí", "°C", "physical", "estimated", "external_api", "Fetch from a weather API by lat/lon"),
    ("turbidity", "Độ đục", "NTU", "physical", "estimated", "ml_regression",
     "Not a species criterion; predictor feature and column of the sensor feed (slide 20). Opposite direction to transparency (Secchi)"),
    # --- not inferable: use station prior / latest quarterly lab result
    ("alkalinity", "Độ kiềm", "mg/L", "chemical", "lab_prior", "station_prior", None),
    ("h2s", "H2S", "mg/L", "chemical", "lab_prior", "station_prior", None),
    ("coliform", "Coliform", "MPN/100mL", "microbial", "lab_prior", "station_prior", None),
    ("cn", "Xianua (CN-)", "mg/L", "chemical", "lab_prior", "station_prior", None),
    ("fluoride", "Florua (F-)", "mg/L", "chemical", "lab_prior", "station_prior", None),
    ("as", "Asen (As)", "mg/L", "heavy_metal", "lab_prior", "station_prior", None),
    ("cd", "Cadimi (Cd)", "mg/L", "heavy_metal", "lab_prior", "station_prior", None),
    ("pb", "Chì (Pb)", "mg/L", "heavy_metal", "lab_prior", "station_prior", None),
    ("cu", "Đồng (Cu)", "mg/L", "heavy_metal", "lab_prior", "station_prior", None),
    ("hg", "Thủy ngân (Hg)", "mg/L", "heavy_metal", "lab_prior", "station_prior", None),
    ("zn", "Kẽm (Zn)", "mg/L", "heavy_metal", "lab_prior", "station_prior", None),
    ("cr_total", "Tổng Crom", "mg/L", "heavy_metal", "lab_prior", "station_prior", None),
    ("cr6", "Crom VI (Cr6+)", "mg/L", "heavy_metal", "lab_prior", "station_prior", None),
    ("mn", "Mangan (Mn)", "mg/L", "heavy_metal", "lab_prior", "station_prior", None),
    ("fe", "Sắt (Fe)", "mg/L", "heavy_metal", "lab_prior", "station_prior", None),
    ("oil", "Tổng dầu mỡ khoáng", "mg/L", "organic", "lab_prior", "station_prior", None),
]

# ---------------------------------------------------------------- criteria thresholds
# Interval tuple: (min, max, min_inclusive, max_inclusive); None = unbounded.
# Source: slides 5 (oyster, 21 criteria) and 6 (cobia, 19 criteria) of the project deck.
# Level evaluation order in code: very_suitable -> suitable -> otherwise very_unsuitable.
def gt(x):          return (x, None, 0, 0)          # > x
def lt(x):          return (None, x, 0, 0)          # < x
def rng(a, b, li=1, hi=1): return (a, b, li, hi)    # [a,b] with flags

VU, S, VS = "very_unsuitable", "suitable", "very_suitable"

OYSTER = [  # (param, rank, {level: [intervals]})
    ("do", 1, {VU: [lt(3), gt(8)], S: [rng(3, 5, 1, 0), rng(7.5, 8, 0, 1)], VS: [rng(5, 7.5)]}),
    ("salinity", 2, {VU: [lt(10), gt(30)], S: [rng(10, 15, 1, 0), rng(25, 30, 0, 1)], VS: [rng(15, 25)]}),
    ("temp_water", 3, {VU: [lt(20), gt(30)], S: [rng(20, 22, 1, 0), rng(28, 30, 0, 1)], VS: [rng(22, 28)]}),
    ("ph", 4, {VU: [lt(6.8), gt(8.5)], S: [rng(6.8, 7.0, 1, 0), rng(8.0, 8.5, 0, 1)], VS: [rng(7.0, 8.0)]}),
    ("nh3", 5, {VU: [gt(0.1)], S: [rng(0.05, 0.1, 0, 1)], VS: [rng(0, 0.05)]}),
    ("h2s", 6, {VU: [gt(0.08)], S: [rng(0.05, 0.08, 0, 1)], VS: [rng(0, 0.05)]}),
    ("alkalinity", 7, {VU: [lt(60), gt(180)], S: [rng(60, 80, 1, 0), rng(150, 180, 0, 1)], VS: [rng(80, 150)]}),
    ("transparency", 8, {VU: [gt(50)], S: [rng(20, 50, 0, 1)], VS: [rng(0, 20)]}),
    ("tss", 9, {VU: [gt(50)], S: [rng(25, 50, 0, 1)], VS: [rng(0, 25)]}),
    ("coliform", 10, {VU: [gt(1000)], S: [rng(500, 1000, 0, 1)], VS: [rng(0, 500)]}),
    ("bod5", 11, {VU: [gt(50)], S: [rng(30, 50, 0, 1)], VS: [rng(0, 30)]}),
    ("cod", 12, {VU: [gt(150)], S: [rng(100, 150, 0, 1)], VS: [rng(0, 100)]}),
    ("cn", 13, {VU: [gt(0.01)], S: [rng(0.005, 0.01)], VS: [rng(0, 0.005, 1, 0)]}),
    ("air_temp", 14, {VU: [lt(18), gt(33)], S: [rng(18, 22, 1, 0), rng(30, 33, 0, 1)], VS: [rng(22, 30)]}),
    ("hg", 15, {VU: [gt(0.0005)], S: [rng(0.00025, 0.0005, 0, 1)], VS: [rng(0, 0.00025, 1, 0)]}),
    ("as", 16, {VU: [gt(0.02)], S: [rng(0.01, 0.02, 0, 1)], VS: [rng(0, 0.01)]}),
    ("cd", 17, {VU: [gt(0.005)], S: [rng(0.0025, 0.005, 0, 1)], VS: [rng(0, 0.0025, 1, 0)]}),
    ("pb", 18, {VU: [gt(0.05)], S: [rng(0.02, 0.05, 0, 1)], VS: [rng(0, 0.02)]}),
    ("cu", 19, {VU: [gt(0.02)], S: [rng(0.01, 0.02, 0, 1)], VS: [rng(0, 0.01, 1, 0)]}),
    ("zn", 20, {VU: [gt(0.10)], S: [rng(0.03, 0.10, 0, 1)], VS: [rng(0, 0.03)]}),
    ("cr_total", 21, {VU: [gt(0.1)], S: [rng(0.05, 0.1, 0, 1)], VS: [rng(0, 0.05, 1, 0)]}),
]

COBIA = [
    ("do", 1, {VU: [lt(4), gt(8)], S: [rng(4, 6), ], VS: [rng(6, 8, 0, 0)]}),
    ("temp_water", 2, {VU: [lt(20), gt(34)], S: [rng(20, 24, 1, 0), rng(30, 34, 0, 1)], VS: [rng(24, 30)]}),
    ("salinity", 3, {VU: [lt(22), gt(32)], S: [rng(22, 25, 1, 0), rng(30, 32, 0, 1)], VS: [rng(25, 30)]}),
    ("ph", 4, {VU: [lt(7.5), gt(8.6)], S: [rng(7.5, 7.8, 1, 0), rng(8.2, 8.6, 0, 1)], VS: [rng(7.8, 8.2)]}),
    ("nh4", 5, {VU: [gt(0.1)], S: [rng(0.05, 0.1)], VS: [rng(0, 0.05, 1, 0)]}),
    ("cn", 6, {VU: [gt(0.01)], S: [rng(0.005, 0.01)], VS: [rng(0, 0.005, 1, 0)]}),
    ("oil", 7, {VU: [gt(0.5)], S: [rng(0.2, 0.5)], VS: [rng(0, 0.2, 1, 0)]}),
    ("tss", 8, {VU: [gt(50)], S: [rng(20, 50)], VS: [rng(0, 20, 1, 0)]}),
    ("phosphate", 9, {VU: [gt(0.2)], S: [rng(0.1, 0.2)], VS: [rng(0, 0.1, 1, 0)]}),
    ("fe", 10, {VU: [gt(0.5)], S: [rng(0.25, 0.5)], VS: [rng(0, 0.25, 1, 0)]}),
    ("cr6", 11, {VU: [gt(0.02)], S: [rng(0.01, 0.02)], VS: [rng(0, 0.01, 1, 0)]}),
    ("as", 12, {VU: [gt(0.005)], S: [rng(0.002, 0.005)], VS: [rng(0, 0.002, 1, 0)]}),
    ("cd", 13, {VU: [gt(0.005)], S: [rng(0.001, 0.005)], VS: [rng(0, 0.001, 1, 0)]}),
    ("fluoride", 14, {VU: [gt(1.5)], S: [rng(1.0, 1.5, 0, 1)], VS: [rng(0, 1.0, 1, 0)]}),
    ("zn", 15, {VU: [gt(0.5)], S: [rng(0.3, 0.5)], VS: [rng(0, 0.3, 1, 0)]}),
    ("pb", 16, {VU: [gt(0.05)], S: [rng(0.02, 0.05)], VS: [rng(0, 0.02, 1, 0)]}),
    ("cu", 17, {VU: [gt(0.2)], S: [rng(0.1, 0.2)], VS: [rng(0, 0.1, 1, 0)]}),
    ("mn", 18, {VU: [gt(0.5)], S: [rng(0.25, 0.5)], VS: [rng(0, 0.25, 1, 0)]}),
    ("cr_total", 19, {VU: [gt(0.1)], S: [rng(0.05, 0.1)], VS: [rng(0, 0.05, 1, 0)]}),
]

# Demo sensor stations (coordinates from the slide-20 sample of the real sensor feed).
DEMO_STATIONS = [
    ("HY-01", "Hưng Yên – trạm 01", "Hưng Yên", 20.52197, 106.57617, "06M26042801"),
    ("HY-02", "Hưng Yên – trạm 02", "Hưng Yên", 20.6016, 106.6252, "06M26042802"),
    ("QN-03", "Quảng Ninh – trạm 03", "Quảng Ninh", 21.01006, 107.41614, "06M26042803"),
    ("HP-04", "Hải Phòng – trạm 04", "Hải Phòng", 20.73432, 107.05979, "06M26042804"),
]
# Four example readings visible on slide 20 (2026-09-21 14:53 local, UTC+7).
DEMO_READINGS = [
    ("06M26042802", "2026-09-21T07:53:51Z", 560.6, 78.49, 7.30, 33.7, 203.7),
    ("06M26042803", "2026-09-21T07:53:32Z", 34.9, 283.15, 8.08, 32.8, 3.3),
    ("06M26042804", "2026-09-21T07:53:31Z", 558.8, 4.98, 6.87, 32.2, 2.3),
    ("06M26042801", "2026-09-21T07:53:30Z", 177.1, 500.0, 7.22, 33.3, 24.8),
]

HK_RENAME = {
    "Station": "station_code", "Water Control Zone": "zone", "Dates": "obs_date", "Depth": "depth",
    "Unionised Ammonia (mg/L)": "unionised_ammonia", "Temperature (°C)": "temperature",
    "Suspended Solids (mg/L)": "suspended_solids", "Secchi Disc Depth (M)": "secchi_depth_m",
    "Salinity (psu)": "salinity", "pH": "ph", "Orthophosphate Phosphorus (mg/L)": "orthophosphate_p",
    "Faecal Coliforms (cfu/100mL)": "faecal_coliforms", "Dissolved Oxygen (mg/L)": "dissolved_oxygen",
    "5-day Biochemical Oxygen Demand (mg/L)": "bod5", "Sed_Station": "sed_station",
    "Zinc (mg/kg)": "zinc_mgkg", "Total Cyanide (mg/kg)": "cyanide_mgkg", "Mercury (mg/kg)": "mercury_mgkg",
    "Lead (mg/kg)": "lead_mgkg", "Copper (mg/kg)": "copper_mgkg", "Chromium (mg/kg)": "chromium_mgkg",
    "Chemical Oxygen Demand (mg/kg)": "cod_mgkg", "Cadmium (mg/kg)": "cadmium_mgkg",
    "Arsenic (mg/kg)": "arsenic_mgkg", "Final_Score": "final_score", "Evaluation_Label": "evaluation_label",
}
# HK column -> parameter code (WATER parameters only) for station_climatology
CLIM = {
    "temperature": "temp_water", "suspended_solids": "tss", "secchi_depth_m": "transparency",
    "salinity": "salinity", "ph": "ph", "orthophosphate_p": "phosphate", "faecal_coliforms": "coliform",
    "dissolved_oxygen": "do", "bod5": "bod5", "unionised_ammonia": "nh3",
}


def main():
    if os.path.exists(OUT):
        os.remove(OUT)
    con = sqlite3.connect(OUT)
    con.executescript(open(os.path.join(HERE, "schema.sql"), encoding="utf-8").read())
    cur = con.cursor()

    cur.executemany("INSERT INTO species(code,name_vi,name_en) VALUES (?,?,?)",
                    [("oyster", "Hàu", "Oyster"), ("cobia", "Cá giò", "Cobia")])
    cur.executemany(
        "INSERT INTO parameters(code,name_vi,unit,param_group,source_type,estimation_method,notes) VALUES (?,?,?,?,?,?,?)",
        PARAMS)
    pid = {r[1]: r[0] for r in cur.execute("SELECT id, code FROM parameters")}
    sid = {r[1]: r[0] for r in cur.execute("SELECT id, code FROM species")}

    for sp_code, table in (("oyster", OYSTER), ("cobia", COBIA)):
        for pcode, rank, levels in table:
            cur.execute("INSERT INTO criteria(species_id,param_id,rank) VALUES (?,?,?)",
                        (sid[sp_code], pid[pcode], rank))
            cid = cur.lastrowid
            for level, ivs in levels.items():
                for lo, hi, li, hinc in ivs:
                    # "0 - x" in the slides means "<= x": sensors/augmented data can be slightly negative
                    # (e.g. NH3 = -0.013). Verified: this reproduces score_overall of both datasets at 100%.
                    if lo == 0 and level == VS:
                        lo = None
                    cur.execute(
                        "INSERT INTO criteria_ranges(criteria_id,level,weight,min_value,max_value,min_inclusive,max_inclusive)"
                        " VALUES (?,?,?,?,?,?,?)", (cid, level, W[level], lo, hi, li, hinc))

    # scoring configuration (reverse-engineered from score_overall/label3 of the augmented datasets, 100% match)
    cur.executemany("INSERT INTO scoring_config(key,value,note) VALUES (?,?,?)", [
        ("rank_weight", "N - rank + 1", "N = number of criteria of the species (oyster 21, cobia 19)"),
        ("score_formula", "sum(rank_weight * level_weight) / sum(rank_weight)", "level_weight: 0 / 0.75 / 1 from criteria_ranges.weight"),
        ("cut_very_unsuitable_below", "0.60", "score < 0.60 -> very_unsuitable"),
        ("cut_very_suitable_above", "0.85", "0.60 <= score <= 0.85 -> suitable; score > 0.85 -> very_suitable"),
        ("override_red_top_rank", "5", "PROPOSAL (not from data): a criterion with rank <= 5 at very_unsuitable forces RED"),
        ("override_yellow_top_rank", "10", "PROPOSAL: a criterion with rank <= 10 at very_unsuitable forces at least YELLOW"),
    ])

    # sensor profiles (which parameters each real sensor suite measures)
    for code, name, desc, plist in [
        ("device_slide20", "Thiết bị IoT (slide 20)",
         "COD, NH4, pH, nhiệt độ, TSS - feed of the real devices, ~1 reading/minute", ["cod", "nh4", "ph", "temp_water", "tss"]),
        ("vandon_daily", "Trạm Vân Đồn theo ngày (slide 14)",
         "DO, pH, nhiệt độ, TSS - daily means 2021-2025, with gaps", ["do", "ph", "temp_water", "tss"]),
    ]:
        cur.execute("INSERT INTO sensor_profiles(code,name_vi,description) VALUES (?,?,?)", (code, name, desc))
        prof_id = cur.lastrowid
        cur.executemany("INSERT INTO sensor_profile_params VALUES (?,?)", [(prof_id, pid[p]) for p in plist])
    prof = {r[1]: r[0] for r in cur.execute("SELECT id, code FROM sensor_profiles")}

    # stations + devices + example readings
    for code, name, region, lat, lon, serial in DEMO_STATIONS:
        cur.execute("INSERT INTO stations(code,name,region,station_type,latitude,longitude,source) VALUES (?,?,?,?,?,?,?)",
                    (code, name, region, "sensor", lat, lon, "slide-20 sensor sample"))
        cur.execute("INSERT INTO devices(serial,station_id,profile_id,installed_at) VALUES (?,?,?,?)",
                    (serial, cur.lastrowid, prof["device_slide20"], None))
    # Van Don daily station (data NOT in repo yet; coordinates unknown -> NULL)
    cur.execute("INSERT INTO stations(code,name,region,station_type,source,notes) VALUES (?,?,?,?,?,?)",
                ("VD-DAILY", "Vân Đồn - trạm theo ngày", "Quảng Ninh", "sensor", "slide 14",
                 "Daily DO/pH/Temp/TSS 2021-2025; import the real file into sensor_readings with is_simulated=0"))
    cur.execute("INSERT INTO stations(code,name,region,station_type,source,notes) VALUES (?,?,?,?,?,?)",
                ("VD-QUARTERLY", "Vân Đồn - các trạm quan trắc theo quý", "Quảng Ninh", "quarterly_lab", "slide 15",
                 "Quarterly lab results 2021-2025 (stations NB1..); source of lab_latest values: cyanide, fluoride, oil, coliform, As, Hg, Pb, ..."))
    dev = {r[1]: (r[0], r[2]) for r in cur.execute("SELECT id, serial, station_id FROM devices")}
    for serial, ts, cod, nh4, ph, temp, tss in DEMO_READINGS:
        d_id, st_id = dev[serial]
        cur.execute("INSERT INTO sensor_readings(device_id,station_id,ts,cod,nh4,ph,temp,tss,is_simulated) VALUES (?,?,?,?,?,?,?,?,0)",
                    (d_id, st_id, ts, cod, nh4, ph, temp, tss))

    # HK historical
    hk = pd.read_csv(os.path.join(REPO, "HK-dataset-final.csv"), low_memory=False).rename(columns=HK_RENAME)
    hk["obs_date"] = pd.to_datetime(hk["obs_date"]).dt.strftime("%Y-%m-%d")
    hk = hk[list(HK_RENAME.values())]
    hk.to_sql("hk_observations", con, if_exists="append", index=False)

    zones = hk.groupby("station_code")["zone"].first()
    cur.executemany("INSERT INTO stations(code,name,region,station_type,source) VALUES (?,?,?,?,?)",
                    [(c, f"HK {c}", z, "hk_monitoring", "HK EPD") for c, z in zones.items()])

    # climatology (monthly median / p10 / p90 per HK station and water parameter)
    hk["month"] = pd.to_datetime(hk["obs_date"]).dt.month
    rows = []
    for col, pcode in CLIM.items():
        sub = hk[["station_code", "month", col]].copy()
        if col == "secchi_depth_m":
            sub[col] = sub[col] * 100.0  # m -> cm
        g = sub.groupby(["station_code", "month"])[col]
        agg = pd.DataFrame({"median": g.median(), "p10": g.quantile(0.1), "p90": g.quantile(0.9), "n": g.count()}).reset_index()
        for r in agg.itertuples(index=False):
            rows.append((r.station_code, pcode, int(r.month), float(r.median), float(r.p10), float(r.p90), int(r.n)))
    cur.executemany("INSERT INTO station_climatology VALUES (?,?,?,?,?,?,?)", rows)

    con.commit()
    con.execute("VACUUM")
    con.close()
    print("built", OUT, f"{os.path.getsize(OUT)/1e6:.1f} MB")


if __name__ == "__main__":
    main()
