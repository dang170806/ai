-- Marine DSS database schema (SQLite; portable to PostgreSQL with minor type changes)
-- Datetimes are stored as ISO-8601 TEXT in UTC unless noted. JSON is stored as TEXT.
PRAGMA foreign_keys = ON;

-- ---------------------------------------------------------------- catalog
CREATE TABLE species (
    id            INTEGER PRIMARY KEY,
    code          TEXT NOT NULL UNIQUE,          -- 'oyster' | 'cobia'
    name_vi       TEXT NOT NULL,
    name_en       TEXT NOT NULL
);

-- Unified parameter catalog. source_type tells the pipeline where the value comes from.
CREATE TABLE parameters (
    id                INTEGER PRIMARY KEY,
    code              TEXT NOT NULL UNIQUE,      -- snake_case, used everywhere in code/API
    name_vi           TEXT NOT NULL,
    unit              TEXT,
    param_group       TEXT NOT NULL,             -- physical | chemical | nutrient | organic | microbial | heavy_metal
    source_type       TEXT NOT NULL CHECK (source_type IN ('sensor','estimated','lab_prior')),
    estimation_method TEXT NOT NULL,             -- sensor | ml_regression | physics_formula | station_prior | external_api
    notes             TEXT
);

-- Which parameters each species is judged on, and their expert rank (1 = most important).
CREATE TABLE criteria (
    id         INTEGER PRIMARY KEY,
    species_id INTEGER NOT NULL REFERENCES species(id),
    param_id   INTEGER NOT NULL REFERENCES parameters(id),
    rank       INTEGER NOT NULL,
    UNIQUE (species_id, param_id)
);

-- Threshold intervals. A parameter value is classified by checking
-- very_suitable first, then suitable, otherwise very_unsuitable.
-- NULL min_value = -infinity, NULL max_value = +infinity.
CREATE TABLE criteria_ranges (
    id            INTEGER PRIMARY KEY,
    criteria_id   INTEGER NOT NULL REFERENCES criteria(id) ON DELETE CASCADE,
    level         TEXT NOT NULL CHECK (level IN ('very_unsuitable','suitable','very_suitable')),
    weight        REAL NOT NULL,                 -- 0.0 / 0.75 / 1.0
    min_value     REAL,
    max_value     REAL,
    min_inclusive INTEGER NOT NULL DEFAULT 1,
    max_inclusive INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX idx_ranges_criteria ON criteria_ranges(criteria_id, level);

CREATE TABLE scoring_config (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    note  TEXT
);

-- ---------------------------------------------------------------- locations / devices
CREATE TABLE stations (
    id           INTEGER PRIMARY KEY,
    code         TEXT NOT NULL UNIQUE,
    name         TEXT NOT NULL,
    region       TEXT,
    station_type TEXT NOT NULL CHECK (station_type IN ('sensor','hk_monitoring','quarterly_lab')),
    latitude     REAL,
    longitude    REAL,
    source       TEXT,
    notes        TEXT
);

-- A sensor profile = the set of parameters a given sensor suite really measures.
-- Everything else in the species criteria must be completed by Module A.
-- Two real suites appear in the project deck, so the set is configurable, not hard-coded.
CREATE TABLE sensor_profiles (
    id          INTEGER PRIMARY KEY,
    code        TEXT NOT NULL UNIQUE,
    name_vi     TEXT NOT NULL,
    description TEXT
);
CREATE TABLE sensor_profile_params (
    profile_id INTEGER NOT NULL REFERENCES sensor_profiles(id) ON DELETE CASCADE,
    param_id   INTEGER NOT NULL REFERENCES parameters(id),
    PRIMARY KEY (profile_id, param_id)
);

CREATE TABLE devices (
    id           INTEGER PRIMARY KEY,
    serial       TEXT NOT NULL UNIQUE,
    station_id   INTEGER NOT NULL REFERENCES stations(id),
    profile_id   INTEGER REFERENCES sensor_profiles(id),
    status       TEXT NOT NULL DEFAULT 'active',
    installed_at TEXT
);

-- ---------------------------------------------------------------- live pipeline data
-- Raw sensor input: exactly the 5 variables the real sensors measure.
CREATE TABLE sensor_readings (
    id         INTEGER PRIMARY KEY,
    device_id  INTEGER NOT NULL REFERENCES devices(id),
    station_id INTEGER NOT NULL REFERENCES stations(id),
    ts         TEXT NOT NULL,
    cod        REAL,      -- mg/L
    nh4        REAL,      -- mg/L (total ammonium / ammonia nitrogen)
    ph         REAL,
    temp       REAL,      -- degC (water)
    tss        REAL,      -- mg/L
    -- optional columns for other sensor profiles (NULL when the suite does not measure them)
    do_mgl     REAL,      -- mg/L
    salinity   REAL,      -- per mille
    turbidity  REAL,      -- NTU
    qc_flags   TEXT,      -- comma list: out_of_range, saturated, flatline, spike, missing (set by QC step)
    is_simulated INTEGER NOT NULL DEFAULT 0,
    UNIQUE (device_id, ts)
);
CREATE INDEX idx_readings_station_ts ON sensor_readings(station_id, ts);

-- Output of Module A: one row per (reading, parameter) for the FULL criteria vector.
CREATE TABLE completed_values (
    id               INTEGER PRIMARY KEY,
    reading_id       INTEGER NOT NULL REFERENCES sensor_readings(id) ON DELETE CASCADE,
    param_id         INTEGER NOT NULL REFERENCES parameters(id),
    value            REAL NOT NULL,
    source_tag       TEXT NOT NULL CHECK (source_tag IN ('sensor','ai_estimated','physics','station_prior','lab_latest')),
    ci_low           REAL,
    ci_high          REAL,
    confidence       TEXT CHECK (confidence IN ('high','medium','low')),
    model_version_id INTEGER REFERENCES model_versions(id),
    UNIQUE (reading_id, param_id)
);

-- Output of Module B.
CREATE TABLE forecasts (
    id               INTEGER PRIMARY KEY,
    station_id       INTEGER NOT NULL REFERENCES stations(id),
    generated_at     TEXT NOT NULL,
    target_ts        TEXT NOT NULL,
    horizon_hours    INTEGER NOT NULL,
    param_id         INTEGER NOT NULL REFERENCES parameters(id),
    value            REAL NOT NULL,
    ci_low           REAL,
    ci_high          REAL,
    model_version_id INTEGER REFERENCES model_versions(id)
);
CREATE INDEX idx_forecasts_station ON forecasts(station_id, generated_at);

-- Output of Module C (current or forecast suitability, per species).
CREATE TABLE assessments (
    id               INTEGER PRIMARY KEY,
    station_id       INTEGER NOT NULL REFERENCES stations(id),
    species_id       INTEGER NOT NULL REFERENCES species(id),
    ts               TEXT NOT NULL,              -- time the assessment is ABOUT
    generated_at     TEXT NOT NULL,
    is_forecast      INTEGER NOT NULL DEFAULT 0,
    horizon_hours    INTEGER NOT NULL DEFAULT 0,
    rule_score       REAL,                       -- tier 1: expert weighted score 0..1
    rule_label       TEXT,
    ml_label         TEXT,                       -- tier 2: classifier label
    ml_probs_json    TEXT,
    final_label      TEXT NOT NULL CHECK (final_label IN ('very_unsuitable','suitable','very_suitable')),
    top_factors_json TEXT,                       -- SHAP / worst-criteria explanation
    model_version_id INTEGER REFERENCES model_versions(id)
);
CREATE INDEX idx_assess_station ON assessments(station_id, species_id, ts);

CREATE TABLE alerts (
    id               INTEGER PRIMARY KEY,
    assessment_id    INTEGER REFERENCES assessments(id),
    station_id       INTEGER NOT NULL REFERENCES stations(id),
    species_id       INTEGER NOT NULL REFERENCES species(id),
    created_at       TEXT NOT NULL,
    level            TEXT NOT NULL CHECK (level IN ('green','yellow','red')),
    trigger_param_id INTEGER REFERENCES parameters(id),
    message          TEXT NOT NULL,
    status           TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open','acknowledged','resolved')),
    acknowledged_at  TEXT
);
CREATE INDEX idx_alerts_open ON alerts(status, created_at);

CREATE TABLE model_versions (
    id            INTEGER PRIMARY KEY,
    module        TEXT NOT NULL CHECK (module IN ('A_imputation','B_forecast','C_classifier')),
    name          TEXT NOT NULL,
    version       TEXT NOT NULL,
    species_id    INTEGER REFERENCES species(id),
    trained_at    TEXT,
    metrics_json  TEXT,
    artifact_path TEXT,
    is_active     INTEGER NOT NULL DEFAULT 0
);

-- ---------------------------------------------------------------- historical reference data
-- Hong Kong EPD dataset (cleaned, one row per station/date/depth). Used for training,
-- priors and for replaying a "fake live sensor" in the demo. Column names normalised.
CREATE TABLE hk_observations (
    id                 INTEGER PRIMARY KEY,
    station_code       TEXT NOT NULL,
    zone               TEXT,
    obs_date           TEXT NOT NULL,
    depth              TEXT,
    unionised_ammonia  REAL,   -- mg/L (NH3)
    temperature        REAL,   -- degC
    suspended_solids   REAL,   -- mg/L
    secchi_depth_m     REAL,   -- metres
    salinity           REAL,   -- psu
    ph                 REAL,
    orthophosphate_p   REAL,   -- mg/L
    faecal_coliforms   REAL,   -- cfu/100mL
    dissolved_oxygen   REAL,   -- mg/L
    bod5               REAL,   -- mg/L
    sed_station        TEXT,
    zinc_mgkg          REAL,   -- SEDIMENT, mg/kg (not comparable to water mg/L criteria)
    cyanide_mgkg       REAL,
    mercury_mgkg       REAL,
    lead_mgkg          REAL,
    copper_mgkg        REAL,
    chromium_mgkg      REAL,
    cod_mgkg           REAL,   -- SEDIMENT, mg/kg
    cadmium_mgkg       REAL,
    arsenic_mgkg       REAL,
    final_score        REAL,
    evaluation_label   TEXT    -- 'Nuôi được' | 'Trung tính' | 'Không nuôi được'
);
CREATE INDEX idx_hk_station_date ON hk_observations(station_code, obs_date);

-- Per-station, per-month statistics of WATER parameters (HK). Used as 'station_prior'
-- fallback for parameters that cannot be inferred from the 5 sensor variables.
CREATE TABLE station_climatology (
    station_code TEXT NOT NULL,
    param_code   TEXT NOT NULL,
    month        INTEGER NOT NULL,
    median_value REAL,
    p10          REAL,
    p90          REAL,
    n            INTEGER,
    PRIMARY KEY (station_code, param_code, month)
);

-- ---------------------------------------------------------------- views
CREATE VIEW v_latest_reading AS
SELECT r.* FROM sensor_readings r
JOIN (SELECT station_id, MAX(ts) AS mts FROM sensor_readings GROUP BY station_id) m
  ON m.station_id = r.station_id AND m.mts = r.ts;

CREATE VIEW v_open_alerts AS
SELECT a.*, s.code AS station_code, sp.code AS species_code
FROM alerts a
JOIN stations s ON s.id = a.station_id
JOIN species sp ON sp.id = a.species_id
WHERE a.status = 'open';
