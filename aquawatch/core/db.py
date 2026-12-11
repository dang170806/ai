"""Read-only access to the vetted marine DSS database and reference data."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def default_data_dir() -> Path:
    return Path(os.environ.get("AQUAWATCH_DATA", ROOT / "data")).expanduser().resolve()


class MarineDB:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else default_data_dir() / "vibe_pack" / "marine_dss.db"
        if not self.path.exists():
            raise FileNotFoundError(f"DSS database missing: {self.path}")

    def connect(self):
        con = sqlite3.connect(f"file:{self.path.as_posix()}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        return con

    def all(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self.connect() as con:
            return [dict(row) for row in con.execute(sql, params)]

    def species(self) -> list[dict[str, Any]]:
        return self.all("SELECT code,name_vi,name_en FROM species ORDER BY id")

    def parameters(self) -> dict[str, dict[str, Any]]:
        rows = self.all("SELECT * FROM parameters ORDER BY id")
        return {r["code"]: r for r in rows}

    def profile(self, code: str) -> dict[str, Any]:
        rows = self.all("""SELECT sp.id,sp.code,sp.name_vi,sp.description,p.code AS param_code,
                        p.name_vi AS param_name,p.unit FROM sensor_profiles sp
                        JOIN sensor_profile_params spp ON spp.profile_id=sp.id
                        JOIN parameters p ON p.id=spp.param_id WHERE sp.code=? ORDER BY p.id""", (code,))
        if not rows:
            raise ValueError(f"Unknown sensor profile: {code}")
        return {"id": rows[0]["id"], "code": code, "name_vi": rows[0]["name_vi"],
                "description": rows[0]["description"], "params": rows}

    def profile_codes(self) -> list[dict[str, Any]]:
        return self.all("SELECT code,name_vi,description FROM sensor_profiles ORDER BY id")

    def stations(self) -> list[dict[str, Any]]:
        return self.all("""SELECT s.code,s.name,s.region,s.station_type FROM stations s
                         WHERE s.station_type='hk_monitoring' ORDER BY s.code""")

    def criteria(self, species_code: str) -> list[dict[str, Any]]:
        rows = self.all("""SELECT c.id AS criterion_id,c.rank,p.code,p.name_vi,p.unit,p.param_group,
                        r.level,r.weight,r.min_value,r.max_value,r.min_inclusive,r.max_inclusive
                        FROM criteria c JOIN species s ON s.id=c.species_id
                        JOIN parameters p ON p.id=c.param_id
                        JOIN criteria_ranges r ON r.criteria_id=c.id
                        WHERE s.code=? ORDER BY c.rank,r.id""", (species_code,))
        grouped: dict[str, dict[str, Any]] = {}
        for row in rows:
            item = grouped.setdefault(row["code"], {k: row[k] for k in
                ("criterion_id", "rank", "code", "name_vi", "unit", "param_group")})
            item.setdefault("ranges", []).append({k: row[k] for k in
                ("level", "weight", "min_value", "max_value", "min_inclusive", "max_inclusive")})
        return list(grouped.values())

    def scoring_config(self) -> dict[str, str]:
        return {r["key"]: r["value"] for r in self.all("SELECT key,value FROM scoring_config")}

    def prior(self, station_code: str | None, month: int, param_code: str) -> dict[str, Any] | None:
        if not station_code:
            return None
        rows = self.all("""SELECT median_value,p10,p90,n FROM station_climatology
                        WHERE station_code=? AND param_code=? AND month=?""",
                        (station_code, param_code, month))
        if not rows or rows[0]["median_value"] is None:
            return None
        return {**rows[0], "source_tag": "station_prior", "confidence": "low"}

    def replay_rows(self, station_code: str, depth: str | None = None, limit: int = 5000) -> list[dict[str, Any]]:
        sql = """SELECT obs_date,depth,unionised_ammonia AS nh3,temperature AS temp_water,
                 suspended_solids AS tss,secchi_depth_m*100.0 AS transparency,
                 salinity,ph,orthophosphate_p AS phosphate,faecal_coliforms AS coliform,
                 dissolved_oxygen AS do,bod5 FROM hk_observations WHERE station_code=?"""
        args: list[Any] = [station_code]
        if depth:
            sql += " AND depth=?"
            args.append(depth)
        sql += " ORDER BY obs_date DESC,id DESC LIMIT ?"
        args.append(limit)
        return list(reversed(self.all(sql, tuple(args))))

    def replay_depths(self, station_code: str) -> list[str]:
        return [r["depth"] for r in self.all("""SELECT DISTINCT depth FROM hk_observations
                 WHERE station_code=? AND depth IS NOT NULL ORDER BY depth""", (station_code,))]

    def reading_history(self, station_code: str, depth: str, codes: list[str], before: str | None = None, limit: int = 180) -> list[dict[str, Any]]:
        rows = self.replay_rows(station_code, depth, limit=100000)
        if before:
            rows = [r for r in rows if r["obs_date"] < before]
        return [{"ts": r["obs_date"], **{c: r.get(c) for c in codes}} for r in rows[-limit:]]
