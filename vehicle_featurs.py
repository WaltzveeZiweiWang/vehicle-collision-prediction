import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Union

class VehicleFeatureEngineer:
    """
    Aggregate NYC Motor Vehicle Collisions - Vehicles data to collision-level features.

    Input: path to Vehicles CSV (e.g., Motor_Vehicle_Collisions_-_Vehicles_20251104.csv)
    Output: pandas DataFrame (one row per COLLISION_ID) with feature columns.
    """

    # Default coarse vehicle-type buckets (keyword rules; extend as needed)
    DEFAULT_TYPE_BUCKETS: Dict[str, List[str]] = {
        "passenger_vehicle": ["PASSENGER", "SEDAN", "HARDTOP", "COUPE", "HATCHBACK"],
        "suv": ["SUV"],
        "taxi": ["TAXI", "LIVERY"],
        "pickup_truck": ["PICK-UP", "PICKUP", "PICK UP"],
        "van": ["VAN", "MINIVAN"],
        "bus": ["BUS", "SCHOOL BUS", "COACH"],
        "motorcycle": ["MOTORCYCLE", "SCOOTER", "MOTORBIKE"],
        "bicycle": ["BICYCLE", "BIKE"],
        "truck": ["TRUCK", "TRACTOR", "BOX TRUCK", "DUMP", "FLATBED", "TOW"],
        "other_vehicle": ["AMBULANCE", "FIRE", "POLICE", "MOPED", "GOLF", "FORKLIFT"],
    }

    # Vehicle-age buckets in years (lo, hi), inclusive bounds
    DEFAULT_AGE_BUCKETS: Dict[str, Tuple[int, int]] = {
        "veh_age_new": (0, 5),      # ≤5 years
        "veh_age_mid": (6, 10),     # 6–10
        "veh_age_old": (11, 200),   # >10
    }

    def __init__(
        self,
        vehicle_type_buckets: Optional[Dict[str, List[str]]] = None,
        age_buckets: Optional[Dict[str, Tuple[int, int]]] = None,
        current_year: Optional[int] = None,
    ):
        self.vehicle_type_buckets = vehicle_type_buckets or self.DEFAULT_TYPE_BUCKETS
        self.age_buckets = age_buckets or self.DEFAULT_AGE_BUCKETS
        self.current_year = current_year or datetime.now().year

        # Columns to read from the Vehicles CSV
        self.usecols = [
            "COLLISION_ID",
            "VEHICLE_TYPE_CODE1",
            "STATE_REGISTRATION",
            "VEHICLE_YEAR",
            "DRIVER_SEX",
            "DRIVER_LICENSE_STATUS",
        ]

    # ------------- Public API -------------

    def transform(
        self,
        csv_path: Union[str, Path],
        chunksize: Optional[int] = None,
        save_to: Optional[Union[str, Path]] = None,
    ) -> pd.DataFrame:
        """
        Build collision-level feature DataFrame from a Vehicles CSV.

        Args:
            csv_path: path to Motor_Vehicle_Collisions_-_Vehicles_YYYYMMDD.csv
            chunksize: if set (e.g., 1_000_000), streams CSV in chunks to reduce memory
            save_to: if set, saves the final feature table to this CSV

        Returns:
            DataFrame with one row per COLLISION_ID and engineered features.
        """
        csv_path = Path(csv_path)
        frames = []

        reader = (
            pd.read_csv(csv_path, usecols=self.usecols, low_memory=False, chunksize=chunksize)
            if chunksize
            else [pd.read_csv(csv_path, usecols=self.usecols, low_memory=False)]
        )

        for i, df in enumerate(reader, start=1):
            feat = self._process_chunk(df)
            frames.append(feat)
            print(f"[VehicleFeatureEngineer] processed chunk {i} with {len(feat):,} rows.")

        features = pd.concat(frames, ignore_index=True)

        # If some COLLISION_IDs span chunks, re-aggregate:
        count_cols = ["num_vehicles_records"]
        prop_cols = [c for c in features.columns if c not in ["COLLISION_ID"] + count_cols]

        features_final = (
            features.groupby("COLLISION_ID")
                    .agg({**{c: "sum" for c in count_cols}, **{c: "mean" for c in prop_cols}})
                    .reset_index()
                    .fillna(0.0)
        )

        if save_to:
            save_to = Path(save_to)
            save_to.parent.mkdir(parents=True, exist_ok=True)
            features_final.to_csv(save_to, index=False)
            print(f"[VehicleFeatureEngineer] saved to {save_to} (rows: {len(features_final):,})")

        return features_final

    # ------------- Internal helpers -------------

    @staticmethod
    def _norm(series: pd.Series) -> pd.Series:
        return (
            series.astype("string")
                  .str.strip()
                  .str.upper()
                  .fillna("UNSPECIFIED")
                  .replace({"": "UNSPECIFIED"})
        )

    def _bucket_vehicle_type(self, s: pd.Series) -> pd.DataFrame:
        s = self._norm(s)
        out = pd.DataFrame(index=s.index)
        for bucket in self.vehicle_type_buckets:
            out[bucket] = 0

        # keyword OR-match per bucket
        for bucket, keywords in self.vehicle_type_buckets.items():
            mask = False
            for kw in keywords:
                mask = mask | s.str.contains(kw, na=False)
            out.loc[mask, bucket] = 1

        # Unknown bucket if nothing matched
        if "veh_unknown" not in out.columns:
            out["veh_unknown"] = 0
        none = out.sum(axis=1) == 0
        out.loc[none, "veh_unknown"] = 1

        return out

    @staticmethod
    def _to_props(df: pd.DataFrame, group: str) -> pd.DataFrame:
        return df.groupby(group).mean().reset_index()

    def _age_buckets_from_year(self, year_series: pd.Series) -> pd.DataFrame:
        y = pd.to_numeric(year_series, errors="coerce")
        age = (self.current_year - y).clip(lower=0)
        out = pd.DataFrame(index=year_series.index)

        for col, (lo, hi) in self.age_buckets.items():
            out[col] = ((age >= lo) & (age <= hi)).astype(int)

        out["veh_age_unknown"] = age.isna().astype(int)
        return out

    def _process_chunk(self, df: pd.DataFrame) -> pd.DataFrame:
        # Ensure valid COLLISION_ID
        df["COLLISION_ID"] = pd.to_numeric(df["COLLISION_ID"], errors="coerce")
        df = df.dropna(subset=["COLLISION_ID"]).copy()
        df["COLLISION_ID"] = df["COLLISION_ID"].astype("int64")

        # ---- Counts
        counts = (
            df.groupby("COLLISION_ID")
              .size()
              .rename("num_vehicles_records")
              .reset_index()
        )

        # ---- Vehicle type buckets (from VEHICLE_TYPE_CODE1; extend to *_CODE2.. if desired)
        vt = self._bucket_vehicle_type(df["VEHICLE_TYPE_CODE1"])
        vt["COLLISION_ID"] = df["COLLISION_ID"].values
        vt_grp = self._to_props(vt, "COLLISION_ID")

        # ---- State registration (NY / out-of-state / unknown)
        state = self._norm(df["STATE_REGISTRATION"])
        state_df = pd.DataFrame({
            "COLLISION_ID": df["COLLISION_ID"].values,
            "state_is_ny": (state == "NY").astype(int),
            "state_unknown": (state.isin(["UNSPECIFIED", "UNKNOWN"])).astype(int),
        })
        state_df["state_out_of_state"] = (
            (state_df["state_is_ny"] == 0) & (state_df["state_unknown"] == 0)
        ).astype(int)
        state_grp = self._to_props(state_df, "COLLISION_ID")

        # ---- Vehicle age buckets
        age_df = self._age_buckets_from_year(df["VEHICLE_YEAR"])
        age_df["COLLISION_ID"] = df["COLLISION_ID"].values
        age_grp = self._to_props(age_df, "COLLISION_ID")

        # ---- Driver sex distribution
        dsex = self._norm(df["DRIVER_SEX"])
        sex_df = pd.DataFrame({
            "COLLISION_ID": df["COLLISION_ID"].values,
            "driver_male": (dsex == "M").astype(int),
            "driver_female": (dsex == "F").astype(int),
            "driver_sex_unknown": (~dsex.isin(["M", "F"])).astype(int),
        })
        sex_grp = self._to_props(sex_df, "COLLISION_ID")

        # ---- Driver license status distribution
        dls = self._norm(df["DRIVER_LICENSE_STATUS"])
        lic_df = pd.DataFrame({
            "COLLISION_ID": df["COLLISION_ID"].values,
            "lic_licensed": (dls.str.contains("LICENSE", na=False)).astype(int),
            "lic_suspended": (dls.str.contains("SUSPEND", na=False)).astype(int),
            "lic_revoked": (dls.str.contains("REVOK", na=False)).astype(int),
            "lic_unlicensed": (dls.str.contains("UNLICEN", na=False)).astype(int),
            "lic_unknown": (dls.isin(["UNSPECIFIED", "UNKNOWN"])).astype(int),
        })
        lic_grp = self._to_props(lic_df, "COLLISION_ID")

        # ---- Merge per-chunk aggregates
        out = (
            counts
            .merge(vt_grp, on="COLLISION_ID", how="left")
            .merge(state_grp, on="COLLISION_ID", how="left")
            .merge(age_grp, on="COLLISION_ID", how="left")
            .merge(sex_grp, on="COLLISION_ID", how="left")
            .merge(lic_grp, on="COLLISION_ID", how="left")
            .fillna(0.0)
        )
        return out
