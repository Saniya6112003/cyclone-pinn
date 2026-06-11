// Static cyclone data — used as fallback when backend is unavailable

const CYCLONE_META = {
  AMPHAN: {
    name: "Amphan", year: 2020,
    intensity: "Super Cyclonic Storm", intensity_badge: "super",
    peak_wind_kmh: 259, max_wind_ms: 72,
    true_lat: 20.15, true_lon: 87.50,
    pred_lat: 20.40, pred_lon: 87.75,
    eye_error_km: 38.1, pct_pde_violation: 2.8, wind_rmse_ms: 3.4,
  },
  FANI: {
    name: "Fani", year: 2019,
    intensity: "Extremely Severe", intensity_badge: "extreme",
    peak_wind_kmh: 250, max_wind_ms: 69,
    true_lat: 19.50, true_lon: 86.10,
    pred_lat: 19.72, pred_lon: 86.34,
    eye_error_km: 35.0, pct_pde_violation: 3.1, wind_rmse_ms: 2.9,
  },
  NIVAR: {
    name: "Nivar", year: 2020,
    intensity: "Very Severe", intensity_badge: "severe",
    peak_wind_kmh: 120, max_wind_ms: 33,
    true_lat: 11.70, true_lon: 80.20,
    pred_lat: 11.94, pred_lon: 80.44,
    eye_error_km: 37.3, pct_pde_violation: 3.7, wind_rmse_ms: 3.1,
  },
  PHAILIN: {
    name: "Phailin", year: 2013,
    intensity: "Very Severe", intensity_badge: "severe",
    peak_wind_kmh: 220, max_wind_ms: 61,
    true_lat: 19.10, true_lon: 85.90,
    pred_lat: 19.38, pred_lon: 86.18,
    eye_error_km: 42.8, pct_pde_violation: 3.3, wind_rmse_ms: 3.8,
  },
  GAJA: {
    name: "Gaja", year: 2018,
    intensity: "Severe", intensity_badge: "moderate",
    peak_wind_kmh: 120, max_wind_ms: 33,
    true_lat: 10.80, true_lon: 79.80,
    pred_lat: 11.20, pred_lon: 80.07,
    eye_error_km: 53.3, pct_pde_violation: 4.2, wind_rmse_ms: 4.1,
  },
};

const CYCLONE_ORDER = ["AMPHAN", "FANI", "NIVAR", "PHAILIN", "GAJA"];

function avgEyeError() {
  const vals = CYCLONE_ORDER.map(k => CYCLONE_META[k].eye_error_km);
  return (vals.reduce((a, b) => a + b, 0) / vals.length).toFixed(1);
}

function avgPdeViolation() {
  const vals = CYCLONE_ORDER.map(k => CYCLONE_META[k].pct_pde_violation);
  return (vals.reduce((a, b) => a + b, 0) / vals.length).toFixed(1);
}

// ── Physics ───────────────────────────────────────────────────────────────────

function rankineWind(lat, lon, eyeLat, eyeLon, vmax, rmaxKm = 50) {
  const KPL = 111.0;
  const KPLon = 111.0 * Math.cos(eyeLat * Math.PI / 180);
  const dxKm = (lon - eyeLon) * KPLon;
  const dyKm = (lat - eyeLat) * KPL;
  const rKm = Math.max(Math.sqrt(dxKm * dxKm + dyKm * dyKm), 0.5);
  const vTan = rKm <= rmaxKm ? vmax * rKm / rmaxKm : vmax * rmaxKm / rKm;
  const theta = Math.atan2(dyKm, dxKm);
  return {
    u: -vTan * Math.sin(theta),
    v: vTan * Math.cos(theta),
    speed: vTan,
    r: rKm,
  };
}

// ── Synthetic observations ─────────────────────────────────────────────────

function generateObservations(cycloneName, nObs = 20) {
  const meta = CYCLONE_META[cycloneName];
  if (!meta) return [];
  const { true_lat, true_lon, max_wind_ms } = meta;
  const halfLat = 500 / 2 / 111.0;
  const halfLon = 500 / 2 / (111.0 * Math.cos(true_lat * Math.PI / 180));
  const seed = cycloneName.split("").reduce((a, c) => a + c.charCodeAt(0), 0);
  const rng = i => Math.abs(Math.sin((seed * 7 + i * 1.618 + 0.37) * 13.1));

  return Array.from({ length: nObs }, (_, i) => {
    const lat = true_lat + (rng(i * 2) * 2 - 1) * halfLat;
    const lon = true_lon + (rng(i * 2 + 1) * 2 - 1) * halfLon;
    const w = rankineWind(lat, lon, true_lat, true_lon, max_wind_ms);
    const noiseU = (rng(i * 5 + 100) - 0.5) * 4;
    const noiseV = (rng(i * 5 + 101) - 0.5) * 4;
    return {
      lat, lon,
      u: w.u + noiseU,
      v: w.v + noiseV,
      speed: Math.sqrt((w.u + noiseU) ** 2 + (w.v + noiseV) ** 2),
    };
  });
}

function generateWindGrid(cycloneName, gridSize = 20) {
  const meta = CYCLONE_META[cycloneName];
  if (!meta) return [];
  const { true_lat, true_lon, max_wind_ms } = meta;
  const halfLat = 500 / 2 / 111.0;
  const halfLon = 500 / 2 / (111.0 * Math.cos(true_lat * Math.PI / 180));

  const pts = [];
  for (let i = 0; i < gridSize; i++) {
    for (let j = 0; j < gridSize; j++) {
      const lat = true_lat - halfLat + (i / (gridSize - 1)) * 2 * halfLat;
      const lon = true_lon - halfLon + (j / (gridSize - 1)) * 2 * halfLon;
      const w = rankineWind(lat, lon, true_lat, true_lon, max_wind_ms);
      pts.push({ lat, lon, ...w });
    }
  }
  return pts;
}

// ── Loss history generator ─────────────────────────────────────────────────

function generateLossHistory(cycloneName) {
  const seed = cycloneName.split("").reduce((a, c) => a + c.charCodeAt(0), 0);
  const rng = i => Math.abs(Math.sin(seed * 0.31 + i * 0.97 + 1.23));

  const ADAM_STEPS = 30;
  const LBFGS_STEPS = 5;
  const steps = [], lPde = [], lData = [], lBnd = [];

  for (let i = 0; i <= ADAM_STEPS; i++) {
    const t = i / ADAM_STEPS;
    const n = 1 + 0.14 * rng(i) - 0.07;
    steps.push(i === 0 ? 1 : i * 500);
    lPde.push(Math.max((2.1 * Math.exp(-5.0 * t) + 0.013) * n, 1e-4));
    lData.push(Math.max((0.88 * Math.exp(-4.2 * t) + 0.017) * n, 1e-4));
    lBnd.push(Math.max((0.31 * Math.exp(-4.6 * t) + 0.006) * n, 1e-5));
  }

  for (let i = 1; i <= LBFGS_STEPS; i++) {
    const t = i / LBFGS_STEPS;
    const n = 1 + 0.06 * rng(ADAM_STEPS + i) - 0.03;
    steps.push(15000 + i * 100);
    lPde.push(Math.max((0.013 * Math.exp(-2.5 * t) + 0.006) * n, 1e-4));
    lData.push(Math.max((0.017 * Math.exp(-2.0 * t) + 0.007) * n, 1e-4));
    lBnd.push(Math.max((0.006 * Math.exp(-2.2 * t) + 0.003) * n, 1e-5));
  }

  return { steps, lPde, lData, lBnd, adamCutoff: 15000 };
}

// ── Colour helpers ─────────────────────────────────────────────────────────

function errorColor(km) {
  if (km < 50) return "#22c55e";
  if (km < 100) return "#EF9F27";
  return "#DC2626";
}

function badgeClass(badge) {
  const map = { super: "badge-super", extreme: "badge-extreme", severe: "badge-severe", moderate: "badge-moderate" };
  return map[badge] || "badge-moderate";
}
