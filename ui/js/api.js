// API client — calls FastAPI backend with fallback to static data.js

const API_BASE = "http://localhost:8000/api";
let backendAvailable = null; // null = unknown, true/false after first check

async function checkBackend() {
  if (backendAvailable !== null) return backendAvailable;
  try {
    const r = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(1500) });
    backendAvailable = r.ok;
  } catch {
    backendAvailable = false;
  }
  return backendAvailable;
}

async function apiGet(path) {
  const alive = await checkBackend();
  if (!alive) return null;
  try {
    const r = await fetch(`${API_BASE}${path}`);
    if (!r.ok) return null;
    return r.json();
  } catch {
    backendAvailable = false;
    return null;
  }
}

// ── Public API ────────────────────────────────────────────────────────────────

async function fetchResults() {
  const data = await apiGet("/results");
  if (data) {
    // Merge into CYCLONE_META from data.js
    data.forEach(r => {
      if (CYCLONE_META[r.cyclone]) {
        Object.assign(CYCLONE_META[r.cyclone], {
          pred_lat: r.pred_eye_lat,
          pred_lon: r.pred_eye_lon,
          eye_error_km: r.eye_error_km,
          pct_pde_violation: r.pct_pde_violation,
          wind_rmse_ms: r.wind_rmse_ms,
          trained: r.trained,
        });
      }
    });
  }
  return Object.fromEntries(CYCLONE_ORDER.map(k => [k, CYCLONE_META[k]]));
}

async function fetchObservations(cycloneName) {
  const data = await apiGet(`/cyclone/${cycloneName}/observations`);
  return data || generateObservations(cycloneName);
}

async function fetchWindField(cycloneName) {
  const data = await apiGet(`/cyclone/${cycloneName}/field`);
  if (data) return data;
  // Build compatible format from JS Rankine vortex
  const pts = generateWindGrid(cycloneName, 20);
  return { points: pts };
}

async function startTraining(cycloneName, onProgress, onDone) {
  const alive = await checkBackend();
  if (!alive) {
    alert("Backend not running. Start with: uvicorn app.main:app --reload");
    return;
  }

  await fetch(`${API_BASE}/train/${cycloneName}`, { method: "POST" });

  const es = new EventSource(`${API_BASE}/train/${cycloneName}/stream`);
  es.onmessage = e => {
    const msg = JSON.parse(e.data);
    if (msg.done) {
      es.close();
      onDone && onDone(msg.result);
    } else if (msg.error) {
      es.close();
      console.error("Training error:", msg.error);
    } else {
      onProgress && onProgress(msg);
    }
  };
  es.onerror = () => es.close();
  return es;
}
