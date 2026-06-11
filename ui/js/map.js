// Leaflet map — Bay of Bengal cyclone visualisation

let map = null;
let obsLayerGroup = null;
let pinnEyeMarker = null;
let truthMarker = null;
let errorLine = null;
let mapLegend = null;
let windVectorGroup = null;

const TILE_URL = 'https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png';
const TILE_ATTR = '&copy; <a href="https://carto.com/">CartoDB</a>';

// ── Initialise ────────────────────────────────────────────────────────────────

async function initMap(cycloneName) {
  if (!map) {
    map = L.map('map', { zoomControl: true, attributionControl: true });
    L.tileLayer(TILE_URL, { attribution: TILE_ATTR, maxZoom: 12, subdomains: 'abcd' }).addTo(map);
    _addLegend();
  }
  await updateMap(cycloneName);
}

async function updateMap(cycloneName) {
  _clearLayers();

  const meta = CYCLONE_META[cycloneName];
  const obs  = await fetchObservations(cycloneName);

  // Observation wind arrows
  const arrows = obs.map(o => _makeWindArrow(o));
  windVectorGroup = L.layerGroup(arrows).addTo(map);

  // PINN predicted eye — pulsing red circle
  pinnEyeMarker = L.circleMarker([meta.pred_lat, meta.pred_lon], {
    radius: 9,
    color: '#DC2626',
    weight: 2.5,
    fillColor: '#DC2626',
    fillOpacity: 0.55,
    className: 'eye-marker',
  }).addTo(map);
  pinnEyeMarker.bindTooltip(
    `<b>PINN Eye</b><br>${meta.pred_lat.toFixed(2)}°N, ${meta.pred_lon.toFixed(2)}°E`,
    { permanent: false, direction: 'top' }
  );

  // IBTrACS ground truth — green diamond
  truthMarker = L.marker([meta.true_lat, meta.true_lon], {
    icon: L.divIcon({
      html: '<div class="truth-diamond"></div>',
      className: '',
      iconSize: [14, 14],
      iconAnchor: [7, 7],
    }),
  }).addTo(map);
  truthMarker.bindTooltip(
    `<b>IBTrACS Truth</b><br>${meta.true_lat.toFixed(2)}°N, ${meta.true_lon.toFixed(2)}°E`,
    { permanent: false, direction: 'top' }
  );

  // Dashed error line
  errorLine = L.polyline(
    [[meta.pred_lat, meta.pred_lon], [meta.true_lat, meta.true_lon]],
    { color: '#EF9F27', dashArray: '6 5', weight: 2, opacity: 0.85 }
  ).addTo(map);
  errorLine.bindTooltip(
    `Error: ${meta.eye_error_km.toFixed(1)} km`,
    { permanent: false, sticky: true }
  );

  // Fit bounds
  const pad = 2.8;
  const clat = (meta.true_lat + meta.pred_lat) / 2;
  const clon = (meta.true_lon + meta.pred_lon) / 2;
  map.fitBounds([
    [clat - pad, clon - pad],
    [clat + pad, clon + pad],
  ], { padding: [30, 30] });
}

// ── Layer toggle ──────────────────────────────────────────────────────────────

function setLayerVisible(layerName, visible) {
  const target = {
    wind:     windVectorGroup,
    'pinn-eye': pinnEyeMarker,
    truth:    truthMarker,
    errorline: errorLine,
  }[layerName];

  if (!target || !map) return;
  if (visible) {
    if (!map.hasLayer(target)) target.addTo(map);
  } else {
    if (map.hasLayer(target)) map.removeLayer(target);
  }
}

// ── Private helpers ──────────────────────────────────────────────────────────

function _clearLayers() {
  [obsLayerGroup, pinnEyeMarker, truthMarker, errorLine, windVectorGroup]
    .forEach(l => l && map && map.hasLayer(l) && map.removeLayer(l));
  obsLayerGroup = pinnEyeMarker = truthMarker = errorLine = windVectorGroup = null;
}

function _makeWindArrow(obs) {
  const speedMs = obs.speed;
  const angle   = Math.atan2(obs.u, obs.v) * 180 / Math.PI;
  const size    = Math.min(Math.max(8 + speedMs * 0.25, 10), 22);
  const color   = _speedColor(speedMs);

  const icon = L.divIcon({
    html: `
      <div class="wind-arrow-icon" style="transform:rotate(${angle}deg); width:${size}px; height:${size * 1.8}px">
        <svg viewBox="0 0 10 18" width="${size}" height="${size * 1.8}">
          <line x1="5" y1="17" x2="5" y2="4" stroke="${color}" stroke-width="2" stroke-linecap="round"/>
          <polygon points="5,0 2,7 8,7" fill="${color}"/>
        </svg>
      </div>`,
    className: '',
    iconSize:   [size, size * 1.8],
    iconAnchor: [size / 2, size * 0.9],
  });

  return L.marker([obs.lat, obs.lon], { icon })
    .bindTooltip(
      `u: ${obs.u.toFixed(1)} m/s &nbsp; v: ${obs.v.toFixed(1)} m/s<br>speed: ${speedMs.toFixed(1)} m/s`,
      { direction: 'top' }
    );
}

function _speedColor(ms) {
  if (ms > 50) return '#DC2626';
  if (ms > 30) return '#EF9F27';
  if (ms > 15) return '#FACC15';
  return '#1D9E75';
}

function _addLegend() {
  mapLegend = L.control({ position: 'bottomright' });
  mapLegend.onAdd = () => {
    const div = L.DomUtil.create('div', 'map-legend');
    div.innerHTML = `
      <div style="font-size:10px;font-weight:600;letter-spacing:.08em;text-transform:uppercase;color:rgba(255,255,255,.35);margin-bottom:10px">Legend</div>
      <div class="legend-item"><span class="legend-dot" style="background:#DC2626;box-shadow:0 0 6px #DC2626"></span>PINN Eye (predicted)</div>
      <div class="legend-item"><span class="legend-diamond"></span>IBTrACS Truth</div>
      <div class="legend-item"><span class="legend-dashed"></span>Position Error</div>
      <div class="legend-item"><span class="legend-arrow-icon"></span>Wind Observation</div>`;
    return div;
  };
  mapLegend.addTo(map);
}
