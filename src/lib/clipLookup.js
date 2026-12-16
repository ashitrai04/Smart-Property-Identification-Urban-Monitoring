/*
 * Which survey block does this area fall in?
 *
 * The Ongole drone survey is cut into 24 clips. A model is run over an area
 * the operator draws, and the result has to reach whoever is monitoring that
 * block — so the drawn polygon has to be resolved to a clip id.
 *
 * The test is on the AOI's centroid rather than on overlap. An AOI that
 * straddles two blocks belongs to one person in practice, and the centroid
 * picks the block it mostly sits in without having to explain a tie-break to
 * anyone. Where the centroid lands outside every block — a Guntur run, or an
 * area outside the flown envelope — the answer is honestly "none", and the
 * panel asks the operator who to send to instead of guessing.
 */
import { ownerOfLive } from "./rosterClient";

const URL = "/data/ongole_clips.geojson";
let cache = null;      // resolved FeatureCollection
let loading = null;    // in-flight promise, so ten panels share one fetch

/** Load the block index once per session. Returns [] if it cannot be read. */
export function loadClips() {
    if (cache) return Promise.resolve(cache);
    if (loading) return loading;
    loading = fetch(URL)
        .then((r) => (r.ok ? r.json() : null))
        .then((j) => {
            cache = Array.isArray(j?.features) ? j.features : [];
            return cache;
        })
        .catch(() => {
            // A failed lookup must not break the run it is attached to: the
            // operator can still type a recipient by hand.
            cache = [];
            return cache;
        })
        .finally(() => { loading = null; });
    return loading;
}

/* Ray casting over one ring. Standard even-odd test: count the ring edges
   that cross the horizontal line through the point and lie to its left. */
function inRing(ring, x, y) {
    let inside = false;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
        const [xi, yi] = ring[i];
        const [xj, yj] = ring[j];
        if (((yi > y) !== (yj > y)) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
    }
    return inside;
}

/* A polygon's first ring is its outline; any further rings are holes, and a
   point in a hole is outside the polygon. The blocks have no holes today,
   but honouring them costs three lines and avoids a silent wrong answer if
   one ever does. */
function inPolygon(rings, x, y) {
    if (!inRing(rings[0], x, y)) return false;
    for (let i = 1; i < rings.length; i++) if (inRing(rings[i], x, y)) return false;
    return true;
}

function hit(geometry, x, y) {
    if (!geometry) return false;
    if (geometry.type === "Polygon") return inPolygon(geometry.coordinates, x, y);
    if (geometry.type === "MultiPolygon") return geometry.coordinates.some((p) => inPolygon(p, x, y));
    return false;
}

/**
 * Area-weighted centroid of a GeoJSON polygon or multipolygon, in degrees.
 *
 * The shoelace centroid, not the average of the vertices: a polygon drawn
 * with many points along one edge pulls a vertex average towards that edge,
 * which on an L-shaped AOI lands the "centre" outside the shape entirely.
 * Degenerate rings (zero area) fall back to the vertex mean.
 */
export function centroidOf(geometry) {
    const rings = geometry?.type === "Polygon" ? [geometry.coordinates[0]]
        : geometry?.type === "MultiPolygon" ? geometry.coordinates.map((p) => p[0])
            : null;
    if (!rings?.length) return null;

    let cx = 0, cy = 0, a2 = 0;
    for (const ring of rings) {
        for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
            const [xi, yi] = ring[i];
            const [xj, yj] = ring[j];
            const f = xj * yi - xi * yj;
            a2 += f;
            cx += (xj + xi) * f;
            cy += (yj + yi) * f;
        }
    }
    if (Math.abs(a2) < 1e-12) {
        const pts = rings.flat();
        if (!pts.length) return null;
        return [pts.reduce((s, p) => s + p[0], 0) / pts.length,
                pts.reduce((s, p) => s + p[1], 0) / pts.length];
    }
    return [cx / (3 * a2), cy / (3 * a2)];
}

/**
 * Resolve a drawn AOI to the block that owns it.
 *
 * @param {object} geometry GeoJSON Polygon / MultiPolygon in EPSG:4326
 * @returns {Promise<{clip: string|null, owner: string|null, centre: [number,number]|null}>}
 */
export async function clipForGeometry(geometry) {
    const centre = centroidOf(geometry);
    if (!centre) return { clip: null, owner: null, centre: null };
    const feats = await loadClips();
    const f = feats.find((ft) => hit(ft.geometry, centre[0], centre[1]));
    const clip = f?.properties?.clip || null;
    // The live roster, not the built-in table: a block assigned on the admin
    // console has to resolve here immediately, not after the next deploy.
    return { clip, owner: ownerOfLive(clip), centre };
}

/** Planimetric area of a 4326 polygon in m², via a local equirectangular projection. */
export function areaOf(geometry) {
    // Kept as a list of polygons, NOT flattened to a list of rings: in a
    // multipolygon the second polygon's first ring is another outline, and
    // flattening would subtract it as though it were a hole in the first.
    const polys = geometry?.type === "Polygon" ? [geometry.coordinates]
        : geometry?.type === "MultiPolygon" ? geometry.coordinates
            : null;
    if (!polys?.length) return 0;
    const c = centroidOf(geometry);
    if (!c) return 0;
    // At Ongole's latitude this is accurate to well under a percent over an
    // AOI a few kilometres across, and it needs no projection library.
    const R = 6378137;
    const kx = (Math.PI / 180) * R * Math.cos((c[1] * Math.PI) / 180);
    const ky = (Math.PI / 180) * R;
    const ringArea = (ring) => {
        let a2 = 0;
        for (let k = 0, j = ring.length - 1; k < ring.length; j = k++) {
            const xi = ring[k][0] * kx, yi = ring[k][1] * ky;
            const xj = ring[j][0] * kx, yj = ring[j][1] * ky;
            a2 += xj * yi - xi * yj;
        }
        return Math.abs(a2 / 2);
    };
    let total = 0;
    for (const rings of polys) {
        // Within one polygon the first ring is the outline and the rest are holes.
        rings.forEach((ring, i) => { total += (i === 0 ? 1 : -1) * ringArea(ring); });
    }
    return Math.max(0, total);
}
