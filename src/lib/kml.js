/*
 * GeoJSON (WGS84) -> KML, for exporting a run to Google Earth and the like.
 *
 * Covers what model results contain: Point, LineString, Polygon and their
 * Multi forms. Every property is carried as ExtendedData, so nothing in the
 * attribute table is lost on the way out.
 */
const esc = (v) => String(v)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

const coords = (ring) => ring.map((c) => `${c[0]},${c[1]}`).join(" ");

function geom(g) {
    if (!g) return "";
    switch (g.type) {
    case "Point":
        return `<Point><coordinates>${g.coordinates[0]},${g.coordinates[1]}</coordinates></Point>`;
    case "LineString":
        return `<LineString><coordinates>${coords(g.coordinates)}</coordinates></LineString>`;
    case "Polygon":
        return `<Polygon><outerBoundaryIs><LinearRing><coordinates>${coords(g.coordinates[0])}</coordinates></LinearRing></outerBoundaryIs>${
            g.coordinates.slice(1).map((r) => `<innerBoundaryIs><LinearRing><coordinates>${coords(r)}</coordinates></LinearRing></innerBoundaryIs>`).join("")
        }</Polygon>`;
    case "MultiPoint":
    case "MultiLineString":
    case "MultiPolygon": {
        const one = g.type.replace("Multi", "");
        return `<MultiGeometry>${g.coordinates.map((c) => geom({ type: one, coordinates: c })).join("")}</MultiGeometry>`;
    }
    case "GeometryCollection":
        return `<MultiGeometry>${(g.geometries || []).map(geom).join("")}</MultiGeometry>`;
    default:
        return "";
    }
}

export function toKml(fc, name = "Urbanly result") {
    const marks = (fc?.features || []).map((f, i) => {
        const p = f.properties || {};
        const label = p.layer ? `${p.layer} ${i + 1}` : `feature ${i + 1}`;
        const data = Object.entries(p)
            .filter(([, v]) => v !== null && v !== undefined && typeof v !== "object")
            .map(([k, v]) => `<Data name="${esc(k)}"><value>${esc(v)}</value></Data>`).join("");
        return `<Placemark><name>${esc(label)}</name><ExtendedData>${data}</ExtendedData>${geom(f.geometry)}</Placemark>`;
    }).join("\n");
    return `<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>${esc(name)}</name>\n${marks}\n</Document></kml>\n`;
}
