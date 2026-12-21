import { useCallback, useEffect, useState } from "react";
import { LAYER_COLOUR, colourFor } from "../lib/layerPalette";

/*
 * A key for what is actually drawn, read off the map itself.
 *
 * The sidebar already carries a legend, but it is a fixed list of every
 * colour the platform can use, so it answers "what could be on the map"
 * rather than "what am I looking at". With four or five detection layers
 * switched on over imagery that is not the same question, and it is the
 * second one a viewer needs - especially where two layers overlap, which on
 * a tank margin is the normal case rather than the exception.
 *
 * It enumerates the live style instead of taking props, because the layers
 * are added by three separate components (the district rails for drone and
 * satellite, and the area-model panel) and none of them owns the others'
 * state. Reading the map is the only place where all of it is true at once.
 */
const LABEL = {
    buildings: "Buildings",
    roads: "Road surface",
    road_centrelines: "Road centrelines",
    waterbodies: "Water bodies",
    openareas: "Open areas",
    road_damage: "Road damage",
    pothole_depth: "Pothole depth",
    encroachment: "Encroachment",
    waterlog: "Waterlogging risk",
    new_buildings: "New buildings",
    removed_buildings: "Demolished buildings",
    new_roads: "New roads",
    water_gained: "Water gained",
    water_lost: "Water lost",
    waterbodies_removed: "Removed water",
    detected_buildings: "Buildings (detected)",
    parking: "Parking lots",
    lu_built: "Built-up area (land use)", lu_road: "Road area (land use)", lu_water: "Water area (land use)",
    trees: "Trees", agriculture: "Agriculture", rangeland: "Rangeland & scrub",
    bareland: "Bare land", developed: "Developed land", water_quality: "Water quality",
    demolished_roads: "Removed roads", extended_roads: "Extended roads", widened_roads: "Widened roads",
    altered_buildings: "Altered buildings", veg_gained: "Green cover gained",
    veg_built_over: "Green cover built over", veg_bare: "Green cover now bare",
    veg_lost: "Green cover lost", floor_growth: "Floors added", floor_removal: "Possible removal",
};

/*
 * A detection layer is `drone-det-<imagery id>-<layer>[-off]-<fill|line|label>`.
 * Imagery ids contain hyphens themselves, so the layer name is recovered from
 * the end rather than by splitting on the first hyphen - which is what would
 * turn "img_00a4297fbc-road_centrelines" into "img".
 */
const SUFFIX = /-(fill|line|label)$/;

function detectionsOn(map) {
    let layers;
    try { layers = map.getStyle()?.layers || []; } catch { return []; }
    const seen = new Map();
    for (const l of layers) {
        const id = String(l.id || "");
        if (!id.startsWith("drone-det-")) continue;
        let rest = id.slice("drone-det-".length).replace(SUFFIX, "");
        const offRoad = rest.endsWith("-off");
        if (offRoad) rest = rest.slice(0, -4);
        // The layer name is the known key that the id ends with.
        const name = Object.keys(LABEL).find((k) => rest.endsWith(`-${k}`));
        if (!name) continue;
        const key = offRoad ? `${name}-off` : name;
        if (seen.has(key)) continue;
        seen.set(key, {
            key,
            label: offRoad ? `${LABEL[name]} — filtered out` : LABEL[name],
            colour: offRoad ? LAYER_COLOUR.filtered_off_road : colourFor(name),
            line: l.type === "line" && name === "road_centrelines",
            faded: !!offRoad,
        });
    }
    return [...seen.values()];
}

export default function MapKey({ getMap }) {
    const [items, setItems] = useState([]);
    const [open, setOpen] = useState(true);

    const refresh = useCallback(() => {
        const map = getMap?.();
        if (!map) return;
        setItems(detectionsOn(map));
    }, [getMap]);

    useEffect(() => {
        let map = null, poll, timer;
        const bind = () => {
            map = getMap?.();
            if (!map) { poll = setTimeout(bind, 400); return; }
            // styledata fires for every tile and sprite too, so coalesce.
            const h = () => { clearTimeout(timer); timer = setTimeout(refresh, 250); };
            map.on("styledata", h);
            map.on("idle", h);
            refresh();
            map.__mapKeyOff = () => { map.off("styledata", h); map.off("idle", h); };
        };
        bind();
        return () => {
            clearTimeout(poll); clearTimeout(timer);
            try { map?.__mapKeyOff?.(); } catch { /* map already torn down */ }
        };
    }, [getMap, refresh]);

    if (!items.length) return null;

    return (
        <div className="anim-fade absolute bottom-3 left-3 z-20 max-w-[230px] overflow-hidden rounded-[8px]"
            style={{ background: "var(--surface)", border: "1px solid var(--line)", boxShadow: "var(--sh-lg)" }}>
            <button onClick={() => setOpen((v) => !v)}
                className="flex w-full items-center justify-between gap-2 px-2.5 py-1.5 text-left hover:bg-[var(--surface-2)]">
                <span className="text-[10px] uppercase tracking-[0.09em]" style={{ color: "var(--text-mute)" }}>
                    On the map
                </span>
                <span className="mono text-[10px]" style={{ color: "var(--text-mute)" }}>
                    {open ? "−" : `${items.length}`}
                </span>
            </button>
            {open && (
                <div className="flex flex-col gap-1.5 px-2.5 pb-2.5 pt-0.5">
                    {items.map((it) => (
                        <div key={it.key} className="flex min-w-0 items-center gap-2">
                            <span className="shrink-0" style={{
                                width: 13,
                                height: it.line ? 3 : 11,
                                borderRadius: it.line ? 2 : 3,
                                background: it.colour,
                                opacity: it.faded ? 0.6 : 1,
                                boxShadow: `0 0 6px ${it.colour}`,
                            }} />
                            <span className="truncate text-[11px]" style={{ color: "var(--text-dim)" }}>{it.label}</span>
                        </div>
                    ))}
                </div>
            )}
        </div>
    );
}
