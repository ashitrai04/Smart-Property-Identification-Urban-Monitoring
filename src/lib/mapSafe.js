/*
 * "Is this layer/source on the map?" — safe to ask at any moment.
 *
 * Mapbox's getLayer/getSource return undefined for something that is not in
 * the style, but THROW when there is no style to look in — which is exactly
 * the case for the moment setStyle is swapping base maps, and again while the
 * first style loads.
 *
 * Every component here keeps its own layers and asks that question in
 * effects, cleanups and toggle handlers as a plain `if (map.getLayer(id))`.
 * Switching the base map while any of them ran threw inside a React effect
 * and took the whole page down with "Cannot read properties of undefined
 * (reading 'getOwnLayer')" — a blank screen, no error visible to the user.
 * The guided tour cycles three base maps in one step, so it hit this every
 * single run.
 *
 * Asking through these is always answerable. Mid-swap the honest answer is
 * "no", and that is also the useful one: the style-load handler re-adds
 * everything a moment later, so a skipped update is corrected, while a throw
 * is not.
 */
export const hasLayer = (map, id) => {
    try { return !!(map && map.style && map.getLayer(id)); } catch { return false; }
};

export const hasSource = (map, id) => {
    try { return !!(map && map.style && map.getSource(id)); } catch { return false; }
};

/** The source object, or null — for the common get-then-setData pattern. */
export const getSourceSafe = (map, id) => {
    try { return (map && map.style && map.getSource(id)) || null; } catch { return null; }
};

/** Remove a layer and its source if they are there. Never throws. */
export const removeLayerAndSource = (map, layerId, sourceId = layerId) => {
    if (hasLayer(map, layerId)) { try { map.removeLayer(layerId); } catch { /* raced */ } }
    if (hasSource(map, sourceId)) { try { map.removeSource(sourceId); } catch { /* raced */ } }
};
