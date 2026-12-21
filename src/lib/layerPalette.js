/*
 * One colour per layer, for the whole application.
 *
 * Before this file each panel carried its own table and they disagreed. Roads
 * were pale slate in the layer rail, cyan in the area panel, cyan again in the
 * sidebar legend and gold in the land-use mask key - four colours for one
 * thing. Water bodies, waterlogging risk and water-gained were all literally
 * #38BDF8, so switching two of them on drew one indistinguishable blue sheet,
 * and cyan roads beside sky-blue water made the whole map read as "blue".
 *
 * The palette is organised by family rather than picked per layer, because
 * what a reader has to do first is tell *kinds* of thing apart, and only then
 * the members within a kind:
 *
 *   cool blue / violet  water and water risk
 *   warm orange / red   road findings - things that are wrong and cost money
 *   pale slate, yellow  road geometry - the surface and its measured spine
 *   magenta             buildings
 *   lime                open and vacant land
 *   acid yellow-green   administrative boundary (never a detection)
 *
 * Within a family the members are separated by hue where possible and by
 * lightness where hue runs out. The pair that matters is encroachment (rose,
 * L~70) against measured pothole depth (red, L~52): deuteranopia flattens the
 * hue difference between them, so they are kept far apart in lightness and
 * carry different icons and labels in every list that shows both.
 *
 * Every colour has to survive being drawn at 30-50 % opacity over satellite
 * and drone imagery, which is mid-grey, brown and dark green. That rules out
 * the muted mid-tones a chart would use: these are deliberately high-chroma.
 */
export const LAYER_COLOUR = {
    // --- geometry extracted from imagery -------------------------------
    buildings: "#FF4FD8",          // magenta - reads on grey and red roofs alike
    // Cyan, not the pale slate this was. Pale slate over satellite reads
    // as a cream wash rather than as a drawn surface, and next to the
    // yellow centrelines the pair read as one yellow smear. Cyan is the
    // colour roads carried before the palette was unified, and it is far
    // enough from the waterbodies sky below to stay distinct at 35 %.
    roads: "#22D3EE",              // cyan - the carriageway surface
    road_centrelines: "#FDE047",   // yellow - the measured spine of the surface
    waterbodies: "#38BDF8",        // sky - the canonical "this is water" colour
    openareas: "#A3E635",          // lime - vacant and undeveloped land

    // --- findings: something is wrong here ------------------------------
    road_damage: "#F97316",        // orange - potholes and cracks
    pothole_depth: "#FF1744",      // red - depth measured off the DSM
    encroachment: "#FB7185",       // rose - obstruction in the road or on a drain
    waterlog: "#A855F7",           // violet - ponding risk, NOT standing water

    // --- two-epoch change -----------------------------------------------
    new_buildings: "#22C55E",      // green - built since the earlier epoch
    removed_buildings: "#EF4444",  // red - gone since the earlier epoch
    new_roads: "#EAB308",          // gold
    water_gained: "#06B6D4",       // cyan - kept distinct from waterbodies
    water_lost: "#B45309",         // brown - a tank that dried or was filled

    // --- district runs: model detections and the other change verdicts ----
    detected_buildings: "#E879F9",  // orchid - the model's footprints, beside the survey's magenta
    trees: "#16A34A",               // land-use classes, green to grey
    agriculture: "#65A30D",
    rangeland: "#CABF6A",
    bareland: "#D6A06B",
    developed: "#A1A1AA",
    parking: "#F59E0B",             // amber - parking lots, confirmed by parked vehicles
    lu_built: "#C084FC",            // land-use built-up area, not footprints
    lu_road: "#94A3B8",
    lu_water: "#60A5FA",
    water_quality: "#0EA5E9",       // the water the quality grades were read over
    demolished_roads: "#B91C1C",    // road change: gone / longer / wider
    extended_roads: "#FDE68A",
    widened_roads: "#F59E0B",
    altered_buildings: "#F0ABFC",   // enlarged, reduced or redeveloped
    veg_gained: "#4ADE80",
    veg_built_over: "#E11D48",
    veg_bare: "#D97706",
    veg_lost: "#9333EA",
    floor_growth: "#F43F5E",        // floors added since the 2017 survey
    floor_removal: "#FB923C",

    // --- other -----------------------------------------------------------
    waterbodies_removed: "#94A3B8", // slate - cleaned out of a refined result
    boundary: "#CCFF00",
    imagery: "#2DD4BF",
    filtered_off_road: "#FEF08A",
};

/*
 * Aliases. The server names the same layer differently depending on which
 * model produced it ("water" from the land-cover head, "waterbodies" from
 * segmentation) and a missing alias silently fell through to a random colour
 * from a rotating list, which is how one result could draw water in a
 * different blue from the layer rail directly underneath it.
 */
export const LAYER_COLOUR_ALIASES = {
    water: "waterbodies",
    open: "openareas",
    road: "roads",
    building: "buildings",
    road_centerlines: "road_centrelines",   // US spelling, used by some layers
};

/** The colour for a layer name, or `fallback` when the name is unknown. */
export const colourFor = (name, fallback = "#94A3B8") => {
    const key = String(name || "").toLowerCase();
    return LAYER_COLOUR[key] || LAYER_COLOUR[LAYER_COLOUR_ALIASES[key]] || fallback;
};

/*
 * The land-use mask is a raster whose colours come from the backend's own
 * colormap, so they are data and cannot be reassigned here without the key
 * disagreeing with the pixels. They are listed so the sidebar can show them
 * under their own heading, visibly separate from the vector palette above -
 * which is the honest fix for "water is one blue here and another blue there".
 */
export const MASK_COLOUR = {
    "Bldg (high)": "#DC2626",
    "Bldg (med)": "#F97316",
    "Bldg (low)": "#FBBF24",
    Roads: "#EAB308",
    Water: "#3B82F6",
    Open: "#9CA3AF",
};
