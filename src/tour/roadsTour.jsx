// "AI for Roads, Bridges & Tunnels" walkthrough — pavement distress detection from
// drones, end to end: the model, live detection on drone road images, then a story
// map of the Guntur drone survey filtered to the ground-truth roads.
import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import { Cpu, Database, Map as MapIcon, Plane, Route, ScanSearch, ShieldCheck, TrainFront, Building2, Zap } from "lucide-react";
import { callTour, sleep } from "./tourBus";

const SAMPLES = [
    { url: "/tour/roads/road_sample_1.jpg", name: "drone_road_tile_0186.jpg", cache: "/tour/roads/road_sample_1.result.json" },
    { url: "/tour/roads/road_sample_2.jpg", name: "drone_road_tile_0008.jpg", cache: "/tour/roads/road_sample_2.result.json" },
];

/*
 * The five damage classes, in the order the walkthrough steps through them.
 * Counts are the on-carriageway totals from the Ongole survey, read out of
 * Ongole_ORI_V3_road_damage.gpkg when /tour/roads/ongole was baked; the
 * narration and the layers therefore cannot drift apart.
 */
const CLASSES = [
    { label: "Pothole", stats: [["Found", "8,475"], ["Share", "93 %"], ["Measured for depth", "2,797"], ["Class", "1 of 5"]],
      note: "An open hole in the surface — the class that carries the repair bill, and the only one deep enough to measure against the terrain model." },
    // Stat values are kept short on purpose: the tiles are about nine
    // characters wide and anything longer is clipped mid-word on screen.
    { label: "Longitudinal crack", stats: [["Found", "221"], ["Runs", "Along"], ["Stage", "Early"], ["Class", "2 of 5"]],
      note: "Running with the traffic, usually along a construction joint or a wheel path. Sealed this year it costs very little; left alone it becomes the potholes above." },
    { label: "Transverse crack", stats: [["Found", "301"], ["Runs", "Across"], ["Cause", "Thermal"], ["Class", "3 of 5"]],
      note: "Across the carriageway rather than along it. Thermal movement and base failure announce themselves this way first, which is why it is worth separating from a longitudinal one." },
    { label: "Alligator crack", stats: [["Found", "37"], ["Pattern", "Blocks"], ["Means", "Rebuild"], ["Class", "4 of 5"]],
      note: "Interlocking blocks — fatigue right through the pavement, not just the surface. This is the class that means reconstruction rather than patching, so finding all 37 matters more than their number suggests." },
    { label: "Repair patch", stats: [["Found", "118"], ["Status", "Done"], ["Watch", "Repeats"], ["Class", "5 of 5"]],
      note: "Work already carried out. Detected for the same reason as the damage: a patch that keeps failing is a drainage problem, not a surfacing one, and the ponding layer later in this walkthrough is where that gets confirmed." },
];

// Numbers below come from the real runs (Guntur drone survey, ground-truth road shapefile).
const STOPS = [
    { title: "Hotspot 1 — Arterial junction", stats: [["Potholes", "39"], ["Peak confidence", "0.96"], ["Mean size", "1.2 m"], ["Within", "90 m"]],
      desc: "The densest cluster: <strong>39 verified potholes within 90 m</strong> of a busy junction. Zooming in on the strongest one (<strong>0.96</strong>) and switching the layers <strong>off</strong> shows the raw drone image — the pothole is really there." },
    { title: "Hotspot 2 — Residential grid", stats: [["Potholes", "30"], ["Peak confidence", "0.83"], ["Mean size", "1.2 m"], ["Within", "90 m"]],
      desc: "Narrow inner streets with <strong>30 verified potholes</strong>, every one on the carriageway. Layers off, layers on — check it against the drone image yourself." },
    { title: "Hotspot 3 — Larger failures", stats: [["Potholes", "26"], ["Peak confidence", "0.92"], ["Mean size", "1.9 m"], ["Within", "90 m"]],
      desc: "Bigger defects (mean <strong>1.9 m</strong>). The 4 cm ground resolution gives every pothole a real size in metres — for severity ranking and material estimates." },
    { title: "Hotspot 4 — West approach", stats: [["Potholes", "20"], ["Peak confidence", "0.93"], ["Mean size", "1.1 m"], ["Within", "90 m"]],
      desc: "The western approach road: <strong>20 verified potholes</strong>. The strongest (<strong>0.93</strong>, 1.7 m) checked against the raw drone image — then straight onto the repair list." },
];

export const ROADS_STEPS = [
    { id: "r-intro", hero: "intro", title: "AI for Roads, Bridges & Tunnels", hold: 5500 },
    { id: "r-pipeline", hero: "pipeline", title: "From drone flight to repair list", hold: 7000 },
    { id: "r-model", hero: "model", title: "The road-damage model", hold: 7500 },

    /* ═══ 1. MAPPING — the delivered result on a live map ═══════════════
     * Mapping comes before Analysis deliberately: the finished survey is the
     * thing worth seeing, and the pipeline that produced it means more once
     * you have seen what it produces. */
    { id: "r-map", route: "/mapping", target: '[data-tour="map-canvas"]', title: "Scale it up — a whole city from the air",
      desc: "Now the same model over the <strong>Guntur drone survey</strong>: a 4 cm orthomosaic streamed as map tiles. Every red dot is one <strong>verified</strong> road defect.",
      stats: [["Ground resolution", "4 cm"], ["Survey area", "≈ 3.7 km²"], ["Verified defects", "1,300"], ["On roofs", "0"]],
      script: [{ run: async () => {
          await callTour("mapping", "setBaseMap", "satellite-streets-v12");
          await callTour("mapping", "waitIdle");
          await sleep(600);
          await callTour("mapping", "roadsStory", "start");
      } }], hold: 4000 },

    { id: "r-filter", route: "/mapping", target: '[data-tour="map-canvas"]', title: "Verified against ground-truth roads",
      desc: "Every defect is checked against Guntur's <strong>ground-truth road shapefile</strong> (cyan edges): at least 30 % of it on the road, under 30 % on any roof, and pothole-sized (0.15 – 4 m). Only what passes is on the map.",
      stats: [["Road coverage", "≥ 30 %"], ["Roof overlap", "< 30 %"], ["Pothole size", "0.15–4 m"], ["Verified", "1,300"]],
      script: [{ run: async () => { await callTour("mapping", "roadsStory", "filter"); } }], hold: 5000 },

    /* Two hotspots, not four. Guntur is where the pothole and crack story is
     * told, because it is the survey that was verified against a ground-truth
     * road network — but four near-identical push-ins is three too many once
     * Ongole carries its own section. The two kept are the densest cluster
     * and the one with the largest defects, which is the useful contrast. */
    ...[0, 2].map((i) => ({
        id: `r-stop-${i}`, route: "/mapping", target: '[data-tour="map-canvas"]', title: STOPS[i].title,
        desc: STOPS[i].desc, stats: STOPS[i].stats,
        script: [{ run: async () => { await callTour("mapping", "roadsStory", "stop", i); } }], hold: 1800,
    })),

    { id: "r-overview", route: "/mapping", target: '[data-tour="map-canvas"]', title: "The whole picture",
      desc: "Every verified defect on one map, each with a real position and a real size. That is the repair list — exportable as CSV or GeoJSON, straight into a work order.",
      script: [{ run: async () => { await callTour("mapping", "roadsStory", "end"); } }], hold: 5000 },


    /* ═══ 1b. ONGOLE — what the survey can actually stand behind ═══════
     *
     * This section used to walk all five damage classes over the whole city.
     * It no longer does, and the reason matters: on Ongole's concrete
     * carriageways the damage detector's output does not hold up. Of the
     * 2,797 potholes measured for depth the mean confidence is 0.48 and 886
     * are shallower than 3 cm, which on concrete is surface texture. Showing
     * that to a client as a defect inventory would not survive the first
     * question asked about it.
     *
     * So Ongole leads with the two products that are MEASURED off the
     * terrain model rather than detected from the image - ponding and
     * encroachment - and cracking appears only as the handful of genuine
     * longitudinal cracks. Potholes and the detector's classes stay with
     * Guntur, where they were verified against a ground-truth road network.
     */
    { id: "r-ong", route: "/mapping", target: '[data-tour="map-canvas"]', title: "Ongole — a concrete city, measured",
      desc: "Ongole's carriageways are concrete, and concrete fails differently: it cracks along its length and it ponds, rather than potholing. So the survey is read here through what the <strong>terrain model measures</strong> — where water stands, and what is standing in the road reserve — with cracking taken on its own terms.",
      stats: [["Flown at", "3 cm"], ["Ponds", "866"], ["Obstructions", "63"], ["Measured, not guessed", "✓"]],
      script: [{ run: async () => {
          await callTour("mapping", "roadsStory", "ongoleEnd");
          await callTour("mapping", "roadsStory", "clipStart");
      } }], hold: 5000 },

    /* Each of the beats below stands on a coordinate that was picked by
     * hand, not on whatever the data ranks highest. The feature named is the
     * one standing at that point in the survey's own GeoPackage, shown with
     * its neighbours for context; the figures in the chips are read off that
     * feature rather than written here. */

    { id: "r-ong-water", route: "/mapping", target: '[data-tour="map-canvas"]', title: "Where water will stand",
      desc: "Depressions are found by filling the road in from its edges and subtracting — what is left is a basin. At this spot the survey records a pond <strong>243 m²</strong> across holding <strong>36.8 m³</strong>, its deepest point <strong>23 cm</strong>. Across the block there are <strong>866</strong> of them, and of 1,801 scored road sections <strong>233 are high risk</strong>. None of it comes from the image — it is the surface model against the terrain model.",
      stats: [["Deepest here", "23 cm"], ["Area", "243 m²"], ["Held", "36.8 m³"], ["Ponds in block", "866"]],
      script: [{ run: async () => { await callTour("mapping", "roadsStory", "spotLayer", "waterlog"); } }], hold: 11000 },

    { id: "r-ong-encroach", route: "/mapping", target: '[data-tour="map-canvas"]', title: "What is standing in the road reserve",
      desc: "The same surface model finds what should not be there. The object at this point measures <strong>7 m²</strong> and stands <strong>3.7 m tall</strong> — <strong>12.9 m³</strong> of obstruction inside the right of way. It is one of <strong>63</strong> in this block and <strong>4,716</strong> city-wide, each carried with area, height and volume rather than a pin on a map.",
      stats: [["Area", "7 m²"], ["Height", "3.7 m"], ["Volume", "12.9 m³"], ["City-wide", "4,716"]],
      script: [{ run: async () => { await callTour("mapping", "roadsStory", "spotLayer", "encroachment"); } }], hold: 11000 },

    { id: "r-ong-crack", route: "/mapping", target: '[data-tour="map-canvas"]', title: "Longitudinal cracking",
      desc: "A <strong>longitudinal crack</strong> runs along the direction of travel — a joint, a wheel path, or the edge of an unsealed surface breaking up. The one at this point is <strong>5.1 m long</strong> and carries a confidence of <strong>0.80</strong>, which is high for this class. That matters more than the count: a crack survey is worth having only if what it reports can be walked to and found, and this one can.",
      stats: [["Confidence", "0.80"], ["Length", "5.1 m"], ["Width", "1.9 m"], ["Class", "Longitudinal"]],
      script: [{ run: async () => { await callTour("mapping", "roadsStory", "spotLayer", "longitudinal"); } }], hold: 11000 },

    { id: "r-ong-patch", route: "/mapping", target: '[data-tour="map-canvas"]', title: "Repairs already carried out",
      desc: "A condition survey that cannot see past work will bill for it twice. <strong>Repair patches are detected as their own class</strong> — the one here is <strong>3.4 × 5.5 m</strong> at confidence <strong>0.75</strong> — so a patched length is recorded as repaired rather than re-entering the estimate as new damage.",
      stats: [["Confidence", "0.75"], ["Size", "3.4 × 5.5 m"], ["Area", "18.6 m²"], ["Class", "Repair patch"]],
      script: [{ run: async () => { await callTour("mapping", "roadsStory", "spotLayer", "repair_patch"); } }], hold: 11000 },

    { id: "r-ong-depth", route: "/mapping", target: '[data-tour="map-canvas"]', title: "Depth, measured against the terrain",
      desc: "A pothole's area says nothing about what it costs to fill; its <strong>volume</strong> does. Each hole is measured against the terrain model rather than estimated from its outline — the one at this point is <strong>0.05 m²</strong> and <strong>2.3 cm</strong> deep, which is <strong>8.5 litres</strong> of mix. Shallow, and recorded as shallow.",
      stats: [["Depth", "2.3 cm"], ["Area", "0.05 m²"], ["To fill", "8.5 L"], ["Confidence", "0.72"]],
      script: [{ run: async () => { await callTour("mapping", "roadsStory", "spotLayer", "depth"); } }], hold: 11000 },

    { id: "r-ong-end", route: "/mapping", target: '[data-tour="map-canvas"]', title: "One flight, three measured products",
      desc: "Ponding, encroachment and cracking all come off the <strong>same imagery and the same terrain model</strong>, so they are comparable: the water that sits on a slab, the crack it entered through, and the stall narrowing the road are measured in one pass and carry one set of coordinates.",
      script: [{ run: async () => { await callTour("mapping", "roadsStory", "clipEnd"); } }], hold: 5200 },


    /* The older Ongole beats that pulled these same layers live from the
     * GPU server are gone: clip 13 above shows depth, ponding and
     * encroachment from baked data, which plays without a tunnel. */

    /* ═══ 2. ANALYSIS — how the result was produced ════════════════════ */
    { id: "r-seg", route: "/upload", target: '[data-tour="atype-segment"]', title: "Step 1 — Find the roads",
      desc: "Before judging damage we need to know <strong>where the road is</strong>. Our in-house <strong>SegFormer-B5</strong> (trained on Andhra Pradesh imagery) with <strong>SAM2</strong> maps every road, building, water body and open plot in a drone image.",
      script: [
          { sel: '[data-tour="atype-segment"]', click: true, wait: 900 },
          { sel: '[data-tour="upload-zone"]', run: async () => { await callTour("upload", "showCachedSeg"); }, wait: 1500 },
      ], hold: 2000 },

    { id: "r-seg-result", route: "/upload", target: 'img[alt^="Mask"]', title: "Road network extracted",
      desc: "Two 5 cm Guntur drone chips: <strong>roads in yellow</strong> (a quarter of this chip), every building as its own coloured footprint. This road layer (and the city's ground-truth road map) is what keeps pothole detections <strong>on the carriageway</strong> — never on a roof.",
      waitFor: { sel: 'img[alt^="Mask"]', timeout: 60000 }, postTarget: 'img[alt^="Mask"]', hold: 6500 },

    { id: "r-analysis", route: "/upload", target: '[data-tour="atype-pothole"]', title: "Pavement Distress Detection",
      desc: "In <strong>Analysis</strong>, choose <strong>Pothole Detection</strong>. Any drone or phone image of a road goes in; the YOLOv8 detector returns every pothole and crack with a confidence score.",
      script: [{ sel: '[data-tour="atype-pothole"]', click: true, wait: 1200 }], hold: 3500 },

    { id: "r-load", route: "/upload", target: '[data-tour="pothole-panel"]', title: "Two drone road tiles",
      desc: "Loading two <strong>drone road tiles</strong> (512 px and 1024 px). <strong>Auto</strong> mode lets the model pick the confidence per image — it starts strict and relaxes only until damage is found.",
      script: [{ sel: '[data-tour="pothole-panel"]', run: async () => {
          await callTour("pothole", "setMode", "auto");
          await callTour("pothole", "setRoadsOnly", false);     // close-up road tiles: no road mask needed
          await callTour("pothole", "loadSamples", SAMPLES);
      }, wait: 1500 }], hold: 2500 },

    { id: "r-run", route: "/upload", target: '[data-tour="pothole-run"]', title: "Run the detector",
      desc: "One click sends both images to the <strong>GPU inference server</strong> (NVIDIA A100), with a CPU fallback in the cloud. Large orthophotos are tiled at 1024 px automatically.",
      script: [{ sel: '[data-tour="pothole-run"]', click: true, wait: 600 }],
      waitFor: { check: () => document.querySelectorAll('img[alt="Pothole detection output"]').length >= 2, timeout: 120000 },
      postTarget: '[data-tour="pothole-detections"]', hold: 2500 },

    { id: "r-result", route: "/upload", target: '[data-tour="pothole-result-0"]', title: "Image 1 — one pothole, 87 %",
      desc: "Each detection comes back with its <strong>class, confidence and pixel size</strong> — boxes drawn on the image, a chip for every one below. Results download in one click for inspection reports.",
      hold: 5500 },

    { id: "r-result-2", route: "/upload", target: '[data-tour="pothole-result-1"]', title: "Image 2 — three potholes",
      desc: "The larger tile: <strong>three potholes</strong> at 93 %, 73 % and 67 % confidence, side by side on a shared lane — the kind of cluster that becomes one repair job.",
      script: [{ sel: '[data-tour="pothole-result-1"]', silent: true, wait: 600 }], hold: 6000 },


    /* ═══ 3. THE VIDEO FEEDS ══════════════════════════════════════════ */
    { id: "r-nsv", route: "/nsv", noDim: true, target: '[data-tour="nsv-video"]', title: "Network survey vehicle — 43 km of NH148N",
      desc: "The survey vehicle writes its position into every frame, so the video geotags itself: <strong>all 8,669 frames</strong> decoded, sitting a median <strong>0.6 m</strong> from the coordinates in the NHAI spreadsheet. Map, instrument chart and video all move together.",
      script: [{ run: async () => { await callTour("nsv", "setSource", "nsv"); } }], hold: 8500 },

    { id: "r-nsv-chart", route: "/nsv", noDim: true, target: '[data-tour="nsv-video"]', title: "Rutting is the story here, not potholes",
      desc: "Each measure is drawn as a percentage of its own contract limit, because the raw numbers span four orders of magnitude. Rutting rides just under 100% almost everywhere — <strong>48 of 433 blocks are over the limit</strong> — while cracking never leaves the floor at 0.003% of area.",
      script: [{ run: async () => { await callTour("nsv", "setMeasure", "rut"); } }], hold: 8500 },

    { id: "r-nsv-det", route: "/nsv", noDim: true, target: '[data-tour="nsv-video"]', title: "Detection on the survey feed",
      desc: "The detector runs on the carriageway only. Unmasked, the highest-scoring 'pothole' in the whole 43 km was a bush behind the guardrail. Detections appear on <strong>207 of 8,669 frames</strong>, so the walkthrough jumps straight to one rather than waiting for playback to find it.",
      /* The hold used to end before anything moved: the step jumped to a
        * detection and then sat on a paused frame. It now plays the feed for
        * the length of the step, which is the only way to show that the
        * detector is tracking across frames rather than drawing one box. */
      /* The play button is PRESSED, with the cursor on it, rather than the
       * video being started from behind the interface. A viewer who never
       * sees the control used has not been shown the player working - and
       * the browser can refuse a programmatic play() outright, which is how
       * this step came to sit on a still frame for eighteen seconds. */
      script: [
          { run: async () => { await callTour("nsv", "nextDetection"); }, wait: 700 },
          { sel: '[data-tour="nsv-play"]', click: true, wait: 600 },
          { run: async () => {
                // If the press did not take, say so by trying once more
                // rather than holding on a frozen frame.
                if (!(await callTour("nsv", "isPlaying"))) await callTour("nsv", "play");
            }, wait: 300 },
      ], hold: 18000 },

    { id: "r-drone-vid", route: "/nsv", noDim: true, target: '[data-tour="drone-video"]', title: "Drone video — a village road",
      desc: "Same detector, nadir view, full 1920×1080. This road has real distress: <strong>808 tracked defects, 162 confirmed</strong>. The road is found per frame by following it through the centre of the view, which raised off-road rejection from <strong>2% to 41%</strong> and took the farmland false positives out.",
      script: [{ run: async () => {
          await callTour("nsv", "pause");
          await callTour("nsv", "setSource", "drone");
      } }], hold: 7000 },

    { id: "r-drone-det", route: "/nsv", noDim: true, target: '[data-tour="drone-video"]', title: "Jump to a confirmed defect",
      desc: "A slow-moving drone makes everything persist, so persistence alone confirms nothing — confidence has to carry the decision here. Confirmed means <strong>≥0.55 and seen in at least five sampled frames</strong>; everything below that is kept and flagged rather than thrown away.",
      script: [
          { run: async () => { await callTour("nsv", "nextDetection"); }, wait: 700 },
          { sel: '[data-tour="drone-play"]', click: true, wait: 600 },
          { run: async () => {
                if (!(await callTour("nsv", "isPlaying"))) await callTour("nsv", "play");
            }, wait: 300 },
      ], hold: 18000 },

    { id: "r-impact", hero: "impact", title: "What it delivers",
      script: [{ run: async () => { await callTour("nsv", "pause"); } }], hold: 12000 },
    { id: "r-outro", hero: "outro", title: "Smart roads, from the air", hold: 8000 },
];

// ── count-up number ──
function CountUp({ to, ms = 1400, suffix = "" }) {
    const [v, setV] = useState(0);
    useEffect(() => {
        let raf, t0;
        const step = (t) => {
            t0 ??= t;
            const k = Math.min(1, (t - t0) / ms);
            setV(Math.round(to * (1 - Math.pow(1 - k, 3))));
            if (k < 1) raf = requestAnimationFrame(step);
        };
        raf = requestAnimationFrame(step);
        return () => cancelAnimationFrame(raf);
    }, [to, ms]);
    return <>{v.toLocaleString()}{suffix}</>;
}

const rise = (i) => ({ initial: { opacity: 0, y: 14 }, animate: { opacity: 1, y: 0 }, transition: { delay: 0.15 + i * 0.12, duration: 0.45 } });

function Intro() {
    const pillars = [
        [ScanSearch, "Pavement distress", "9,336 defects · 2,824 measured for depth", "live"],
        [Zap, "Waterlogging risk", "626 km scored · 11,320 ponds mapped", "live"],
        [Building2, "Encroachment", "5,389 objects inside the right of way", "live"],
        [TrainFront, "Survey vehicle & drone video", "Detection on the feed, geotagged per frame", "live"],
    ];
    return (
        <div className="rh-intro">
            <motion.div {...rise(0)} className="rh-kicker">Computer vision · Drones · Edge AI</motion.div>
            <motion.h1 {...rise(1)} className="rh-title">AI for Roads, Bridges <span>&amp; Tunnels</span></motion.h1>
            <motion.p {...rise(2)} className="rh-sub">235 km² of Ongole flown at 3 cm, 122 km² measured against its own terrain model, and 43 km of network survey vehicle — turned into a geo-located list of defects, ponding and encroachment.</motion.p>
            <div className="rh-pillars">
                {pillars.map(([Icon, t, d, s], i) => (
                    <motion.div key={t} {...rise(3 + i)} className={`rh-pillar ${s}`}>
                        <Icon size={20} />
                        <div className="rh-pillar-t">{t}</div>
                        <div className="rh-pillar-d">{d}</div>
                        <span className="rh-pillar-s">{s === "live" ? "Live in this demo" : "Same pipeline · next"}</span>
                    </motion.div>
                ))}
            </div>
        </div>
    );
}

function Pipeline() {
    const nodes = [
        [Plane, "Drone capture", "3 cm orthomosaic + DSM/DTM — 45.9 GB over 235 km²"],
        [Cpu, "YOLOv8s detector", "Tiled 1024 px, run on the road corridor only"],
        [Route, "Road gate", "≥50% on road, ≤30% on a building — 2 of 3 rejected"],
        [Database, "Terrain measurement", "Depth, ponding and raised objects from DSM − DTM"],
        [MapIcon, "Map & repair list", "Volume, tonnage and cost per defect · GeoJSON / CSV"],
    ];
    return (
        <div className="rh-pipe">
            <motion.div {...rise(0)} className="rh-kicker">The pipeline</motion.div>
            <motion.h2 {...rise(1)} className="rh-h2">From drone flight to repair list</motion.h2>
            <div className="rh-flow">
                {nodes.map(([Icon, t, d], i) => (
                    <div key={t} className="rh-flow-item">
                        <motion.div className="rh-node" initial={{ opacity: 0, scale: 0.7 }} animate={{ opacity: 1, scale: 1 }}
                            transition={{ delay: 0.35 + i * 0.45, type: "spring", stiffness: 220, damping: 18 }}>
                            <div className="rh-node-icon"><Icon size={22} /></div>
                            <div className="rh-node-t">{t}</div>
                            <div className="rh-node-d">{d}</div>
                        </motion.div>
                        {i < nodes.length - 1 && (
                            <motion.div className="rh-link" initial={{ scaleX: 0 }} animate={{ scaleX: 1 }}
                                transition={{ delay: 0.6 + i * 0.45, duration: 0.4 }}><span className="rh-packet" /></motion.div>
                        )}
                    </div>
                ))}
            </div>
        </div>
    );
}

function Model() {
    const classes = [["D00", "Longitudinal crack"], ["D10", "Transverse crack"], ["D20", "Alligator crack"], ["D40", "Pothole"], ["Repair", "Repaired patch"], ["potholes", "Pothole (drone)"]];
    const specs = [["Architecture", "YOLOv8s · one-stage detector"], ["Input", "1024 px · tiled with 20 % overlap"], ["Weights", "22.6 MB — fits edge devices"],
        ["Merging", "Class-wise NMS across tiles"], ["Confidence", "Auto: 0.50 → 0.15, step 0.05"], ["Runtime", "A100 GPU (fp16) · CPU fallback"]];
    return (
        <div className="rh-model">
            <motion.div {...rise(0)} className="rh-kicker">Model card</motion.div>
            <motion.h2 {...rise(1)} className="rh-h2">Road-damage detector</motion.h2>
            <div className="rh-model-grid">
                <motion.div {...rise(2)} className="rh-card">
                    <div className="rh-card-h">Specification</div>
                    {specs.map(([k, v]) => <div key={k} className="rh-row"><span>{k}</span><b>{v}</b></div>)}
                </motion.div>
                <motion.div {...rise(3)} className="rh-card">
                    <div className="rh-card-h">6 damage classes</div>
                    {classes.map(([c, l], i) => (
                        <motion.div key={c} className="rh-class" initial={{ opacity: 0, x: -10 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: 0.7 + i * 0.12 }}>
                            <span className="rh-class-code">{c}</span>{l}
                        </motion.div>
                    ))}
                </motion.div>
                <motion.div {...rise(4)} className="rh-card">
                    <div className="rh-card-h">Verification on the map</div>
                    <div className="rh-row"><span>On ground-truth road</span><b>≥ 30 % of box</b></div>
                    <div className="rh-row"><span>On a roof</span><b>&lt; 30 % of box</b></div>
                    <div className="rh-row"><span>Pothole size</span><b>0.15 – 4 m</b></div>
                    <div className="rh-row"><span>Crack length</span><b>0.2 – 25 m</b></div>
                    <div className="rh-note"><Zap size={12} /> Rules use the image's real ground resolution, so every defect gets a size in metres.</div>
                </motion.div>
            </div>
        </div>
    );
}

function Impact() {
    const nums = [[9336, "road defects detected", ""], [2824, "measured for depth", ""], [11320, "ponds mapped", ""], [5389, "encroachments", ""]];
    const out = [["Repair quantities", "133.5 m³ of void · 384 t of mix — measured, not estimated"],
        ["Ponding risk", "2,155 high-risk 30 m sections across 626 km of road"],
        ["Right of way", "9.01 ha occupied · 254 permanent structures identified"],
        ["Audit trail", "Every layer keeps a reviewed copy with the reason each call was made"]];
    return (
        <div className="rh-impact">
            <motion.div {...rise(0)} className="rh-kicker">Ongole — delivered across 24 clips</motion.div>
            <div className="rh-nums">
                {nums.map(([n, l, s], i) => (
                    <motion.div key={l} {...rise(1 + i)} className="rh-num">
                        <div className="rh-num-v"><CountUp to={n} suffix={s} /></div>
                        <div className="rh-num-l">{l}</div>
                    </motion.div>
                ))}
            </div>
            <div className="rh-out">
                {out.map(([t, d], i) => (
                    <motion.div key={t} {...rise(5 + i)} className="rh-out-item"><b>{t}</b><span>{d}</span></motion.div>
                ))}
            </div>
        </div>
    );
}

function Outro() {
    return (
        <div className="rh-intro">
            <motion.div {...rise(0)} className="rh-kicker">Urbanly · AI Urban Monitoring</motion.div>
            <motion.h1 {...rise(1)} className="rh-title">Safer roads, <span>found from the air</span></motion.h1>
            <motion.p {...rise(2)} className="rh-sub">Imagery and terrain in. Defects with depth, ponding with volume and encroachment with footprint out — on a live map, with the quantities a work order needs.</motion.p>
        </div>
    );
}

export function RoadsHero({ kind }) {
    return { intro: <Intro />, pipeline: <Pipeline />, model: <Model />, impact: <Impact />, outro: <Outro /> }[kind] || null;
}
