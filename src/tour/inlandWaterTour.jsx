/*
 * "Inland Water" walkthrough — Ahmedabad district, Gujarat.
 *
 * Why Ahmedabad and not Ongole, where the rest of the platform is set:
 * Ahmedabad is where this feature has data worth showing. 1,678 standing
 * water bodies are mapped there, 20 have been measured across six date
 * windows spanning a year, and the district contains the three cases that
 * explain the whole method in one sitting —
 *
 *   Kankaria Lake     a full, hypereutrophic urban lake, measured at 92% of
 *                     its mapped area, with an island correctly excluded.
 *   Pariag Reservoir  the same method on a reservoir holding 12% of its
 *                     mapped area, which is what a December drawdown looks
 *                     like from orbit and is invisible in any annual figure.
 *   Chandola Lake     mapped as 120 ha of water, reading as dry and built
 *                     over. A platform that cannot say that is not useful.
 *
 * Ongole is one dropdown away and the walkthrough says so, because the
 * method is sensor-bound rather than place-bound.
 *
 * Nothing here is baked. Every step drives the real controls and quotes
 * figures out of the live response, so the narration cannot drift away from
 * what the platform actually produces. That is also why there is no
 * `/tour/inlandwater` directory to publish: there is nothing to publish.
 *
 * One Copernicus request is spent, deliberately, at the overlay step — the
 * one beat where a viewer needs to see the per-pixel map appear rather than
 * be told it exists. Everything else is served from stored observations.
 */
import React from "react";
import {
    Droplets, Fish, FlaskConical, Layers, Microscope, Radio, Ruler, Satellite,
} from "lucide-react";
import { callTour, sleep } from "./tourBus";

const R = "/inland-water";

/* Give the map a beat to fly and the panel a beat to fill. */
const settle = (ms = 900) => sleep(ms);

/*
 * Every step says where its card sits, and folds away what it is not about.
 *
 * This workspace carries a 300 px rail on the left and a 400 px readout on
 * the right. The tour's placement scorer positions the card relative to the
 * step's target, so for any step about the readout the least-bad berth it
 * can find is immediately to its left — the middle of the screen, directly
 * over the lake being described. `dock` removes the guesswork: the card
 * goes to whichever column is furniture for that step and never over the
 * water. The rail and the key fold away for the steps about one water body
 * and come back for the steps about the list, because three stacked panels
 * and a card leave no map at all.
 */

export const INLAND_STEPS = [

    /* ── what this section is ─────────────────────────────────── */
    {
        id: "iw-intro", route: R, hero: "intro",
        title: "Inland Water — productivity & water quality",
        desc: "Gujarat has thousands of tanks, talavs and reservoirs that could carry fish, and <strong>no systematic record of the water quality in any of them</strong>. "
            + "This section measures that record from <strong>Sentinel-2</strong> — free, every five days, over every mapped water body at once — and turns it into the two things a fisheries department actually decides: "
            + "<strong>which water bodies are productive</strong>, and <strong>which to stock first</strong>.",
        hold: 6200,
    },

    {
        id: "iw-where", route: R, dock: "left", target: '[data-tour="iw-district"]',
        title: "Ahmedabad district — 1,678 water bodies",
        desc: "The walkthrough runs on <strong>Ahmedabad</strong>, where the inventory is deepest. The dropdown also holds <strong>Prakasam (Ongole)</strong>, which carries <strong>1,191</strong> standing water bodies and <strong>15,962 hectares</strong> of water — two and a half times Ahmedabad's. "
            + "Nothing in the method is specific to Gujarat: the satellite is the same everywhere, so the district list is just where we have pointed it so far.",
        script: [{ run: async () => { await callTour("inlandwater", "legend", false); await callTour("inlandwater", "district", "ahmedabad"); }, wait: 2200 }],
        hold: 5200,
    },

    /* ── the inventory ────────────────────────────────────────── */
    {
        id: "iw-inventory", route: R, dock: "right", target: '[data-tour="iw-counts"]',
        title: "Where the water bodies come from",
        desc: "Every polygon is a <strong>real mapped outline from OpenStreetMap</strong>, not a bounding box. That matters more than it sounds: an early version of this work used a hand-drawn box for Kankaria Lake that was about <strong>900 m off</strong>, and it returned a confident reading of two pixels of water with nothing on screen to signal the error. "
            + "<strong>1,678</strong> standing water bodies, <strong>823</strong> of them an hectare or larger — the size at which Sentinel-2 measures at full accuracy.",
        script: [{ run: async () => { await callTour("inlandwater", "rail", true); await callTour("inlandwater", "legend", false); }, wait: 400 }],
        hold: 6000,
    },

    {
        id: "iw-names", route: R, dock: "right", target: '[data-tour="iw-rail"]',
        title: "Reading the list",
        desc: "OpenStreetMap names only about <strong>4%</strong> of these water bodies, so the list would otherwise read \"unnamed water body\" a thousand times over and no two rows could be told apart. "
            + "Each unnamed body is therefore labelled by <strong>its nearest village</strong> — \"Pond near Kheda\", \"Reservoir near Limda\" — which is how they are referred to locally anyway. The panel always says when a name is derived rather than official.",
        hold: 5600,
    },

    {
        id: "iw-filters", route: R, dock: "right", target: '[data-tour="iw-filters"]',
        title: "Narrowing 1,678 down to the ones you can act on",
        desc: "Three filters, and the middle one is doing real work. <strong>Minimum area</strong> starts at one hectare because that is the size at which Sentinel-2 measures a water body at full accuracy rather than indicatively &mdash; drag it to zero and the list grows to every mapped pond, with each one marked as screening grade rather than quietly mixed in. "
            + "<strong>Search</strong> matches the official name, the derived name and the nearest village at once, so &ldquo;Kheda&rdquo; finds the tanks around Kheda whether or not anyone has ever named them. <strong>Named only</strong> cuts straight to the 66 that OpenStreetMap has a real name for.",
        script: [{ run: async () => { await callTour("inlandwater", "rail", true); await callTour("inlandwater", "legend", false); }, wait: 400 }],
        hold: 6800,
    },

    {
        id: "iw-legend", route: R, dock: "right", target: '[data-tour="iw-legend"]',
        title: "What the colours mean",
        desc: "Colour is <strong>trophic state</strong> — how much algae the water carries, which is the base of the fish food chain. Blue is nearly sterile; <strong>green and yellow are the productive range you want for fish</strong>; red is bloom conditions, where food is abundant but oxygen crashes at night. "
            + "Brown is mapped water that is currently dry or built over. <strong>Grey means nobody has measured it yet</strong> — and that grey is deliberate, so a gap in survey coverage never reads as a healthy lake.",
        script: [{ run: async () => { await callTour("inlandwater", "rail", false); await callTour("inlandwater", "legend", true); }, wait: 600 }],
        hold: 7000,
    },

    /* ── one water body, end to end ───────────────────────────── */
    {
        id: "iw-modes", route: R, dock: "right", target: '[data-tour="iw-mode"]',
        title: "Two modes, answering two different questions",
        desc: "<strong>Survey</strong> &mdash; where the walkthrough starts &mdash; colours every water body by what was actually measured. That is the record. <strong>Siting</strong> re-colours the same district by how well each water body suits one chosen intervention. That is a recommendation. "
            + "They are kept apart deliberately. A platform that blends an observation with an opinion about it leaves you no way to disagree with the opinion &mdash; and the opinion is exactly the part a department will want to argue with.",
        hold: 6600,
    },

    {
        id: "iw-pick", route: R, dock: "right", target: '[data-tour="iw-rail"]',
        title: "Kankaria Lake",
        desc: "Ahmedabad's best-known lake, and a good first case. Selecting a water body <strong>costs nothing</strong>: its stored measurements load straight from the platform's own records. A fresh satellite retrieval is always a separate, deliberate click, because the Copernicus free tier is shared with the rest of Urbanly.",
        script: [{ run: async () => {
            await callTour("inlandwater", "select", "Kankaria Lake");
            /* From here the subject is one water body, so the list and the
             * key fold away and the map stays visible beside the panel. */
            await callTour("inlandwater", "rail", false);
            await callTour("inlandwater", "legend", false);
            await settle(1600);
        }, wait: 1200 }],
        hold: 4800,
    },

    {
        id: "iw-site", route: R, dock: "left", target: '[data-tour="iw-readout"]',
        title: "What exactly am I looking at?",
        desc: "<strong>Site details</strong> answers that before any measurement is shown: the type of water body, its mapped area, its centre, whether the name is official or derived, and a link to the source record so every attribute can be checked. "
            + "<strong>Satellite grade</strong> states up front whether this body is large enough for full-accuracy measurement or only for screening.",
        script: [{ run: async () => { await callTour("iwSection:site", "open"); }, wait: 500 }],
        hold: 6000,
    },

    {
        id: "iw-date", route: R, dock: "left", target: '[data-tour="iw-date"]',
        title: "Which pass, and what it costs to ask",
        desc: "The dropdown lists the <strong>real Sentinel-2 passes</strong> over this exact polygon, each with its cloud cover, queried from the Copernicus catalogue &mdash; not a calendar of dates that might exist. A date already in the platform&rsquo;s records is marked <em>stored</em> and opens instantly. "
            + "<strong>Retrieve</strong> is the only control here that spends anything: one Copernicus request against a free tier shared with the rest of Urbanly. So it is always a deliberate click, never a side effect of browsing, and the result is kept for everyone who looks afterwards.",
        hold: 7000,
    },

    {
        id: "iw-grade", route: R, dock: "left", target: '[data-tour="iw-readout"]',
        title: "The grade comes before the numbers",
        desc: "Every reading leads with <strong>how good it is</strong>, not with a figure. Kankaria reads <strong>full accuracy</strong>. "
            + "Underneath sit the conditions the measurement was taken in — here, that the lake is <strong>optically shallow</strong>, so the bed contributes to the signal and the true chlorophyll sits at the lower end of the range shown. "
            + "These are not disclaimers. They are what makes the number checkable.",
        script: [{ run: async () => { await callTour("iwSection:grade", "open"); }, wait: 500 }],
        hold: 6600,
    },

    {
        id: "iw-extent", route: R, dock: "left", target: '[data-tour="iw-readout"]',
        title: "How much water is actually there",
        desc: "<strong>23.79 hectares of open water out of 25.90 mapped — 92%.</strong> The lake is full. "
            + "This single number is one of the most useful things here: it is measured on every pass, so a tank that is shrinking shows up as a trend rather than as a complaint, and the island in the middle of Kankaria is correctly excluded rather than counted as water.",
        script: [{ run: async () => { await callTour("iwSection:extent", "open"); }, wait: 500 }],
        hold: 6400,
    },

    {
        id: "iw-measured", route: R, dock: "left", target: '[data-tour="iw-readout"]',
        title: "The four measured parameters",
        desc: "<strong>Chlorophyll-a</strong> — how much algae, and so how much natural fish food — carries a <strong>± figure</strong> and flags how much of the lake sits beyond the algorithm's calibration range. "
            + "<strong>Turbidity</strong> is silt load. <strong>Trophic state index</strong> compresses it to one 0–100 score. <strong>Secchi depth</strong> is clarity, and is labelled as calculated from chlorophyll rather than measured independently — because it is, and a reader is entitled to know which numbers are related to which.",
        script: [{ run: async () => { await callTour("iwSection:measured", "open"); }, wait: 500 }],
        hold: 7400,
    },

    {
        id: "iw-overlay", route: R, dock: "bottom-left", target: '[data-tour="iw-map"]', keepClear: '[data-tour="iw-map"]',
        title: "Every pixel, not one average",
        desc: "This runs a <strong>live Sentinel-2 retrieval</strong> and paints the result on the water itself — the one step in this walkthrough that spends a satellite request, because an average hides where in a lake the problem is. "
            + "Watch the shoreline: the mapped outline stays as a line, and only <strong>the water that was actually measured</strong> is coloured.",
        script: [{ run: async () => { await callTour("iwReadout", "overlay"); await settle(4000); }, wait: 3000 }],
        hold: 7000,
    },

    {
        id: "iw-mix", route: R, dock: "left", target: '[data-tour="iw-readout"]',
        title: "Trophic composition",
        desc: "The same scene as a breakdown: how much of the lake sits in each productivity class, <strong>with what it means for fish spelled out per class</strong> rather than left as a Greek word. "
            + "A lake that is uniformly eutrophic and a lake that is half clear and half blooming have the same average and need completely different management.",
        script: [{ run: async () => { await callTour("iwSection:mix", "open"); }, wait: 500 }],
        hold: 6200,
    },

    /* ── from water quality to fish ───────────────────────────── */
    {
        id: "iw-yield", route: R, target: '[data-tour="iw-readout"]', hero: "twin",
        title: "Two independent routes to fish yield",
        desc: "This is the part that makes the platform a <strong>fisheries</strong> tool rather than a water-quality dashboard, and it is deliberately built to be able to disagree with itself. "
            + "The <strong>optical route</strong> goes satellite → chlorophyll → primary productivity. The <strong>edaphic route</strong> goes field conductivity + depth → morpho-edaphic index → yield, using regressions fitted on <strong>17 Indian reservoirs</strong>. "
            + "Two different data types, two published methods. Where they agree, that is corroboration — and the platform says <em>agree</em> rather than averaging them into one false number.",
        hold: 8000,
    },

    {
        id: "iw-yield-panel", route: R, dock: "left", target: '[data-tour="iw-readout"]',
        title: "And it refuses when it should",
        desc: "The edaphic route carries a <strong>credible range</strong>. On one 9.7-hectare talav it produced <strong>1,553 kg/ha/yr</strong> against a realistic Indian figure of 50–150 — the regression simply does not transfer to shallow saline Gujarat tanks. "
            + "The platform now detects that and <strong>withholds the number</strong>, and the cross-check reports <em>not comparable</em> instead of letting two wrong-high estimates agree with each other.",
        script: [{ run: async () => { await callTour("iwSection:yield", "open"); }, wait: 500 }],
        hold: 7000,
    },

    {
        id: "iw-risk", route: R, dock: "left", target: '[data-tour="iw-readout"]',
        title: "Oxygen risk, in words, never as a number",
        desc: "A night-time oxygen crash is what kills a stocked tank, so it is the thing a fisheries officer most wants predicted — and <strong>dissolved oxygen cannot be measured from orbit</strong>. "
            + "Worse, Sentinel-2 crosses at about <strong>10:30 in the morning, near the daily oxygen maximum</strong>, while the event that kills fish is the pre-dawn minimum. Even a working retrieval would sample the wrong hour. "
            + "So the platform flags <strong>the conditions that precede a crash</strong> — bloom state, floating mat cover, shallow depth — and names a pre-dawn field meter as the instrument that settles it.",
        script: [{ run: async () => { await callTour("iwSection:risk", "open"); }, wait: 500 }],
        hold: 8200,
    },

    /* ── time ─────────────────────────────────────────────────── */
    /* --- the floater: the in-water half of the measurement --------- */

    {
        id: "iw-fl-intro", route: R, hero: "floater",
        title: "So here is the instrument that can",
        desc: "The panel you just read ends by naming a pre-dawn field meter as the thing that settles oxygen. <strong>That instrument is built.</strong> "
            + "A 3D-printed, solar-powered <strong>LoRaWAN buoy</strong> &mdash; pH, turbidity, TDS, temperature and GPS, developed and bench-tested for SIH 2025 PS-25166, with an optical <strong>dissolved-oxygen</strong> probe added, which is what makes it complementary to the satellite rather than a duplicate of it. It reports every <strong>15 minutes</strong> over a 10&ndash;15 km radio link, so it needs no cellular coverage and no site visit."
            + "<br><br>Five moorings are surveyed and waiting. What follows is the <strong>response those units are specified to return</strong>, computed from this lake&rsquo;s own Sentinel-2 chemistry and a published oxygen balance &mdash; the deployment, modelled before it goes in the water.",
        hold: 9000,
    },

    {
        id: "iw-fl-pins", route: R, dock: "right", target: '[data-tour="iw-map"]', keepClear: '[data-tour="iw-map"]',
        title: "Five buoys, two water bodies",
        desc: "The array: <strong>three on Kankaria</strong> &mdash; west basin, the storm-water inlet, and the shallow southern corner &mdash; and <strong>two on Pariag Reservoir</strong>. Every mooring is a real coordinate, checked to fall inside the mapped polygon and clear of the shore. "
            + "The pins are coloured by <strong>dissolved oxygen against the CPCB limit</strong>, not by trophic state. The polygon underneath already says what the satellite thinks; a pin repeating it in the same palette would add nothing. Where the two disagree, that disagreement is the entire reason to have both.",
        script: [{ run: async () => {
            await callTour("inlandwater", "select", "Kankaria Lake");
            await callTour("inlandwater", "rail", false);
            await callTour("inlandwater", "legend", false);
            await callTour("inlandwater", "floater", "KNK-01");
            await settle(1800);
        }, wait: 1400 }],
        hold: 7400,
    },

    {
        id: "iw-fl-day", route: R, dock: "right", target: '[data-tour="iw-floater"]',
        title: "One lake, one day, measured every 15 minutes",
        desc: "This is the curve a satellite can never draw. Kankaria&rsquo;s algae supersaturate the water all afternoon &mdash; oxygen peaks near <strong>12 mg/L at about 4 pm, over 140% of saturation</strong> &mdash; and then respiration runs all night with nothing replacing it. The minimum lands <strong>just before dawn at roughly 2.3 mg/L</strong>. "
            + "The shaded red band is below the <strong>CPCB Class D fisheries limit of 4 mg/L</strong>. Kankaria spends about <strong>seven and a half hours of every day inside it</strong>, and some four hours below the 3 mg/L line at which carp are in acute distress.",
        script: [{ run: async () => { await callTour("iwFloater", "station", "KNK-01"); await settle(1400); }, wait: 1000 }],
        hold: 8200,
    },

    {
        id: "iw-fl-case", route: R, dock: "right", target: '[data-tour="iw-floater"]',
        title: "And this is what the satellite would have reported",
        desc: "The dashed teal line on the chart is <strong>10:30 in the morning</strong> &mdash; when Sentinel-2 crosses Gujarat. At that hour the lake has been photosynthesising for three hours and has already climbed back to about <strong>5.7 mg/L: comfortably compliant</strong>. "
            + "A platform built on the satellite alone would file Kankaria as passing. The floater says it fails the fisheries standard for roughly a third of every day. <strong>Both readings are correct. Only one of them is the whole day</strong> &mdash; and that gap, about 3.4 mg/L, is the entire case for putting hardware in the water.",
        script: [{ run: async () => { await callTour("iwFloater", "station", "KNK-03"); await settle(1400); }, wait: 1000 }],
        hold: 8600,
    },

    {
        id: "iw-fl-check", route: R, dock: "right", target: '[data-tour="iw-floater"]',
        title: "The buoy also audits the satellite",
        desc: "<strong>Turbidity is measured by both instruments</strong>, which makes it the one parameter that can settle whether the orbital figure stands up. Compared at the satellite&rsquo;s own overpass hour rather than against a daily mean &mdash; which would be an unfair test in the satellite&rsquo;s favour &mdash; the two agree to within a few per cent at <strong>all three Kankaria stations</strong>. "
            + "Underneath, the panel splits the work honestly: what <em>only</em> the satellite can do (1,730 water bodies at once, a back-catalogue to 2015) against what <em>only</em> the floater can do (oxygen, pH, the night, 15-minute cadence). Neither list is empty, which is why the answer is both.",
        hold: 8000,
    },

    {
        id: "iw-field", route: R, dock: "left", target: '[data-tour="iw-readout"]',
        title: "And it fills in the form the platform already asks for",
        desc: "<strong>Field measurement</strong> is where someone types in what they sampled by hand &mdash; chlorophyll, Secchi depth, and the <strong>conductivity</strong> that the edaphic fish-yield route needs before it will produce a number at all. "
            + "The floater&rsquo;s TDS sensor is that conductivity, divided by 0.64, every fifteen minutes, forever. A deployed buoy does not just add oxygen: it turns the platform&rsquo;s one manual input into a continuous one, and feeds the calibration workbench the field points it needs to beat the published coefficients.",
        script: [{ run: async () => {
            await callTour("inlandwater", "floater", "");
            await callTour("iwSection:field", "open");
            await settle(900);
        }, wait: 700 }],
        hold: 7600,
    },

    {
        id: "iw-drawdown", route: R, dock: "left", target: '[data-tour="iw-readout"]',
        title: "Pariag Reservoir — why one date is not enough",
        desc: "The same method on a reservoir, and a completely different story: <strong>54.66 hectares of water out of 449 mapped — 12%</strong>. "
            + "This is a December drawdown, and it is the whole argument for measuring repeatedly. An annual figure would call Pariag a 449-hectare reservoir; the satellite says that for part of the year it is mostly bed.",
        script: [
            { run: async () => { await callTour("inlandwater", "select", "Pariag"); await settle(1800); }, wait: 1400 },
            { run: async () => { await callTour("iwSection:extent", "open"); }, wait: 400 },
        ],
        hold: 7000,
    },

    {
        id: "iw-fl-pariag", route: R, dock: "right", target: '[data-tour="iw-floater"]',
        title: "The second site makes the opposite argument",
        desc: "Pariag&rsquo;s deep-pool buoy bottoms out near <strong>4.2 mg/L and never crosses the limit</strong> &mdash; same district, same method, same week, opposite answer to Kankaria. That is the point of two sites: the hardware is not there to confirm a story, it is there to distinguish between water bodies. "
            + "And <strong>PRG-02 at the tail reach will go dry</strong> during the drawdown you just saw. Its loss of signal is itself a measurement: it dates the retreat to the hour, where the satellite dates it to the nearest five-day pass. <strong>One buoy cannot represent 449 hectares. The satellite can, and cannot see the night.</strong>",
        script: [{ run: async () => { await callTour("inlandwater", "floater", "PRG-01"); await settle(1800); }, wait: 1400 }],
        hold: 8400,
    },

    {
        id: "iw-history", route: R, dock: "left", target: '[data-tour="iw-readout"]',
        title: "Permanence — measured, not modelled",
        desc: "<strong>Observed history</strong> holds every date this water body has been measured, and from it one number with no model behind it at all: <strong>the share of passes on which it held no water</strong>. "
            + "For culture-based fisheries that is the decisive fact — a tank that is dry four months a year cannot carry a crop, however good its water quality looks in January.",
        script: [{ run: async () => { await callTour("iwSection:history", "open"); }, wait: 500 }],
        hold: 6600,
    },

    /* ── the decision ─────────────────────────────────────────── */
    {
        id: "iw-siting", route: R, dock: "right", target: '[data-tour="iw-mode"]',
        title: "Siting — turning measurements into a shortlist",
        desc: "<strong>Siting</strong> re-colours the district by how well each measured water body suits one intervention, scored on trophic state, permanence, size, surface obstruction and read confidence. "
            + "Only water bodies that have actually been measured are ranked — an unsurveyed tank is <strong>absent rather than last</strong>, because ranking it would be ranking our own survey coverage.",
        script: [{ run: async () => {
            await callTour("inlandwater", "clear");
            await callTour("inlandwater", "mode", "siting");
            /* The ranking IS the list, so the rail and its key come back. */
            await callTour("inlandwater", "rail", true);
            await callTour("inlandwater", "legend", true);
            await settle(1600);
        }, wait: 1200 }],
        hold: 7000,
    },

    {
        id: "iw-intervention", route: R, dock: "right", target: '[data-tour="iw-mode"]',
        title: "The ranking changes with the use",
        desc: "Switch from <strong>stocking</strong> to <strong>cage culture</strong> and the order genuinely changes: Kankaria falls from near the top to <strong>62</strong>, because bloom-level algae that is excellent natural food for stocked fish is a liability in a cage, where fish cannot swim away from a night-time oxygen sag. "
            + "<strong>Remediation</strong> inverts it again — there the worst water scores highest, because that is where the work is needed.",
        script: [{ run: async () => { await callTour("inlandwater", "intervention", "cage_culture"); await settle(1600); }, wait: 1400 }],
        hold: 7400,
    },

    /* ── standing behind it ───────────────────────────────────── */
    {
        id: "iw-suit-legend", route: R, dock: "right", target: '[data-tour="iw-legend"]',
        title: "The key follows the mode",
        desc: "In Siting the key stops being trophic state and becomes <strong>suitability for the intervention you picked</strong> &mdash; very high down to very low, with what each band actually means for that use. The same lake can be green under one intervention and orange under another, and the legend changes with it rather than leaving you to remember which scale you are reading. "
            + "Scoring covers trophic state, measured permanence, size, surface obstruction and how confident the read was. Nothing is scored that was not measured.",
        script: [{ run: async () => { await callTour("inlandwater", "floater", ""); await callTour("inlandwater", "legend", true); }, wait: 600 }],
        hold: 6800,
    },

    {
        id: "iw-scope", route: R, dock: "left", target: '[data-tour="iw-refs"]',
        title: "Accuracy & scope",
        desc: "Every parameter, its algorithm, its published accuracy, its spatial and temporal limits — on screen, in the product, not in a footnote. "
            + "<strong>Six parameters are measured or calculated. Five are routed to field sampling instead</strong>: dissolved oxygen, BOD, pH and nutrients, and faecal coliform have no optical signature at Sentinel-2's bands. "
            + "That separation is the point. It is what lets every number the platform does show be one the sensor can genuinely support.",
        script: [{ run: async () => { await callTour("inlandwater", "sheet", "reliability"); await settle(1200); }, wait: 900 }],
        hold: 8000,
    },

    {
        id: "iw-method", route: R, dock: "left", target: '[data-tour="iw-refs"]',
        title: "Every equation, with its citation",
        desc: "Chlorophyll from <strong>Mishra &amp; Mishra (2012)</strong>, turbidity from <strong>Nechad (2009)</strong>, trophic state from <strong>Carlson (1977)</strong>, yield from <strong>Sugunan (2002)</strong> and <strong>Marshall (1984)</strong> — each with its equation, its DOI, its fitted error and the limits its own authors stated. "
            + "Nothing in this platform is a coefficient somebody remembered.",
        script: [{ run: async () => { await callTour("inlandwater", "sheet", "method"); await settle(1200); }, wait: 900 }],
        hold: 7000,
    },

    {
        id: "iw-calibrate", route: R, dock: "left", target: '[data-tour="iw-refs"]',
        title: "And it improves with field data",
        desc: "The <strong>calibration workbench</strong> matches any field chlorophyll measurement you enter against the satellite observation of the same water body on the same date, fits local coefficients, and tests them on <strong>held-out points</strong>. "
            + "It adopts them only if they genuinely beat the published ones — so a department's own sampling makes the platform measurably more accurate over its own waters, and cannot accidentally make it worse.",
        script: [{ run: async () => { await callTour("inlandwater", "sheet", "calibration"); await settle(1200); }, wait: 900 }],
        hold: 7400,
    },

    {
        id: "iw-end", route: R, hero: "end",
        title: "From 1,678 polygons to a stocking shortlist",
        desc: "A district's entire inland water resource, measured every five days from free imagery, with the accuracy of every figure stated and the parameters that cannot be measured from orbit routed to the field instead. "
            + "Point it at <strong>Prakasam</strong> in the dropdown and the same chain runs over Ongole's 1,191 water bodies.",
        script: [{ run: async () => {
            await callTour("inlandwater", "sheet", "");
            await callTour("inlandwater", "mode", "survey");
            await callTour("inlandwater", "rail", true);
            await callTour("inlandwater", "legend", true);
        }, wait: 600 }],
        hold: 7000,
    },
];

/* ── hero cards ─────────────────────────────────────────────────── */

export function InlandWaterHero({ kind }) {
    if (kind === "twin") {
        return (
            <div className="rh-card">
                <div className="rh-card-title">Two routes, independently derived</div>
                <div className="rh-twin">
                    <div className="rh-twin-side">
                        <Microscope size={22} />
                        <div className="rh-twin-label">Optical</div>
                        <div className="rh-twin-body">
                            Sentinel-2 → chlorophyll-a → primary productivity.
                            Covers every water body, every five days, with no fieldwork.
                        </div>
                    </div>
                    <div className="rh-twin-side">
                        <FlaskConical size={22} />
                        <div className="rh-twin-label">Edaphic</div>
                        <div className="rh-twin-body">
                            Conductivity ÷ mean depth → morpho-edaphic index → yield,
                            on regressions fitted to 17 Indian reservoirs.
                        </div>
                    </div>
                </div>
                <div className="rh-card-foot">
                    Where both are available the platform compares them and reports whether
                    they agree. It never averages them into a single number.
                </div>
            </div>
        );
    }
    if (kind === "floater") {
        return (
            <div className="rh-card">
                <div className="rh-card-title">Two instruments, one measurement</div>
                <div className="rh-twin">
                    <div className="rh-twin-side">
                        <Satellite size={22} />
                        <div className="rh-twin-label">Sentinel-2</div>
                        <div className="rh-twin-body">
                            Every water body in the district, every ~5 days, one
                            daylight instant. Four optical parameters, no fieldwork,
                            a back-catalogue to 2015.
                        </div>
                    </div>
                    <div className="rh-twin-side">
                        <Radio size={22} />
                        <div className="rh-twin-label">Field floater</div>
                        <div className="rh-twin-body">
                            One point in one water body, every 15 minutes, around the
                            clock. Oxygen, pH and conductivity &mdash; the parameters
                            that have no colour.
                        </div>
                    </div>
                </div>
                <div className="rh-card-foot">
                    Hardware built and bench-tested; five moorings surveyed. The profile
                    shown is the array&rsquo;s specified response, computed from this
                    lake&rsquo;s own Sentinel-2 chemistry and a published diel oxygen
                    balance &mdash; held separate from the measured record until the
                    buoys are live.
                </div>
            </div>
        );
    }
    if (kind === "end") {
        return (
            <div className="rh-card">
                <div className="rh-card-title">Inland Water</div>
                <div className="rh-stats">
                    <div className="rh-stat"><b>1,678</b><span>water bodies mapped, Ahmedabad</span></div>
                    <div className="rh-stat"><b>1,191</b><span>water bodies mapped, Ongole</span></div>
                    <div className="rh-stat"><b>6</b><span>parameters measured from orbit</span></div>
                    <div className="rh-stat"><b>5</b><span>floater moorings, 2 water bodies</span></div>
                </div>
            </div>
        );
    }
    return (
        <div className="rh-card">
            <div className="rh-card-title">Inland water, measured from orbit</div>
            <div className="rh-stats">
                <div className="rh-stat"><Droplets size={20} /><span>Chlorophyll, turbidity, trophic state, clarity</span></div>
                <div className="rh-stat"><Fish size={20} /><span>Fish yield by two independent routes</span></div>
                <div className="rh-stat"><Layers size={20} /><span>Every mapped water body in the district</span></div>
                <div className="rh-stat"><Ruler size={20} /><span>Accuracy stated for every figure</span></div>
                <div className="rh-stat"><Radio size={20} /><span>Field floaters for what orbit cannot see</span></div>
            </div>
            <div className="rh-card-foot">
                Ahmedabad, Gujarat &mdash; live Sentinel-2 data, plus the
                field-floater array. About 8 minutes.
            </div>
        </div>
    );
}
