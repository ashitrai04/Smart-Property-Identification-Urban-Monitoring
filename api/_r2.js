/*
 * Minimal S3/R2 client: sign, put, list, delete, presign.
 *
 * Hand-rolled on node:crypto for the same reason api/media/[name].js is —
 * the AWS SDK is several megabytes of dependency for four requests, and a
 * serverless function pays that cost on every cold start.
 *
 * Credentials come from the environment and never leave the server.
 */
import crypto from "node:crypto";

const REGION = "auto";
const SERVICE = "s3";

const sha256hex = (b) => crypto.createHash("sha256").update(b).digest("hex");
const hmac = (key, s) => crypto.createHmac("sha256", key).update(s).digest();
const enc = (s) =>
    encodeURIComponent(s).replace(/[!'()*]/g, (c) => "%" + c.charCodeAt(0).toString(16).toUpperCase());
const encPath = (k) => k.split("/").map(enc).join("/");

export function r2Config() {
    const account = (process.env.R2_ACCOUNT_ID || "")
        .replace("https://", "").replace(".r2.cloudflarestorage.com", "").replace(/\//g, "").trim();
    const accessKey = process.env.R2_ACCESS_KEY_ID;
    const secretKey = process.env.R2_SECRET_ACCESS_KEY;
    const bucket = process.env.R2_BUCKET_NAME;
    const ok = !!(account && accessKey && secretKey && bucket);
    return { account, accessKey, secretKey, bucket, ok, host: `${account}.r2.cloudflarestorage.com` };
}

function signingKey(secretKey, dateStamp) {
    return hmac(hmac(hmac(hmac("AWS4" + secretKey, dateStamp), REGION), SERVICE), "aws4_request");
}

/**
 * One signed request against the bucket (path-style addressing).
 *
 * @param {object} o
 * @param {"GET"|"PUT"|"DELETE"} o.method
 * @param {string} o.key        object key, "" for bucket-level calls (list)
 * @param {Buffer} [o.body]
 * @param {string} [o.contentType]
 * @param {Record<string,string>} [o.query]
 */
export async function r2Request({ method, key = "", body = null, contentType, query = {} }) {
    const cfg = r2Config();
    if (!cfg.ok) throw new Error("R2 is not configured");

    const now = new Date();
    const amzDate = now.toISOString().replace(/[:-]|\.\d{3}/g, "");
    const dateStamp = amzDate.slice(0, 8);
    const scope = `${dateStamp}/${REGION}/${SERVICE}/aws4_request`;

    const payload = body || Buffer.alloc(0);
    const payloadHash = sha256hex(payload);
    const canonicalUri = "/" + cfg.bucket + (key ? "/" + encPath(key) : "");

    const canonicalQuery = Object.entries(query)
        .map(([k, v]) => [enc(k), enc(v)])
        .sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0))
        .map(([k, v]) => `${k}=${v}`)
        .join("&");

    const headers = {
        host: cfg.host,
        "x-amz-content-sha256": payloadHash,
        "x-amz-date": amzDate,
    };
    if (contentType) headers["content-type"] = contentType;

    const signedHeaders = Object.keys(headers).sort().join(";");
    const canonicalHeaders = Object.keys(headers).sort().map((h) => `${h}:${headers[h]}\n`).join("");

    const canonicalRequest = [method, canonicalUri, canonicalQuery, canonicalHeaders, signedHeaders, payloadHash].join("\n");
    const stringToSign = ["AWS4-HMAC-SHA256", amzDate, scope, sha256hex(Buffer.from(canonicalRequest))].join("\n");
    const signature = crypto.createHmac("sha256", signingKey(cfg.secretKey, dateStamp))
        .update(stringToSign).digest("hex");

    const auth = `AWS4-HMAC-SHA256 Credential=${cfg.accessKey}/${scope}, `
        + `SignedHeaders=${signedHeaders}, Signature=${signature}`;

    const url = `https://${cfg.host}${canonicalUri}${canonicalQuery ? "?" + canonicalQuery : ""}`;
    const res = await fetch(url, {
        method,
        headers: { ...headers, authorization: auth },
        body: method === "GET" || method === "DELETE" ? undefined : payload,
    });
    return res;
}

/** A GET URL anyone can open, valid for `expires` seconds (S3 caps this at 7 days). */
export function presignGet(key, expires = 7 * 24 * 3600, { filename } = {}) {
    const cfg = r2Config();
    if (!cfg.ok) return null;
    const capped = Math.min(expires, 7 * 24 * 3600);

    const now = new Date();
    const amzDate = now.toISOString().replace(/[:-]|\.\d{3}/g, "");
    const dateStamp = amzDate.slice(0, 8);
    const scope = `${dateStamp}/${REGION}/${SERVICE}/aws4_request`;
    const canonicalUri = "/" + cfg.bucket + "/" + encPath(key);

    const q = new Map([
        ["X-Amz-Algorithm", "AWS4-HMAC-SHA256"],
        ["X-Amz-Credential", `${cfg.accessKey}/${scope}`],
        ["X-Amz-Date", amzDate],
        ["X-Amz-Expires", String(capped)],
        ["X-Amz-SignedHeaders", "host"],
    ]);
    // Makes the browser save the file under a sensible name rather than the
    // object key, which is a timestamped path nobody wants on their desktop.
    if (filename) q.set("response-content-disposition", `attachment; filename="${filename}"`);

    const canonicalQuery = [...q.entries()]
        .map(([k, v]) => [enc(k), enc(v)])
        .sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0))
        .map(([k, v]) => `${k}=${v}`)
        .join("&");

    const canonicalRequest = ["GET", canonicalUri, canonicalQuery, `host:${cfg.host}\n`, "host", "UNSIGNED-PAYLOAD"].join("\n");
    const stringToSign = ["AWS4-HMAC-SHA256", amzDate, scope, sha256hex(Buffer.from(canonicalRequest))].join("\n");
    const signature = crypto.createHmac("sha256", signingKey(cfg.secretKey, dateStamp))
        .update(stringToSign).digest("hex");

    return `https://${cfg.host}${canonicalUri}?${canonicalQuery}&X-Amz-Signature=${signature}`;
}

export async function putObject(key, body, contentType) {
    const res = await r2Request({ method: "PUT", key, body, contentType });
    if (!res.ok) throw new Error(`R2 PUT ${key} failed: ${res.status} ${await res.text().catch(() => "")}`);
    return key;
}

/** Keys under a prefix, oldest first by key (our keys are timestamp-led). */
export async function listKeys(prefix, max = 1000) {
    const res = await r2Request({
        method: "GET", key: "",
        query: { "list-type": "2", prefix, "max-keys": String(max) },
    });
    if (!res.ok) throw new Error(`R2 LIST failed: ${res.status}`);
    const xml = await res.text();
    // The response is small and rigidly shaped; a regex is adequate and
    // avoids pulling an XML parser into the bundle.
    return [...xml.matchAll(/<Key>([^<]+)<\/Key>/g)].map((m) => m[1]).sort();
}

export async function deleteObject(key) {
    const res = await r2Request({ method: "DELETE", key });
    // 204 on success, 404 if it is already gone — both are fine.
    if (!res.ok && res.status !== 404) throw new Error(`R2 DELETE ${key} failed: ${res.status}`);
    return key;
}

/**
 * Keep only the newest `keep` report bundles under REPORT_PREFIX; delete the rest.
 *
 * Reports are stored as `reports/<sortable-stamp>_<runId>/<file>`, so grouping
 * by the second path segment gives one group per report and sorting those
 * groups by name is chronological.
 *
 * SAFETY. This function deletes. Two guards, both deliberate:
 *   - every key is re-checked against REPORT_PREFIX immediately before the
 *     delete call, so a malformed listing can never reach another prefix.
 *     The same bucket holds the NSV survey videos under `nsv/`, and those are
 *     irreplaceable.
 *   - a ceiling on deletions per invocation, so a bad prefix or a listing bug
 *     costs a handful of objects rather than the bucket.
 */
export const REPORT_PREFIX = "reports/";
const MAX_DELETES_PER_RUN = 60;

export async function pruneReports(keep = 10) {
    const keys = await listKeys(REPORT_PREFIX);
    const groups = new Map();
    for (const k of keys) {
        if (!k.startsWith(REPORT_PREFIX)) continue;          // guard 1a
        const folder = k.slice(REPORT_PREFIX.length).split("/")[0];
        if (!folder) continue;
        if (!groups.has(folder)) groups.set(folder, []);
        groups.get(folder).push(k);
    }
    const ordered = [...groups.keys()].sort();               // timestamp-led = chronological
    const drop = ordered.slice(0, Math.max(0, ordered.length - keep));

    const deleted = [];
    for (const folder of drop) {
        for (const k of groups.get(folder)) {
            if (!k.startsWith(REPORT_PREFIX)) continue;      // guard 1b, right before the call
            if (deleted.length >= MAX_DELETES_PER_RUN) {
                return { kept: ordered.length - drop.length, deleted, truncated: true };
            }
            try { await deleteObject(k); deleted.push(k); } catch { /* leave it for next time */ }
        }
    }
    return { kept: Math.min(ordered.length, keep), deleted, truncated: false };
}
