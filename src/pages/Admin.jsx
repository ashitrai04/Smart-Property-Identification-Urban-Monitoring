/*
 * Admin console — who reviews which survey block, and where the copies go.
 *
 * Everything here used to be an environment variable, which meant changing a
 * reviewer needed a redeploy and somebody with Vercel access. This page edits
 * the live roster instead.
 *
 * Addresses already on file are shown masked and are never sent to the
 * browser whole: the page can confirm that clip 13 goes to the right person
 * without handing every visitor the team's personal inboxes. A masked address
 * left alone means "keep it"; typing a new one replaces it. That is why the
 * save sends the masks back untouched rather than resolving them here.
 */
import { useCallback, useEffect, useMemo, useState } from "react";
import {
    AlertTriangle, Check, KeyRound, Loader2, LogOut, Mail, Plus, RotateCcw, Save, Shield, Trash2, X,
} from "lucide-react";
import { Button, Pill } from "../components/ui";
import { ALL_CLIPS, clipLabel } from "../data/clipOwners";
import {
    changePassword, fetchRoster, login, logout, saveRoster, signedIn,
} from "../lib/adminApi";
import { rosterChanged } from "../lib/rosterClient";

/*
 * An address is one of two things in this page:
 *   { ref, masked }  one already on file — shown masked, saved by handle
 *   "typed@text"     one a person just entered — saved as written
 * Keeping them distinguishable by shape, rather than by looking for bullet
 * characters, is what stops a save from writing a mask over a real address.
 */
const isRef = (e) => !!e && typeof e === "object" && !!e.ref;
const shown = (e) => (isRef(e) ? e.masked : String(e || ""));
const wire = (e) => (isRef(e) ? e.ref : String(e || ""));
const sameEmails = (a, b) =>
    JSON.stringify((a || []).map(wire)) === JSON.stringify((b || []).map(wire));

/* ── a list of addresses, add and remove ───────────────────────────────── */
/* Split what someone typed into entries, so a pasted list becomes several. */
const splitDraft = (v) => String(v || "").split(/[,;\s]+/).map((s) => s.trim()).filter(Boolean);

/*
 * The half-typed address is held by the PARENT, not by this component.
 *
 * It used to be local state here, which meant the Save button had no idea it
 * existed: type an address, press Save without pressing Enter or +, and the
 * address was silently dropped. On a row where the old address had just been
 * removed to make way for it, the result was a reviewer with no address at
 * all and nothing on screen to say so. Lifting it up lets Save commit what
 * is in the box, which is what anyone pressing Save means.
 */
function EmailList({ emails, onChange, draft = "", onDraft, placeholder = "name@example.com", disabled }) {
    const add = () => {
        const parts = splitDraft(draft);
        if (!parts.length) return;
        onChange([...emails, ...parts]);
        onDraft("");
    };
    return (
        <div className="space-y-1">
            {emails.map((e, i) => (
                <div key={`${wire(e)}-${i}`} className="flex items-center gap-1.5">
                    <span className="mono flex-1 truncate rounded px-1.5 py-1 text-[11px]"
                          style={{ background: "var(--surface)", border: "1px solid var(--line)",
                                   color: isRef(e) ? "var(--text-dim)" : "var(--text-primary)" }}
                          title={isRef(e) ? "already on file — kept unless you remove it" : shown(e)}>
                        {shown(e)}
                    </span>
                    {!disabled && (
                        <button onClick={() => onChange(emails.filter((_, k) => k !== i))}
                                title="remove" className="shrink-0 rounded p-1 hover:bg-[var(--surface-2)]">
                            <Trash2 size={12} style={{ color: "var(--critical)" }} />
                        </button>
                    )}
                </div>
            ))}
            {!disabled && (
                <div className="flex items-center gap-1.5">
                    <input value={draft} onChange={(e) => onDraft(e.target.value)}
                           onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); add(); } }}
                           onBlur={add}
                           placeholder={placeholder}
                           className="flex-1 rounded px-1.5 py-1 text-[11px]"
                           style={{ background: "var(--surface)",
                                    border: `1px solid ${draft.trim() ? "var(--signal)" : "var(--line)"}`,
                                    color: "var(--text-primary)" }} />
                    <button onClick={add} title="add" className="shrink-0 rounded p-1 hover:bg-[var(--surface-2)]">
                        <Plus size={13} style={{ color: "var(--signal)" }} />
                    </button>
                </div>
            )}
            {!disabled && draft.trim() && (
                <p className="text-[9px]" style={{ color: "var(--signal)" }}>
                    Not added yet — press Enter, or just save and it will be included.
                </p>
            )}
        </div>
    );
}

/* ── sign in ───────────────────────────────────────────────────────────── */
function SignIn({ onDone }) {
    const [user, setUser] = useState("");
    const [pass, setPass] = useState("");
    const [busy, setBusy] = useState(false);
    const [err, setErr] = useState("");

    const go = async (e) => {
        e?.preventDefault();
        setErr(""); setBusy(true);
        try { await login(user, pass); onDone(); }
        catch (ex) { setErr(ex.message); }
        finally { setBusy(false); }
    };

    return (
        <form onSubmit={go} className="mx-auto mt-16 w-full max-w-sm rounded-lg p-5"
              style={{ background: "var(--surface)", border: "1px solid var(--line)" }}>
            <div className="mb-1 flex items-center gap-2">
                <Shield size={15} style={{ color: "var(--signal)" }} />
                <h2 className="text-[13px] font-semibold" style={{ color: "var(--text-primary)" }}>
                    Admin sign-in
                </h2>
            </div>
            <p className="mb-4 text-[10px]" style={{ color: "var(--text-dim)" }}>
                This console decides where survey reports are sent, so it is behind a login.
            </p>

            <label className="mb-2 block">
                <span className="text-[10px]" style={{ color: "var(--text-dim)" }}>Email</span>
                <input type="email" value={user} onChange={(e) => setUser(e.target.value)} autoFocus
                       className="mt-1 w-full rounded px-2 py-1.5 text-[12px]"
                       style={{ background: "var(--surface-2)", border: "1px solid var(--line)", color: "var(--text-primary)" }} />
            </label>
            <label className="mb-4 block">
                <span className="text-[10px]" style={{ color: "var(--text-dim)" }}>Password</span>
                <input type="password" value={pass} onChange={(e) => setPass(e.target.value)}
                       className="mt-1 w-full rounded px-2 py-1.5 text-[12px]"
                       style={{ background: "var(--surface-2)", border: "1px solid var(--line)", color: "var(--text-primary)" }} />
            </label>

            {err && (
                <p className="mb-3 rounded px-2 py-1.5 text-[10px]"
                   style={{ background: "var(--danger-dim)", border: "1px solid var(--danger)", color: "var(--danger)" }}>
                    {err}
                </p>
            )}
            <Button variant="primary" className="w-full" type="submit" disabled={busy || !user || !pass}>
                {busy ? <Loader2 size={13} className="animate-spin" /> : <KeyRound size={13} />}
                {busy ? "Checking…" : "Sign in"}
            </Button>
        </form>
    );
}

/* ── the console ───────────────────────────────────────────────────────── */
export default function Admin() {
    const [authed, setAuthed] = useState(signedIn());
    const [loading, setLoading] = useState(true);
    const [data, setData] = useState(null);      // server copy, for reverting
    const [clips, setClips] = useState({});
    const [admins, setAdmins] = useState([]);
    // Half-typed addresses, keyed by clip id (or "admins"). Held here so a
    // save can include whatever is still sitting in a box.
    const [drafts, setDrafts] = useState({});
    const [settings, setSettings] = useState({ dailyCap: 100, keepReports: 10 });
    const [err, setErr] = useState("");
    const [saved, setSaved] = useState(null);
    const [busy, setBusy] = useState(false);
    const [pw, setPw] = useState(null);          // password-change panel

    const load = useCallback(async () => {
        setLoading(true); setErr("");
        try {
            const j = await fetchRoster();
            setData(j);
            setClips(Object.fromEntries(ALL_CLIPS.map((c) => [c, {
                name: j.clips?.[c]?.name || "",
                emails: j.clips?.[c]?.emails || [],
            }])));
            setAdmins(j.admins || []);
            setDrafts({});
            setSettings(j.settings || { dailyCap: 100, keepReports: 10 });
        } catch (e) { setErr(e.message); }
        finally { setLoading(false); }
    }, []);

    useEffect(() => { if (authed) load(); else setLoading(false); }, [authed, load]);

    const dirty = useMemo(() => {
        if (!data) return false;
        // Text sitting in a box is an unsaved change too, or Save looks
        // disabled at the exact moment somebody has typed something.
        if (Object.values(drafts).some((v) => String(v || "").trim())) return true;
        if (!sameEmails(admins, data.admins)) return true;
        if (settings.dailyCap !== data.settings?.dailyCap) return true;
        if (settings.keepReports !== data.settings?.keepReports) return true;
        return ALL_CLIPS.some((c) =>
            (clips[c]?.name || "") !== (data.clips?.[c]?.name || "")
            || !sameEmails(clips[c]?.emails, data.clips?.[c]?.emails));
    }, [clips, admins, settings, data, drafts]);

    const save = async () => {
        setBusy(true); setErr(""); setSaved(null);
        try {
            /* Anything still in an input counts as entered. Dropping it was
               how an address typed but not confirmed disappeared on save. */
            const withDraft = (list, key) => [...(list || []).map(wire), ...splitDraft(drafts[key])];
            const payload = {
                clips: Object.fromEntries(Object.entries(clips).map(([c, v]) =>
                    [c, { name: v.name, emails: withDraft(v.emails, c) }])),
                admins: withDraft(admins, "admins"),
                settings,
            };
            const j = await saveRoster(payload);
            setSaved(j.changes?.length ? j.changes : ["No effective change."]);
            rosterChanged();   // other open panels pick the new assignment up at once
            await load();
        } catch (e) { setErr(e.message); }
        finally { setBusy(false); }
    };

    const assignedCount = ALL_CLIPS.filter((c) => (clips[c]?.emails || []).length).length;

    if (!authed) return <div className="p-5"><SignIn onDone={() => setAuthed(true)} /></div>;

    return (
        <div className="mx-auto max-w-6xl p-5">
            {/* header */}
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                <div>
                    <h1 className="flex items-center gap-2 text-[15px] font-semibold"
                        style={{ color: "var(--text-primary)" }}>
                        <Shield size={16} style={{ color: "var(--signal)" }} /> Survey administration
                    </h1>
                    <p className="text-[10px]" style={{ color: "var(--text-dim)" }}>
                        Who reviews each block, who is copied, and how much the platform may send.
                        {data?.updated && (
                            <> Last changed {new Date(data.updated).toLocaleString("en-IN")}
                               {data.updatedBy ? ` by ${data.updatedBy}` : ""}.</>
                        )}
                        {data?.source === "environment" && " Nothing saved yet — showing the deployed defaults."}
                    </p>
                </div>
                <div className="flex items-center gap-1.5">
                    <Pill colour="var(--signal)" mono>{assignedCount}/24 assigned</Pill>
                    <Button onClick={() => setPw(pw ? null : { current: "", next: "" })}>
                        <KeyRound size={12} /> Password
                    </Button>
                    <Button onClick={() => { logout(); setAuthed(false); }}><LogOut size={12} /> Sign out</Button>
                </div>
            </div>

            {err && (
                <p className="mb-3 rounded px-2 py-1.5 text-[11px]"
                   style={{ background: "var(--danger-dim)", border: "1px solid var(--danger)", color: "var(--danger)" }}>
                    {err}
                </p>
            )}

            {saved && (
                <div className="mb-3 rounded px-2 py-1.5 text-[11px]"
                     style={{ background: "var(--ok-dim)", border: "1px solid var(--ok)" }}>
                    <div className="flex items-center gap-1.5" style={{ color: "var(--ok)" }}>
                        <Check size={12} /> Saved. The admin address has been notified of the change.
                    </div>
                    <ul className="mt-1 list-disc pl-5" style={{ color: "var(--text-dim)" }}>
                        {saved.map((l, i) => <li key={i}>{l}</li>)}
                    </ul>
                </div>
            )}

            {pw && <PasswordPanel state={pw} setState={setPw} />}

            {loading ? (
                <p className="text-[11px]" style={{ color: "var(--text-dim)" }}>
                    <Loader2 size={12} className="mr-1 inline animate-spin" /> Loading the roster…
                </p>
            ) : (
                <div className="grid gap-4 lg:grid-cols-[1fr_300px]">
                    {/* ── clip table ── */}
                    <div className="overflow-hidden rounded-lg"
                         style={{ background: "var(--surface)", border: "1px solid var(--line)" }}>
                        <div className="flex items-center justify-between border-b px-3 py-2"
                             style={{ borderColor: "var(--line)" }}>
                            <span className="text-[11px] font-semibold" style={{ color: "var(--text-primary)" }}>
                                Ongole survey blocks
                            </span>
                            <span className="text-[10px]" style={{ color: "var(--text-mute)" }}>
                                a block with no address sends to the admin alone
                            </span>
                        </div>
                        <div className="max-h-[62vh] overflow-y-auto">
                            <table className="w-full text-left">
                                <thead className="sticky top-0 z-10" style={{ background: "var(--surface-2)" }}>
                                    <tr>
                                        {["Block", "Reviewer", "Report goes to"].map((h, i) => (
                                            <th key={h} className="px-3 py-1.5 text-[9px] font-semibold uppercase tracking-wide"
                                                style={{ color: "var(--text-mute)", width: i === 0 ? "80px" : i === 1 ? "190px" : "auto" }}>
                                                {h}
                                            </th>
                                        ))}
                                    </tr>
                                </thead>
                                <tbody>
                                    {ALL_CLIPS.map((c) => {
                                        const row = clips[c] || { name: "", emails: [] };
                                        const has = row.emails.length > 0;
                                        return (
                                            <tr key={c} className="border-t align-top" style={{ borderColor: "var(--line)" }}>
                                                <td className="px-3 py-2">
                                                    <span className="mono text-[11px]"
                                                          style={{ color: has ? "var(--signal)" : "var(--text-dim)" }}>
                                                        {clipLabel(c)}
                                                    </span>
                                                </td>
                                                <td className="px-3 py-2">
                                                    <input value={row.name} placeholder="unassigned"
                                                           onChange={(e) => setClips({ ...clips, [c]: { ...row, name: e.target.value } })}
                                                           className="w-full rounded px-1.5 py-1 text-[11px]"
                                                           style={{ background: "var(--surface-2)", border: "1px solid var(--line)",
                                                                    color: "var(--text-primary)" }} />
                                                </td>
                                                <td className="px-3 py-2">
                                                    <EmailList emails={row.emails}
                                                               draft={drafts[c] || ""}
                                                               onDraft={(v) => setDrafts((d) => ({ ...d, [c]: v }))}
                                                               onChange={(emails) => setClips({ ...clips, [c]: { ...row, emails } })} />
                                                </td>
                                            </tr>
                                        );
                                    })}
                                </tbody>
                            </table>
                        </div>
                    </div>

                    {/* ── side column ── */}
                    <div className="space-y-4">
                        <div className="rounded-lg p-3" style={{ background: "var(--surface)", border: "1px solid var(--line)" }}>
                            <div className="mb-1 flex items-center gap-1.5">
                                <Mail size={12} style={{ color: "var(--signal)" }} />
                                <span className="text-[11px] font-semibold" style={{ color: "var(--text-primary)" }}>
                                    Admin copy list
                                </span>
                            </div>
                            <p className="mb-2 text-[10px]" style={{ color: "var(--text-dim)" }}>
                                Copied on every report, and told whenever this page is changed. Add as many as
                                you need — at least one is required.
                            </p>
                            <EmailList emails={admins} onChange={setAdmins}
                                       draft={drafts.admins || ""}
                                       onDraft={(v) => setDrafts((d) => ({ ...d, admins: v }))}
                                       placeholder="admin@yantrikaran.com" />
                        </div>

                        <div className="space-y-2 rounded-lg p-3"
                             style={{ background: "var(--surface)", border: "1px solid var(--line)" }}>
                            <span className="text-[11px] font-semibold" style={{ color: "var(--text-primary)" }}>
                                Limits
                            </span>
                            <label className="block">
                                <div className="flex items-center justify-between text-[10px]" style={{ color: "var(--text-dim)" }}>
                                    <span>Reports mailed per day</span>
                                    <span className="mono">{settings.dailyCap}</span>
                                </div>
                                <input type="range" min="1" max="500" step="1" value={settings.dailyCap}
                                       onChange={(e) => setSettings({ ...settings, dailyCap: +e.target.value })}
                                       className="w-full accent-[var(--accent)]" />
                                <span className="text-[9px]" style={{ color: "var(--text-mute)" }}>
                                    A ceiling, not a target. It bounds the damage if the send endpoint is ever abused.
                                </span>
                            </label>
                            <label className="block">
                                <div className="flex items-center justify-between text-[10px]" style={{ color: "var(--text-dim)" }}>
                                    <span>Reports kept in storage</span>
                                    <span className="mono">{settings.keepReports}</span>
                                </div>
                                <input type="range" min="1" max="100" step="1" value={settings.keepReports}
                                       onChange={(e) => setSettings({ ...settings, keepReports: +e.target.value })}
                                       className="w-full accent-[var(--accent)]" />
                                <span className="text-[9px]" style={{ color: "var(--text-mute)" }}>
                                    Older bundles are deleted after each send. Attached copies in inboxes are unaffected.
                                </span>
                            </label>
                        </div>

                        <div className="rounded-lg p-3 text-[10px]"
                             style={{ background: "var(--surface-2)", border: "1px solid var(--line)", color: "var(--text-dim)" }}>
                            <AlertTriangle size={11} className="mr-1 inline" style={{ color: "var(--warn)" }} />
                            Addresses already saved are shown masked and are never sent to this page in full.
                            Leave one alone to keep it; remove it to drop it; type a new one to add it.
                        </div>

                        <div className="flex gap-1.5">
                            <Button className="flex-1" onClick={load} disabled={busy || !dirty}>
                                <RotateCcw size={12} /> Revert
                            </Button>
                            <Button variant="primary" className="flex-1" onClick={save} disabled={busy || !dirty}>
                                {busy ? <Loader2 size={12} className="animate-spin" /> : <Save size={12} />}
                                {busy ? "Saving…" : dirty ? "Save changes" : "Saved"}
                            </Button>
                        </div>
                    </div>
                </div>
            )}
        </div>
    );
}

/* ── password rotation ─────────────────────────────────────────────────── */
function PasswordPanel({ state, setState }) {
    const [out, setOut] = useState(null);
    const [err, setErr] = useState("");
    const [busy, setBusy] = useState(false);

    const go = async () => {
        setBusy(true); setErr(""); setOut(null);
        try { setOut(await changePassword(state.current, state.next)); }
        catch (e) { setErr(e.message); }
        finally { setBusy(false); }
    };

    return (
        <div className="mb-4 rounded-lg p-3" style={{ background: "var(--surface)", border: "1px solid var(--line)" }}>
            <div className="mb-2 flex items-center justify-between">
                <span className="text-[11px] font-semibold" style={{ color: "var(--text-primary)" }}>
                    Change the admin password
                </span>
                <button onClick={() => setState(null)} className="rounded p-1 hover:bg-[var(--surface-2)]">
                    <X size={13} style={{ color: "var(--text-dim)" }} />
                </button>
            </div>
            <div className="grid gap-2 sm:grid-cols-[1fr_1fr_auto]">
                <input type="password" placeholder="current password" value={state.current}
                       onChange={(e) => setState({ ...state, current: e.target.value })}
                       className="rounded px-2 py-1.5 text-[11px]"
                       style={{ background: "var(--surface-2)", border: "1px solid var(--line)", color: "var(--text-primary)" }} />
                <input type="password" placeholder="new password (10+ characters)" value={state.next}
                       onChange={(e) => setState({ ...state, next: e.target.value })}
                       className="rounded px-2 py-1.5 text-[11px]"
                       style={{ background: "var(--surface-2)", border: "1px solid var(--line)", color: "var(--text-primary)" }} />
                <Button onClick={go} disabled={busy || !state.current || state.next.length < 10}>
                    {busy ? <Loader2 size={12} className="animate-spin" /> : <KeyRound size={12} />} Generate
                </Button>
            </div>
            {err && <p className="mt-2 text-[10px]" style={{ color: "var(--danger)" }}>{err}</p>}
            {out?.hash && (
                <div className="mt-2 space-y-1 rounded p-2"
                     style={{ background: "var(--surface-2)", border: "1px solid var(--line)" }}>
                    <p className="text-[10px]" style={{ color: "var(--text-dim)" }}>
                        {out.note}
                    </p>
                    <code className="mono block break-all rounded px-1.5 py-1 text-[10px]"
                          style={{ background: "var(--surface)", color: "var(--signal)" }}>
                        {out.hash}
                    </code>
                    <button onClick={() => navigator.clipboard?.writeText(out.hash)}
                            className="text-[10px] underline" style={{ color: "var(--text-dim)" }}>
                        copy
                    </button>
                </div>
            )}
        </div>
    );
}
