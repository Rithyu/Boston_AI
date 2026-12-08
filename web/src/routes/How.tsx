// HOW IT WORKS: the visualizer (Review Phase 2 Step 5). Every chapter is driven by the selected recorded run, not by
// mock data: one plain paragraph, one interactive visual, the real row or message behind it, and the file that does it.
// Ten chapters, in pipeline order; each links to the next.
import { useRef } from "react";
import { Link, useParams } from "react-router";
import { useApi, type How } from "../lib/api";
import { useReveal } from "../lib/motion";
import { useRun } from "../lib/run";
import { Empty, ErrorPanel, Hero, Loading } from "../components/ui";
import Why from "../how/Why";
import Loops from "../how/Loops";
import Triage from "../how/Triage";
import Follow from "../how/Follow";
import Perception from "../how/Perception";
import Trigger from "../how/Trigger";
import Reason from "../how/Reason";
import Memory from "../how/Memory";
import Across from "../how/Across";
import Edge from "../how/Edge";

const CHAPTERS = [
  { n: 1, slug: "why", short: "WHY", title: "Why this design", lede:
    "Cameras make frames faster than a vision-language model can read them. Sending every frame means the answers fall further behind every second. Try your own numbers: the results are calculated, the defaults are measured." },
  { n: 2, slug: "loops", short: "TWO LOOPS", title: "The two loops", lede:
    "A fast loop sees every frame and only applies cheap rules; a slow loop asks a model about the few events the router picks. They talk through bounded queues, so the slow side can never stall the cameras. This is the recorded bus log of the run, replayed." },
  { n: 3, slug: "perception", short: "PERCEPTION", title: "Perception", lede:
    "Every frame goes through the detector, which draws boxes and says how sure it is; the tracker joins boxes across frames into tracks with ids. What comes out is a SceneState: every track on one camera at one instant." },
  { n: 4, slug: "trigger", short: "TRIGGER", title: "Trigger", lede:
    "Four cheap rules watch the tracks of each camera and fire an event candidate when something changes: a track appears, disappears, crosses into a zone, or stays still. No model is involved." },
  { n: 5, slug: "triage", short: "TRIAGE", title: "Triage", lede:
    "Candidates arrive faster than the model answers, so the Router decides which ones earn a call and records a reason for every one it skips. Every candidate is stored and scored either way." },
  { n: 6, slug: "reason", short: "REASONER", title: "Reasoner and Verifier", lede:
    "For an event the Router sends, the Reasoner shows a few frames to a vision-language model and keeps its reply word for word. The Verifier then checks each claim in the reply against the recorded tracks, without asking any model." },
  { n: 7, slug: "memory", short: "MEMORY", title: "Memory and Chat", lede:
    "Memory writes every message to one SQLite database. The chat turns a question into filters and SQL, and answers only from the rows that come back. When no row matches, it says so." },
  { n: 8, slug: "across", short: "ACROSS", title: "Across cameras", lede:
    "Each camera tracks on its own, so one person gets a new id in every view. The correlator links a departure on one camera to an arrival on another when the walk between them is plausible. The link always stays tentative." },
  { n: 9, slug: "edge", short: "EDGE / CLOUD", title: "Edge vs cloud", lede:
    "The model can run next to the cameras or in the cloud. On one machine, the detector and the model compete for the same hardware. These are the measured readings on this machine, and what was not measured." },
  { n: 10, slug: "follow", short: "FOLLOW", title: "Follow one event", lede:
    "One event from the run, hop by hop: the frame, the rule that fired, the routing decision, the model's answer and the Verifier's check, with the measured time between hops and the stored message behind each one." },
];

export default function HowScreen() {
  const { api } = useRun();
  const { chapter } = useParams();
  const how = useApi<How>(api("/how"));
  const ch = CHAPTERS.find((c) => c.slug === chapter) ?? CHAPTERS[0];
  const at = CHAPTERS.indexOf(ch), prev = CHAPTERS[at - 1], next = CHAPTERS[at + 1];
  const ref = useRef<HTMLDivElement>(null);
  useReveal(ref, `${ch.slug}-${!!how.data}`);

  if (chapter && !CHAPTERS.some((c) => c.slug === chapter))
    return <Empty title="CHAPTER NOT FOUND">There is no chapter "{chapter}". <Link className="glow" to="/how">Start at chapter 1 ▸</Link></Empty>;

  return (
    <div ref={ref}>
      <Hero stage={`STAGE 6 · HOW IT WORKS · CHAPTER ${ch.n}`} glow={`${String(ch.n).padStart(2, "0")}`} title={ch.title}>{ch.lede}</Hero>
      <nav className="tabs chapters" aria-label="Chapters">
        {CHAPTERS.map((c) => (
          <Link key={c.slug} to={`/how/${c.slug}`} role="tab" aria-selected={c.slug === ch.slug} className={c.slug === ch.slug ? "on" : ""}>
            {String(c.n).padStart(2, "0")} {c.short}</Link>))}
      </nav>
      {how.error ? <ErrorPanel error={how.error} /> : !how.data ? <Loading what="LOADING THE RECORDED RUN" /> : <>
        {ch.slug === "why" && <Why how={how.data} />}
        {ch.slug === "loops" && <Loops how={how.data} />}
        {ch.slug === "triage" && <Triage how={how.data} />}
        {ch.slug === "perception" && <Perception how={how.data} />}
        {ch.slug === "trigger" && <Trigger />}
        {ch.slug === "reason" && <Reason how={how.data} />}
        {ch.slug === "memory" && <Memory />}
        {ch.slug === "across" && <Across />}
        {ch.slug === "edge" && <Edge />}
        {ch.slug === "follow" && <Follow how={how.data} />}
      </>}
      <nav className="headline" style={{ marginTop: 22 }} aria-label="Next and previous chapter">
        {prev ? <Link className="btn" to={`/how/${prev.slug}`}>◀ {String(prev.n).padStart(2, "0")} {prev.title}</Link> : <span />}
        {next ? <Link className="btn-arcade" to={`/how/${next.slug}`}>{String(next.n).padStart(2, "0")} {next.title.toUpperCase()} ▶</Link> : <span />}
      </nav>
    </div>
  );
}
