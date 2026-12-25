#!/usr/bin/env python3
"""
edit.py - raw talking clip in, captioned vertical Reel out.

  1. transcribes the speech on this machine (nothing is uploaded)
  2. cuts dead air and spoken fillers (um, uh, er)
  3. reframes to 1080x1920 with a small punch-in on alternate cuts
  4. burns in word-by-word captions inside the Reels safe zone
  5. puts the hook card on screen from the first frame
  6. levels the audio to about -14 LUFS
  7. checks its own output and writes a review sheet

Usage
  python3 edit.py raw.mov --out out/ --hook "Search your own name"
  python3 edit.py raw.mov --out out/ --script script.txt    # fixes spellings
  python3 edit.py raw.mov --out out/ --captions fixed.json  # re-render after edits
  python3 edit.py raw.mov --out out/ --keep-pauses          # captions only

Needs ffmpeg with libass, and: pip install sherpa-onnx numpy
The speech model (about 480 MB) comes down once with: python3 edit.py --get-model
"""

import argparse
import difflib
import json
import os
import re
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL_NAME = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
MODEL_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
             + MODEL_NAME + ".tar.bz2")
MODEL_HOME = Path(os.environ.get("IG_EDIT_MODELS", Path.home() / ".cache" / "ig-edit"))

W, H, FPS, SR = 1080, 1920, 30, 16000
SAFE_TOP, SAFE_BOTTOM, SAFE_SIDE = 270, 670, 65   # 14% / 35% / 6% of the frame
CAPTION_Y, HOOK_Y = 1130, 400                     # centre lines
FONT, CAPTION_SIZE, HOOK_SIZE = "Geist", 86, 88
FILLERS = {"um", "umm", "uh", "uhh", "uhm", "er", "erm", "hmm", "mm"}
MIN_SILENCE, PAD = 0.40, 0.12                     # seconds
HOOK_SECONDS = 3.0


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        sys.exit(f"{cmd[0]} failed:\n{p.stderr[-1500:]}")
    return p


def get_model():
    d = MODEL_HOME / MODEL_NAME
    if (d / "tokens.txt").exists():
        return d
    MODEL_HOME.mkdir(parents=True, exist_ok=True)
    tmp = MODEL_HOME / "model.tar.bz2"
    print("downloading the speech model, once ...", file=sys.stderr)
    urllib.request.urlretrieve(MODEL_URL, tmp)
    with tarfile.open(tmp) as t:
        t.extractall(MODEL_HOME, filter="data")
    tmp.unlink()
    return d


def load_audio(path):
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR),
                        "-f", "f32le", "-"], capture_output=True)
    if p.returncode or not p.stdout:
        sys.exit("no readable audio track in " + str(path))
    return np.frombuffer(p.stdout, dtype=np.float32)


def silences(audio, min_len=MIN_SILENCE):
    """Quiet stretches, judged against this clip's own speech and room noise."""
    hop = SR // 100
    n = len(audio) // hop
    rms = np.sqrt((audio[:n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12)
    db = 20 * np.log10(np.convolve(rms, np.ones(3) / 3, "same") + 1e-9)
    speech, floor = np.percentile(db, 90), np.percentile(db, 5)
    quiet = db < min(max(floor + 8, speech - 38), speech - 18)
    out, start = [], None
    for i, q in enumerate(list(quiet) + [False]):
        if q and start is None:
            start = i
        elif not q and start is not None:
            if (i - start) / 100 >= min_len:
                out.append((start / 100, i / 100))
            start = None
    return out


def transcribe(audio, quiet):
    """[{w, s, e}] with times in seconds. Splits long clips at a pause."""
    import sherpa_onnx
    d = get_model()
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(d / "encoder.int8.onnx"), decoder=str(d / "decoder.int8.onnx"),
        joiner=str(d / "joiner.int8.onnx"), tokens=str(d / "tokens.txt"),
        num_threads=os.cpu_count() or 2, model_type="nemo_transducer")
    total, edges = len(audio) / SR, [0.0]
    while total - edges[-1] > 30:
        lo = edges[-1]
        mids = [(a + b) / 2 for a, b in quiet if lo + 5 < (a + b) / 2 < lo + 30]
        edges.append(mids[-1] if mids else lo + 30)
    edges.append(total)
    words = []
    for a, b in zip(edges, edges[1:]):
        st = rec.create_stream()
        st.accept_waveform(SR, audio[int(a * SR):int(b * SR)])
        rec.decode_stream(st)
        r = st.result
        for tok, t in zip(r.tokens, r.timestamps):
            new = tok.startswith((" ", "\u2581"))
            tok = tok.strip(" \u2581")
            if new or not words or words[-1]["s"] < a:
                words.append({"w": tok, "s": a + t})
            else:
                words[-1]["w"] += tok
    return snap([{"w": w["w"], "s": w["s"]} for w in words if w["w"]], quiet)


def snap(words, quiet):
    """The model's times drift by a few tenths. Move any word that starts in
    silence to the speech it belongs to, so no caption is lost at a cut."""
    for i, w in enumerate(words):
        for a, b in quiet:
            if a <= w["s"] < b:
                if w["s"] - a < b - w["s"] and i and words[i - 1]["s"] < a:
                    prev = words[i - 1]["s"]
                    w["s"] = max(a - 0.25, prev + (a - prev) / 2)
                else:
                    w["s"] = b
    for i, w in enumerate(words):
        if i and w["s"] < words[i - 1]["s"]:
            w["s"] = words[i - 1]["s"] + 0.01
    for i, w in enumerate(words):
        nxt = words[i + 1]["s"] if i + 1 < len(words) else float("inf")
        stops = [a for a, _ in quiet if a > w["s"]]
        end = min([nxt, w["s"] + 1.2] + stops[:1])
        w["s"], w["e"] = round(w["s"], 3), round(max(end, w["s"] + 0.01), 3)
    return words


def fix_names(words, names):
    """Correct near misses on local place and brand names."""
    fixed = []
    for w in words:
        core = w["w"].strip(".,?!")
        if len(core) < 6 or not core[0].isupper() or core in names:
            continue
        hit = difflib.get_close_matches(core, names, 1, 0.8)
        if hit:
            fixed.append(f"{core} to {hit[0]}")
            w["w"] = w["w"].replace(core, hit[0])
    return fixed


def norm(w):
    return re.sub(r"[^a-z0-9']", "", w.lower())


def fix_from_script(words, script, quiet):
    """Take the script's spelling where the transcript sounds like it.

    Only near matches change. Anything the speaker said differently is kept as
    spoken and returned for a person to look at.
    """
    target = script.split()
    a, b = [norm(w["w"]) for w in words], [norm(t) for t in target]
    out, odd = [], []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        said, meant = words[i1:i2], target[j1:j2]
        if op == "equal":
            out += [dict(w, w=t) for w, t in zip(said, meant)]
        elif op == "replace" and difflib.SequenceMatcher(
                None, "".join(a[i1:i2]), "".join(b[j1:j2])).ratio() >= 0.6:
            s, e = said[0]["s"], said[-1]["e"]
            step = (e - s) / len(meant)
            same = len(said) == len(meant)
            out += [{"w": t, "s": said[k]["s"] if same else round(s + k * step, 3),
                     "e": said[k]["e"] if same else round(s + (k + 1) * step, 3)}
                    for k, t in enumerate(meant)]
        else:
            # An "uh" beside a pause is often heard as "a". The script says it is not a word.
            if not meant and len(said) == 1 and a[i1] in {"a", "ah", "oh"} and any(
                    q - 0.3 < said[0]["s"] < z + 0.3 for q, z in quiet):
                said = [dict(said[0], w="uh")]
                a[i1] = "uh"
            out += said
            if any(x not in FILLERS for x in a[i1:i2]) or meant:
                odd.append({"at": said[0]["s"] if said else (out[-1]["e"] if out else 0),
                            "said": " ".join(w["w"] for w in said), "script": " ".join(meant)})
    return out, odd


def keep_ranges(words, quiet, total, keep_pauses):
    """Source ranges to keep, snapped to frames so picture and sound stay locked."""
    drops = []
    if not keep_pauses:
        for a, b in quiet:
            lead = 0 if a <= 0.02 else PAD
            tail = 0 if b >= total - 0.02 else PAD
            drops.append((a + lead, b - tail))
    for i, w in enumerate(words):
        if norm(w["w"]) in FILLERS:
            end = words[i + 1]["s"] - 0.03 if i + 1 < len(words) else w["e"]
            drops.append((max(0, w["s"] - 0.03), min(end, w["e"] + 0.15)))
    keep, pos = [], 0.0
    for a, b in sorted(drops):
        if a - pos >= 0.15:
            keep.append((pos, a))
        pos = max(pos, b)
    if total - pos >= 0.15:
        keep.append((pos, total))
    snapped = [(round(a * FPS) / FPS, round(b * FPS) / FPS) for a, b in keep]
    return [(a, b) for a, b in snapped if b > a]


def retime(words, keep):
    def at(t):
        base = 0.0
        for a, b in keep:
            if t < b:
                return base + max(t, a) - a
            base += b - a
        return base
    out = [{"w": w["w"], "s": round(at(w["s"]), 3), "e": round(at(w["e"]), 3)}
           for w in words if norm(w["w"]) not in FILLERS]
    return out, sum(b - a for a, b in keep)


def chunk(words, max_words=4, max_chars=19):
    chunks, cur = [], []
    for w in words:
        text = " ".join(x["w"] for x in cur + [w])
        if cur and (len(cur) >= max_words or len(text) > max_chars or w["s"] - cur[-1]["e"] > 0.5
                    or cur[-1]["w"][-1] in ".?!,"):
            chunks.append(cur)
            cur = []
        cur.append(w)
    return chunks + [cur] if cur else chunks


def caption_end(chunks, i, total):
    """Hold a caption a moment after the last word, never over the next one."""
    limit = chunks[i + 1][0]["s"] if i + 1 < len(chunks) else total
    return min(chunks[i][-1]["e"] + 0.25, limit)


def ts(t):
    cs = max(0, round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02}:{cs // 100 % 60:02}.{cs % 100:02}"


def bgr(hexcol):
    h = hexcol.lstrip("#")
    return f"&H00{h[4:6]}{h[2:4]}{h[0:2]}".upper()


def esc(s):
    return s.replace("\\", "").replace("{", "(").replace("}", ")")


def write_ass(path, chunks, hook, total, ink, paper, accent):
    a, p = bgr(accent), bgr(paper)
    style = ("Style: {n},{f},{s},{p},{p},{i},{i},-1,0,0,0,100,100,0,0,3,{o},0,5,{m},{m},0,1")
    lines = ["[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}",
             "WrapStyle: 0", "ScaledBorderAndShadow: yes", "", "[V4+ Styles]",
             "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,"
             "Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,"
             "Alignment,MarginL,MarginR,MarginV,Encoding",
             style.format(n="Cap", f=FONT, s=CAPTION_SIZE, p=p, i=bgr(ink), o=18, m=SAFE_SIDE + 25),
             style.format(n="Hook", f=FONT, s=HOOK_SIZE, p=bgr(ink), i=p, o=22, m=SAFE_SIDE + 25),
             "", "[Events]", "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text"]
    if hook:
        lines.append(f"Dialogue: 1,{ts(0)},{ts(min(HOOK_SECONDS, total))},Hook,,0,0,0,,"
                     f"{{\\pos({W // 2},{HOOK_Y})}}{esc(hook)}")
    for ci, c in enumerate(chunks):
        end = caption_end(chunks, ci, total)
        for i, w in enumerate(c):
            stop = c[i + 1]["s"] if i + 1 < len(c) else end
            if stop <= w["s"]:
                continue
            text = " ".join(f"{{\\c{a}&}}{esc(x['w'])}{{\\c{p}&}}" if k == i else esc(x["w"])
                            for k, x in enumerate(c))
            lines.append(f"Dialogue: 0,{ts(w['s'])},{ts(stop)},Cap,,0,0,0,,"
                         f"{{\\pos({W // 2},{CAPTION_Y})}}{text}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_srt(path, chunks, total):
    def s(t):
        ms = round(t * 1000)
        return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"
    rows = []
    for i, c in enumerate(chunks):
        end = caption_end(chunks, i, total)
        rows.append(f"{i + 1}\n{s(c[0]['s'])} --> {s(end)}\n{' '.join(x['w'] for x in c)}\n")
    path.write_text("\n".join(rows), encoding="utf-8")


def loudness(path):
    err = run(["ffmpeg", "-hide_banner", "-i", str(path), "-vn", "-af",
               "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"]).stderr
    return json.loads(err[err.rindex("{"):err.rindex("}") + 1])


def render(src, keep, ass, out, zoom, focus):
    parts, n = [], len(keep)
    for i, (a, b) in enumerate(keep):
        z = zoom if i % 2 else 1.0
        w, h = round(W * z / 2) * 2, round(H * z / 2) * 2
        d = b - a
        parts.append(f"[0:v]fps={FPS},trim={a:.4f}:{b:.4f},setpts=PTS-STARTPTS,"
                     f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,"
                     f"crop={W}:{H}:(iw-ow)*{focus}:(ih-oh)*0.4,setsar=1,format=yuv420p[v{i}]")
        parts.append(f"[0:a]atrim={a:.4f}:{b:.4f},asetpts=PTS-STARTPTS,aresample=48000,"
                     f"aformat=channel_layouts=stereo,afade=t=in:d=0.01,"
                     f"afade=t=out:st={max(0, d - 0.01):.4f}:d=0.01[a{i}]")
    parts.append("".join(f"[v{i}][a{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=1[v][araw]")
    plain = out.with_name("_uncaptioned.mp4")
    graph = out.with_name("_graph.txt")
    graph.write_text(";\n".join(parts))
    run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-filter_complex_script", str(graph),
         "-map", "[v]", "-map", "[araw]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "14",
         "-c:a", "pcm_s16le", "-f", "matroska", str(plain)])
    m = loudness(plain)
    level = ("loudnorm=I=-14:TP=-1.5:LRA=11:linear=true"
             f":measured_I={m['input_i']}:measured_TP={m['input_tp']}"
             f":measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}"
             f":offset={m['target_offset']},aresample=48000")
    # Run from the output folder so no path needs escaping inside the filter.
    fonts = out.parent / "_fonts"
    fonts.mkdir(exist_ok=True)
    for f in (HERE / "fonts").glob("*.ttf"):
        (fonts / f.name).write_bytes(f.read_bytes())
    p = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", plain.name, "-vf",
                        f"ass={ass.name}:fontsdir=_fonts", "-af", level, "-c:v", "libx264",
                        "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p", "-c:a", "aac",
                        "-b:a", "192k", "-movflags", "+faststart", out.name],
                       cwd=out.parent, capture_output=True, text=True)
    if p.returncode:
        sys.exit(p.stderr[-1500:])
    for f in fonts.iterdir():
        f.unlink()
    fonts.rmdir()
    plain.unlink()
    graph.unlink()


def probe(path):
    return json.loads(run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json",
                           str(path)]).stdout)


def check(out, chunks, hook, total):
    """What a watchdog should refuse to pass."""
    info = probe(out)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next(s for s in info["streams"] if s["codec_type"] == "audio")
    lufs = float(loudness(out)["input_i"])
    drift = abs(float(v["duration"]) - float(a["duration"]))
    shown = [(" ".join(w["w"] for w in c), caption_end(chunks, i, total) - c[0]["s"])
             for i, c in enumerate(chunks)]
    fast = [t for t, d in shown if len(t) / max(0.01, d) > 32]
    return [
        ("frame is 1080x1920", (v["width"], v["height"]) == (W, H), f"{v['width']}x{v['height']}"),
        ("length is 7 to 90 seconds", 7 <= total <= 90, f"{total:.1f}s"),
        ("picture and sound end together", drift < 0.1, f"{drift:.3f}s apart"),
        ("loudness near -14 LUFS", abs(lufs + 14) <= 1.5, f"{lufs:.1f} LUFS"),
        ("speech starts in the first second", bool(chunks) and chunks[0][0]["s"] < 1,
         f"{chunks[0][0]['s']:.2f}s" if chunks else "no speech"),
        ("hook card is six words or fewer", bool(hook) and len(hook.split()) <= 6, hook or "none"),
        ("captions stay long enough to read", not fast,
         "too fast: " + "; ".join(fast) if fast else "all fine"),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?")
    ap.add_argument("--out", default="out")
    ap.add_argument("--hook", default="")
    ap.add_argument("--script", help="what was meant to be said, used to fix spellings")
    ap.add_argument("--captions", help="an edited words.json, used instead of transcribing")
    ap.add_argument("--keep-pauses", action="store_true")
    ap.add_argument("--zoom", type=float, default=1.06)
    ap.add_argument("--focus", type=float, default=0.5, help="0 left, 1 right, for wide clips")
    ap.add_argument("--ink", default="#1a1917")
    ap.add_argument("--paper", default="#f6f3ee")
    ap.add_argument("--accent", default="#ff7a4d")
    ap.add_argument("--get-model", action="store_true")
    args = ap.parse_args()
    if args.get_model:
        print(get_model())
        return 0
    if not args.video:
        ap.error("give it a video")
    src, outdir = Path(args.video).resolve(), Path(args.out).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    audio = load_audio(src)
    total_in = len(audio) / SR
    quiet = silences(audio)
    if args.captions:
        words = json.loads(Path(args.captions).read_text())
        if words and words[-1]["s"] >= total_in:
            sys.exit("those captions are longer than this video. Is it the right raw clip?")
    else:
        words = transcribe(audio, quiet)
    names = [n.strip() for n in (HERE / "names.txt").read_text().splitlines() if n.strip()]
    odd, fixed = [], [] if args.captions else fix_names(words, names)
    if args.script:
        words, odd = fix_from_script(words, Path(args.script).read_text(), quiet)
    if not words:
        sys.exit("no speech found")
    (outdir / "words.json").write_text(json.dumps(words, indent=1, ensure_ascii=False))

    keep = keep_ranges(words, quiet, total_in, args.keep_pauses)
    timed, total = retime(words, keep)
    chunks = chunk(timed)
    write_ass(outdir / "captions.ass", chunks, args.hook, total, args.ink, args.paper, args.accent)
    write_srt(outdir / "captions.srt", chunks, total)
    reel = outdir / "reel.mp4"
    render(src, keep, outdir / "captions.ass", reel, args.zoom, args.focus)
    run(["ffmpeg", "-y", "-v", "error", "-ss", "0.5", "-i", str(reel), "-frames:v", "1",
         str(outdir / "cover.jpg")])

    results = check(reel, chunks, args.hook, total)
    fillers = sum(norm(w["w"]) in FILLERS for w in words)
    lines = ["# Review before posting", "",
             f"{total_in:.1f}s in, {total:.1f}s out. {len(keep) - 1} cuts, {fillers} fillers removed.",
             "", "## Checks", ""]
    lines += [f"- {'PASS' if ok else 'FAIL'}: {name} ({got})" for name, ok, got in results]
    lines += ["", "## Read every word", "", " ".join(w["w"] for w in timed)]
    if fixed:
        lines += ["", "## Names corrected", ""] + [f"- {f}" for f in fixed]
    if odd:
        lines += ["", "## Said differently from the script", ""]
        lines += [f"- {o['at']:.1f}s in the raw clip: said \"{o['said']}\", script \"{o['script']}\""
                  for o in odd]
    (outdir / "review.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if all(ok for _, ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
