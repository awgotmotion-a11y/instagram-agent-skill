---
name: ig-edit
description: >-
  Turn a raw talking clip into a finished vertical Reel - cuts dead air and
  ums, reframes to 1080x1920, burns in word-by-word captions inside the safe
  zone, adds the hook card, levels the sound and checks its own output. Use when
  the user uploads footage, says "edit this", "caption this video", "add
  subtitles", "cut the pauses", or has a recorded take of an ig-reel script.
---

# ig-edit

```bash
pip install sherpa-onnx numpy        # plus ffmpeg with libass
python3 edit.py --get-model          # once, about 480 MB
python3 edit.py raw.mov --out out/ --script script.txt --hook "Search your own name"
```

Transcription runs on this machine. The footage is not uploaded anywhere.

## What comes out

| file | use |
| --- | --- |
| `reel.mp4` | the finished 1080x1920 Reel |
| `cover.jpg` | a frame for the cover |
| `captions.srt` | for Facebook, YouTube or a re-edit |
| `words.json` | every word with its time in the raw clip, for corrections |
| `review.md` | the checks, the full transcript, and anything said off script |

## The loop

1. **Always pass `--script`** when one exists. Speech models miss local names.
   The script fixes spellings, but it never replaces what was really said.
2. **Hook card: six words or fewer**, from `/ig-reel`. It shows from frame 1.
3. Run it. Read `review.md`. It exits 1 if any check fails, so a scheduled run
   can stop there. Never send on a FAIL without saying which one.
4. **Read every word of the transcript** and look at `reel.mp4`. Names, prices,
   phone numbers and dates are where a wrong caption costs the most.
5. Fix a word in `words.json`, then render again:
   `python3 edit.py raw.mov --out out/ --captions out/words.json --hook "..."`
6. Write the post caption with `/ig-caption`.
7. **Never publish.** Hand over the Reel, the caption and `review.md`, and wait
   for the user's yes.

## Settings

- `names.txt`: place and brand names to correct without a script. Add clients
  here. Leave out names that are close to ordinary words.
- `--keep-pauses`: captions only. Use it for testimonials, where cutting a
  client's words could change what they meant.
- `--focus 0.3`: a wide clip where the speaker stands left of centre.
- `--ink`, `--paper`, `--accent`: caption colours.

## Limits

- English, one person talking. It does not choose between takes, add b-roll or
  follow a face around the frame.
- Loud music or wind under the speech hides the pauses, so fewer get cut.
- Captions stay out of the top 14%, bottom 35% and 6% on each side, which is
  what Meta's ads guide asks for on Reels.

The Geist font is under the SIL Open Font License. The speech model is NVIDIA
Parakeet TDT 0.6B v2, CC BY 4.0, converted by the sherpa-onnx project.
