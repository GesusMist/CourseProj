FIVE-SECOND SOURCE VIDEOS FOR REGION SELECTION

Open index.html, or open any MP4 directly in a video player. The 15 case numbers
match the background-region editor. This folder contains 30 clean single-camera
clips, 15 labeled two-camera comparisons, and the exact editor PNG stills.
All clips are actual consecutive decoded source frames; no model predictions,
interpolated frames, duplicated padding, slower playback, or mask overlays.

Timing:
- Ten recorded DROID cases: 25 frames at their native 5 FPS (5-second playback;
  source frame centers span 4.8 seconds).
- Case 2, episode 1799/frame23: source frames16..40; the editor image is at1.4s.
- Case 6, episode899/frame113: source frames96..120; the editor image is at3.4s.
  These two intervals begin before the editor still because there are fewer than
  25 recorded frames remaining after it. They are context clips, not five-second
  futures starting at the still.
- Other eight recorded cases start at their editor still and use25frames.
- Five provided-example cases: source frames0..19 at native4FPS (5-second
  playback; frame centers span4.75seconds). Their physical recording origin and
  later video/state alignment have not been independently validated. These are
  provided example source videos for visual context, not verified ground truth.

The single-camera MP4s keep native320x192 pixels. Composite labels sit outside
unaltered native-size tiles. H.264/yuv420p CRF12 encoding is lossy; use the included
original PNG for the exact editor still. Every selected decoded source frame was
checked pixel-exact against that PNG before encoding. Source images/videos remain
unchanged. The manifest records source intervals, rates, hashes, encoding details,
per-frame compression differences, and source-preservation checks.

Watching these videos may help identify moving arms/objects, occlusions, shadows
and reflections. It does not establish that a region remains unaffected under an
alternative action. These clips do not change old masks, results, eligible cases,
guidance targets, or the five examples' unavailable factual-evaluation status.
New selections remain post-output exploratory proposals and need separate review.

All files work locally; no server or HPRC connection is needed. No GPU or model
inference was used to build this context review.
