Five-second prediction review — November 30, 2026

Quickest viewing: open comparison_view1.mp4 in an ordinary video player. It shows all six selected-view predictions together, with method/branch labels, for 25 frames at5fps. This is a newly encoded display mosaic assembled from native RGB arrays in their saved time order; tiles are not interpolated, slowed or repeated. The individual18 original MP4s remain unchanged.

Extract the whole ZIP, then open CS689_5second_review/index.html on your own computer. Keep the media, assets and evidence folders beside it. No server, Python, internet or GPU is needed. If shared playback is unavailable, open the MP4s directly with your local video player.

There are 18 ORIGINAL model-prediction videos: three methods × recorded-action replay/held-pose branches × three cameras. Each has 25 frames at 5 fps (5s encoded duration, 0–4.8s nominal first-to-last frame span). Six successive prediction chunks produce this longer sequence. Original MP4s are copied without reencoding; the raw native evidence is unchanged.

The default grid has six view-1 videos. Switch cameras, play all, pause, or use frame buttons. The timeline and speed controls describe nominal model time. Slower optional playback does not change the prediction horizon. Chunk hand-offs retain the earlier endpoint and discard the later regenerated current slot. Separate seam diagnostics remain in the copied native rollout metadata.

Background drift is mean absolute RGB difference from the observed initial frame, within the original fixed view-1 mask. Plots use native saved float32 pixels with FP64 reduction, not compressed-video pixel measurements. The first plotted slot is generated current-time; summary future means exclude that slot. The dashed recorded-replay trace measures actual recorded variation in the same mask. That recording is evaluation context only, not future conditioning or held-pose ground truth. The longer-horizon physical validity of the mask is unverified.

Annotated initial and patch PNGs are derived analysis displays: clip/round saved float01 values to uint8, add an orange mask outline, and crop a fixed bounding box plus 14px context. Original videos have no overlays. Recorded context PNGs are rounded display conversions of the saved factual reference. Static SVG plots can be saved separately. Complete per-frame values are in metrics_per_frame.csv and metrics.json.

One development start, seed0, six chunks, fixed native model. The replay includes orientation wrapping and later gripper changes; this is not a duration-only causal test. Different methods/branches feed their own generated endpoints into later chunks. No final holdout, action accuracy, physical realism, new-scene generalization or preferred-method claim is supplied by this viewer. Notes are optional user text; opening the page is not a completed human review.

provenance.json identifies the completed run, passed independent audit and every included source. The ZIP sidecar verifies every member. A browser rendering test is recorded separately if available; the builder validates local paths and data/byte integrity.
