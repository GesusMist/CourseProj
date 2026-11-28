# Completed review ingestion and locality cohort

The user supplied all twelve completed human reviews and explicitly asked to
continue Milestone 2. The original `annotations/reviewed_tasks.json` is preserved
byte-for-byte. Its SHA256 is
`a14b11cb8e3986351c3cc2877fb69bc1442f20f0cfc740027fefa3105d1d8429`.
An exact backup is retained in `annotations/validated_review/`.

## Normalization and provenance

`annotations/validated_review/reviewed_tasks.normalized.json` passes the existing
review validator for all twelve tasks. The separate `normalization_audit.json`
records every old value, new value, and reason. The changes are:

- Eleven numeric reviewer identifiers `0` become the string `"0"`; the actual
  supplied identifier is preserved, not replaced with an invented name.
- Six single polygons receive their missing outer polygon-list brackets; their
  vertex values remain unchanged.
- All twelve records in the imported source already state `human_reviewed`; none
  needed a status change. The importer's tested reconciliation option supports the
  user's explicit completion assertion if a stale status remains, but it was not
  used to change any status in this imported snapshot.
- The first task's `official_100...` filename typo becomes its immutable source's
  `official_199...` filename. No new scene grouping is inferred.
- The user explicitly clarified the intended 18599/view1 rectangle as
  `[[230,0],[319,0],[319,191],[230,191]]`; this replaces its duplicate-vertex typo.
  That view is not used by the pilot mask.
- Four copied camera-evidence frame lists become the immutable frame indices of
  their named comparison sheets: `[0,23]` for 1799 and `[0,14]` for 18599. The two
  18599 references lose a stray `__frame0` suffix that named no comparison sheet.
  These are task-level provenance corrections; they do not independently
  authenticate which images the reviewer looked at. All static-camera judgments
  remain the user's supplied judgments.

Landmark coordinates, generic landmark definitions, scene labels, review times,
source hashes, calibration state, and the original review file are not changed.
Action guidance remains disabled: these initial landmarks do not establish
tracking accuracy or calibrated action targets.

## Fixed masks for the first locality pilot

The machine-readable handoff is
`annotations/validated_review/cohort.json`. It contains three cases, their exact
recorded replay/hold action arrays, image references, selected camera indices,
binary mask paths, SHA256 checksums, coverage, and limitations.

The user-proposed polygons were visually inspected on both permitted observations
for all twelve tasks. Several large proposed edge bands include a robot body,
movable dishes or cloth, or reflective clutter. The experimental masks therefore
use **assistant-audited, conservative subsets of the human proposals**, not the
entire polygons. These extra restrictions are explicitly not new human labels.

| Case | Camera view | Selected patch before erosion | Final pixels | Coverage |
|---|---:|---|---:|---:|
| `official_899_start8` | 1 | Fixed wall, x30–70 / y5–42 | 1,258 | 2.0475% |
| `official_1799_start23` | 0 | White wall above cloth, x82–122 / y3–28 | 814 | 1.3249% |
| `official_18599_start14` | 0 | Bare table between base and rack, x105–130 / y100–165 | 1,364 | 2.2201% |

Each patch is inside its original human polygon and is eroded by two pixels in
all directions. Masks are fixed uint8 arrays of shape 192×320 with values zero or
one; PNG versions are provided for inspection. They pass the actual guidance mask
validator's 1% minimum coverage. The paired input overlays are saved beside them.

Selection used only the permitted recorded observations and the requested/effective
replay-versus-hold actions. No generated video or hidden future frame was used to
choose or shrink a mask. The masks are frozen before new pilot generation and must
be identical across methods and seeds. The importer refuses to overwrite a changed
fixed mask or mix a changed human source into an existing output directory.

The observed-history mean absolute RGB differences on these patches, in [0,1]
intensity units, are 0.00721, 0.02827, and 0.01026 respectively. These are limited
two-observation diagnostics; illumination/exposure changes remain possible.

## Action-pair and cohort limits

Hold repeats the current absolute pose. Replay uses the existing recorded measured
states, including their orientation values; it is not renamed as a fixed-orientation
translation command. All selected chunks retain a constant gripper state. Their
maximum replay/hold differences after native percentile normalization and clipping
are 0.16028, 0.21187, and 0.02121 respectively. The final case therefore has little
action separation and limited responsiveness headroom.

Case 199 is excluded from this first pilot because its raw orientation crosses the
minus-pi/plus-pi representation boundary while the replay also descends substantially.
Its complete review remains available for a separate action-interface diagnostic.

There are three human-assigned scene/setup labels with visibly different work
surfaces/backgrounds. Hardware identities, physical-site independence, and statistical
independence are not established. Report three development cases/annotated setups,
not three verified independent sites or a held-out evaluation.

Mask-sweep review is an observational, image-space assessment with conservative
exclusions, not a calibrated projection of every robot link. The 18599 patch is away
from the visible moving gripper and rack and its requested pose change is small;
residual shadow/occlusion uncertainty remains. Two observations cannot prove that
no future change can occur. Scores on 1.3–2.2% patches do not establish whole-scene
background stability. Final generated-output checks should preserve these limits
and never retroactively edit a mask because a method performed badly.

## Reproduction and checks

From the activated project environment:

```bash
python scripts/import_review.py --user-confirmed-all-complete --user-approved-18599-rectangle
python scripts/prepare_review.py --validate annotations/validated_review/reviewed_tasks.normalized.json
python -m unittest discover -s tests/integration -p 'test_review_ingestion.py' -v
```

The two import flags record authorizations actually provided in this conversation;
they are not general permission to fabricate review completion or fix unknown
geometry. For later changed reviews, choose a new versioned output directory.

The existing review/format tests plus six initial ingestion tests passed (22 tests).
After adding frozen-mask overwrite protection, all seven ingestion tests passed.
The three saved masks also passed the actual `validate_mask` function and the source
hash remained unchanged. These are annotation/software checks, not GPU results.
