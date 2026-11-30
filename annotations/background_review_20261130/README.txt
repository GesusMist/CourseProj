CS689 Background Region Editor — November 30, 2026

OPEN THE EDITOR
Download CS689Zhengzhong_background_region_editor_20261130.html to your own
computer and open it in a browser. If you downloaded the ZIP, extract it and
open background_region_editor.html. This is a self-contained file: images are
embedded, no HPRC browser, server, internet connection, or Python is required.

MAKE YOUR SELECTIONS
1. Start with the first three cases in the sidebar. The other twelve cases are
   available, but you can return a partial review.
2. View Camera 0 or Camera 1. Choose "Use this camera for this case" for your
   preferred camera. One suitable camera per case is enough; both are allowed.
3. Draw stable background areas. Rectangle: drag two corners. Polygon: click
   boundary points, then Finish polygon or Enter. Brush: drag to paint.
   Choose Erase to remove pixels with any tool; use Undo/Redo to fix mistakes.
   Select several separate regions if useful. Zoom does not change saved pixels.
4. Avoid the robot, movable objects, likely occlusions, shadows and reflections.
   Select areas you expect to stay unchanged under both action branches.
5. Enter your name/initials and click "Mark this view reviewed". Add notes for
   anything uncertain. If a camera has no suitable region, add a reason in Notes
   and click "No suitable region". This clears that camera's selected mask;
   Undo can recover the previous drawing as a draft.
6. Click "Download review JSON" and send back the downloaded .json file.
   Do not send an edited HTML or screenshot instead; JSON retains exact pixels.

RESUME LATER
Download JSON whenever you want a portable backup, even before finishing.
Use "Import saved JSON" to resume. Browser autosave is best effort and may be
unavailable in some browsers or after moving the HTML. Export is the reliable
way to keep your work. Import replaces the current review after validation.
Finish a polygon or press Escape before changing cases or exporting.

WHAT THE PAGE CONTAINS
15 existing development inputs, with two external cameras each (30 initial
images, 320 x 192 pixels). These are inputs/windows, not 15 verified independent
physical scenes. The five provided initial snapshots have no factual future
reference. The moving wrist camera is not included.

New masks start empty. "Show previous region" optionally displays the old mask
in orange; it does not copy it. Your mask is teal. Old-mask visibility is recorded.
The page does not contain generated videos or future frames.

RESEARCH RECORD
Selections are exact binary native-pixel proposals. The page never erodes,
shrinks, or substitutes regions. Editing a completed mask or its notes returns
it to a draft. Review is declared by the person using the page, not authenticated.
These revisions occur after viewing prior outputs and are exploratory. A drawing
alone does not establish that a region stays unaffected throughout five seconds.
Historical masks, cohorts, and experiment results remain unchanged. No GPU
experiment is triggered by drawing, reviewing, importing, or exporting.

FOR PROJECT MAINTENANCE (not needed by the reviewer)
Sources: annotations/background_review_20261130/
  editor_template.html + build_editor.py: reproducible offline HTML builder.
  catalog.json: fixed image/case identities, previous mask references.
  source_inventory.json + source_audit.json: initial-image provenance.
  validate_return.py: validate returned JSON without changing experiments.

Run in the existing project environment:
  python -B annotations/background_review_20261130/build_editor.py
  python -B annotations/background_review_20261130/validate_return.py RETURN.json

Optional --stage NEW_DIRECTORY writes exact reviewed rasters as proposals to a
fresh directory. It does not approve them or replace experiment masks. Unfinished
views remain unfinished and unsuitable views have no staged mask.
