#!/usr/bin/env python3
"""Review a validated one-case unguided replay/hold diagnostic.

Full-image differences are descriptive; no action-adherence or background metric
is asserted, and factual references are not counterfactual hold ground truth.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
CAMERAS=["exterior_1_left","exterior_2_left","wrist_left"]


def render(run_dir, output):
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    from causal_guidance.sampling.paired import validate_paired_artifacts
    from causal_guidance.utils.provenance import atomic_json
    run_dir,output=Path(run_dir).resolve(),Path(output).resolve()
    if output==run_dir or run_dir in output.parents:
        raise ValueError("Review outputs must stay outside immutable experiment artifacts")
    run=json.loads((run_dir/"run.json").read_text())
    if run.get("status")!="completed" or run.get("config",{}).get("experiment")!="paired_diagnostic":
        raise ValueError("Paired review requires a completed application run")
    metrics=validate_paired_artifacts(run_dir)
    output.mkdir(parents=True,exist_ok=True)
    with np.load(run_dir/"paired_inputs.npz",allow_pickle=False) as arrays:
        original=arrays["reference_original_uint8"]
        replay_poses=arrays["replay_requested_poses"]
        hold_poses=arrays["hold_requested_poses"]
        replay_effective=arrays["replay_effective_poses"]
        hold_effective=arrays["hold_effective_poses"]
    displays={}
    call_ids=["paired_replay_A","paired_hold_A","independent_hold_B"]
    for name in call_ids:
        with np.load(run_dir/name/"arrays.npz",allow_pickle=False) as arrays:
            displays[name]=(arrays["generated_float01"].transpose(0,1,3,4,2)*255).astype(np.uint8)
    rows=json.loads((run_dir/"descriptive_differences.json").read_text())["rows"]
    with (output/"full_image_difference_future_slots.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    action_fields=["action","slot","processed_frame_index","x","y","z","orientation0","orientation1","orientation2","gripper"]
    action_fields += ["normalized_"+key for key in action_fields[3:]]
    with (output/"requested_and_effective_actions.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=action_fields);writer.writeheader()
        for name,poses,effective in (("replay",replay_poses,replay_effective),("hold",hold_poses,hold_effective)):
            for slot in range(5):
                row={"action":name,"slot":slot,"processed_frame_index":8+slot}
                row.update(zip(action_fields[3:10],map(float,poses[6+slot])))
                row.update(zip(action_fields[10:],map(float,effective[6+slot])))
                writer.writerow(row)
    label_w,tile_w,tile_h=180,192,115
    header,group_title,row_gap=124,30,5
    group_height=group_title+4*(tile_h+row_gap)
    canvas=Image.new("RGB",(label_w+5*tile_w,header+3*group_height),"white")
    draw=ImageDraw.Draw(canvas)
    try:font=ImageFont.load_default(size=15);small=ImageFont.load_default(size=12)
    except TypeError:font=small=ImageFont.load_default()
    draw.text((10,8),f"Unguided paired diagnostic | case 899 start8 | noise seeds A={metrics['seeds']['A']}, B={metrics['seeds']['B']}",fill="black",font=font)
    draw.text((10,30),"UNREVIEWED | One case; scene independence, noncontact eligibility and action accuracy are not established.",fill="#a71919",font=small)
    draw.text((10,50),"Fixed text: "+metrics["instruction"]+"  | All generated rows use sequence-safe decoding.",fill="black",font=small)
    draw.text((10,70),"The recorded factual future is separate; it is NOT ground truth for hold. No masks or guidance were used.",fill="#333333",font=small)
    for slot in range(5):
        title="slot 0 CURRENT" if slot==0 else f"slot {slot} FUTURE +{slot/5:.1f}s"
        draw.text((label_w+tile_w*slot+4,101),title,fill="#a71919" if slot==0 else "black",font=small)
    row_types=[("Factual reference",original),("Replay / noise A",displays["paired_replay_A"]),
        ("Hold / shared A",displays["paired_hold_A"]),("Hold / independent B",displays["independent_hold_B"])]
    for view,camera in enumerate(CAMERAS):
        group_y=header+view*group_height
        draw.text((10,group_y+5),f"View {view}: {camera}",fill="black",font=font)
        for row,(label,data) in enumerate(row_types):
            y=group_y+group_title+row*(tile_h+row_gap)
            draw.text((8,y+43),label,fill="black",font=font)
            for slot in range(5):
                picture=Image.fromarray(data[view,slot]).resize((tile_w,tile_h),Image.Resampling.BILINEAR)
                canvas.paste(picture,(label_w+tile_w*slot,y))
    sheet=output/"paired_contact_sheet.png";canvas.save(sheet)
    summary={"artifact_type":"paired_unguided_review","source_run":str(run_dir),"run_id":run["run_id"],
        "review_status":"unreviewed","guidance_enabled":False,"current_slot_excluded_from_table":0,
        "future_slots":[1,2,3,4],"instruction":metrics["instruction"],
        "parent_instruction":metrics["parent_instruction"],"parent_native_run":metrics["parent_native_run"],
        "equivalence_checks":metrics["equivalence_checks"],
        "whole_image_l1_by_coupling_and_view":[{"noise_coupling":coupling,"view_index":view,"camera":camera,
            "mean_future_full_image_l1_float01":sum(r["full_image_l1_float01"] for r in rows if r["noise_coupling"]==coupling and r["view_index"]==view)/4}
            for coupling in ("shared","independent") for view,camera in enumerate(CAMERAS)],
        "interpretation":"Whole-image differences jointly reflect commanded state changes and sampling noise. They establish neither correct action response nor unaffected-region stability. Six calls are controls on one case, not six independent cases.",
        "source_metrics_sha256":hashlib.sha256((run_dir/"paired_metrics.json").read_bytes()).hexdigest(),
        "outputs":{name:hashlib.sha256((output/name).read_bytes()).hexdigest() for name in (
            "paired_contact_sheet.png","full_image_difference_future_slots.csv","requested_and_effective_actions.csv")}}
    atomic_json(output/"summary.json",summary)
    (output/"README.txt").write_text(summary["interpretation"]+"\n\nUNREVIEWED: neither human review nor calibrated action scoring has been completed.\nThe fixed neutral instruction differs from the parent's task-specific instruction; equivalence tests use the same neutral instruction in both paths.\n")
    return summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=ROOT/"docs/environment/paired_review")
    args=parser.parse_args(argv)
    summary=render(args.run,args.output)
    print(json.dumps({"output":str(args.output),"run_id":summary["run_id"],"review_status":"unreviewed"}))


if __name__=="__main__":main()
