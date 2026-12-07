#!/usr/bin/env python3
"""Compare simulated reset strategies; no physical hand is accessed."""
import argparse
import contextlib
import csv
from datetime import datetime
import io
import json
import math
from pathlib import Path

import isaacgym  # Must precede torch.
import numpy as np
import torch

from leap_task_B.leap_grasp_cube import LeapGraspCommander
from leap_task_B.taskB_utils import compute_angle_distance, get_euler_from_quat, get_quat_from_euler, get_z_up_quat
from leapsim.experiments.fixed_flip.search import free_case, setup
from leapsim.experiments.reset_target_flip.evaluate import set_initial_states
from replay_baseline import CASES, ROOT, read_record


def solve(pose, q0, length, height, active, goal_xy=(-.05, .045)):
    xyz, quat = np.array(pose[:3]), np.array(pose[3:])
    yaw = get_euler_from_quat(get_z_up_quat(quat))[2]
    goal_yaw = min([-np.pi/2, 0, np.pi/2, np.pi], key=lambda a: compute_angle_distance(yaw, a))
    with contextlib.redirect_stdout(io.StringIO()):
        commander = LeapGraspCommander(visualize=False)
        commander.set_cube_length(length)
        commander.set_fingertip_height_bias(height)
        commander.set_fake_cube_transform_from_pos_quat(xyz, quat)
        approach = commander.solve_hand_grasp_IK(use_saved_ftip_pos=False)
        commander.set_fake_cube_transform_from_pos_quat([goal_xy[0], goal_xy[1], xyz[2]],
                                                         get_quat_from_euler([0, 0, goal_yaw]))
        target = commander.solve_hand_grasp_IK(use_saved_ftip_pos=True)
    # Sim order: first finger, thumb, middle finger, ring finger.
    if active == "fixed_thumb":
        approach[4:8] = q0[4:8]; target[4:8] = q0[4:8]
    elif active == "thumb_only":
        for sl in (slice(0, 4), slice(8, 12), slice(12, 16)):
            approach[sl] = q0[sl]; target[sl] = q0[sl]
    return approach.tolist(), target.tolist()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'results/thumb_comparison')
    args=parser.parse_args()
    begin,s2,s3,end=CASES['second']
    cube,feedback,q0,frames,pose=read_record(ROOT,begin,end)
    q0_array=np.asarray(q0)
    methods=[
        ("recorded_baseline", None, None, "recorded"),
        ("model25_height30_thumb_fixed", .025, .030, "fixed_thumb"),
        ("model25_height30_thumb_active", .025, .030, "all"),
        ("model40_height20_thumb_active", .040, .020, "all"),
        ("model50_height20_thumb_active", .050, .020, "all"),
        ("model50_height10_thumb_active", .050, .010, "all"),
        ("model40_height20_thumb_only", .040, .020, "thumb_only"),
        ("model50_height20_thumb_only", .050, .020, "thumb_only"),
        ("model50_height10_thumb_only", .050, .010, "thumb_only"),
    ]
    scenarios=[(0,0),(2,0),(-2,0),(0,2),(0,-2)]
    cases=[]
    for name,_,_,_ in methods:
        for dx,dy in scenarios:
            cases.append({'name':name,'cube_ros_xyz_m':[pose[0]+dx/1000,pose[1]+dy/1000,pose[2]],
                          'cube_quat_xyzw':pose[3:],'grasp_q':q0})
    cases.append(free_case(q0))
    env,_=setup(42,len(cases))
    qinit,_,initial=set_initial_states(env,cases,q0,'direct')
    zeros=torch.zeros((len(cases),16),device=env.device)
    env.forced_targets=qinit
    for _ in range(5):env.step(zeros)
    start=env.object_pose.clone()
    plan=[]
    for name,length,height,active in methods:
        if active=='recorded':
            plan.append(None)
        else:
            print('Computing',name,flush=True)
            approach,target=solve(pose,np.array(q0),length,height,active)
            plan.append((np.array(approach),np.array(target)))
    total=end-begin; t2=s2-begin; t3=s3-begin; progress=-1; history=[]
    for step in range(math.ceil(total/env.control_dt)+1):
        t=min(step*env.control_dt,total)
        while progress+1<len(frames) and frames[progress+1][0]<=t:progress+=1
        targets=[]
        for idx,method in enumerate(methods):
            if plan[idx] is None:
                q=np.array(q0 if progress<0 else frames[progress][1])
            else:
                q1,q2=plan[idx]
                if t<t2: frac=min(t/1.5,1);q=(1-frac)*q0_array+frac*q1
                elif t<t3: frac=min((t-t2)/1.5,1);q=(1-frac)*q1+frac*q2
                else: frac=min((t-t3)/1.5,1);q=(1-frac)*q2+frac*q0_array
            targets.extend([q.tolist()]*len(scenarios))
        targets.append(q0)
        env.forced_targets=torch.tensor(targets,dtype=torch.float,device=env.device)
        env.step(zeros)
        history.append(np.column_stack((np.repeat(t+env.control_dt,len(cases)-1),
                        env.object_pose[:len(cases)-1,:7].cpu().numpy())))
    history=np.stack(history)
    args.output.mkdir(parents=True,exist_ok=True)
    np.save(args.output/'cube_history.npy',history)
    with (args.output/'cube.csv').open('w',newline='') as handle:
        w=csv.writer(handle);w.writerow(['method','dx_mm','dy_mm','time_s','x_m','y_m','z_m','qx','qy','qz','qw'])
        for h in history:
            for j,row in enumerate(h):
                name=methods[j//len(scenarios)][0];dx,dy=scenarios[j%len(scenarios)]
                w.writerow([name,dx,dy,row[0],row[1],row[2],row[3]-.5,*row[4:8]])
    ranked=[]
    for i,(name,length,height,active) in enumerate(methods):
        cases_result=[]
        for j,(dx,dy) in enumerate(scenarios):
            k=i*len(scenarios)+j
            xy0=start[k,:2].cpu().numpy();xy1=history[-1,k,1:3]
            before=float(np.linalg.norm(xy0-np.array([-.05,.045]))*1000)
            after=float(np.linalg.norm(xy1-np.array([-.05,.045]))*1000)
            cases_result.append({'offset_mm':[dx,dy],'start_xyz_m':[float(start[k,0]),float(start[k,1]),float(start[k,2])-.5],
                'end_xyz_m':[float(history[-1,k,1]),float(history[-1,k,2]),float(history[-1,k,3])-.5],
                'error_before_mm':before,'error_after_mm':after,'improvement_mm':before-after})
        r={'method':name,'length_m':length,'height_m':height,'active':active,'cases':cases_result,
           'mean_improvement_mm':float(np.mean([v['improvement_mm'] for v in cases_result])),
           'worst_improvement_mm':float(min(v['improvement_mm'] for v in cases_result))}
        ranked.append(r)
        print(name,'improvement mm',[round(v['improvement_mm'],1) for v in cases_result],flush=True)
    result={'created_at':datetime.now().astimezone().isoformat(),'source_session':str(ROOT),
            'source_cube_pose':cube,'control_dt_s':env.control_dt,'recorded_frames':len(frames),
            'real_approach_last_visible_xyz_m':[-.0615,.0306,.0906],
            'real_last_xyz_m':[-.0665,.0361,.0901],
            'goal_xy_m':[-.05,.045],'methods':ranked,
            'limitations':['simulator initial settling changes pose','no real speed/accel/current/contact calibration',
                           'simulated contacts and self-collision not independently validated',
                           'IK targets fixed from nominal pose across five cases; no vision feedback',
                           'these experiments cannot establish physical safety or real-world success']}
    (args.output/'result.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
    print('Saved',args.output,flush=True)


if __name__=='__main__':main()
