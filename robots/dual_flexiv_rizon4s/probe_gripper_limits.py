"""GN01 bounded-width/Stop check. Preview by default; --execute moves jaws.

Requires stopped policy/record and empty, clear grippers. No arm Enable, Home,
mode change, fault clearing or camera connections. Leaves jaws near 99.9 mm.
"""
import argparse
import json
from pathlib import Path
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--output',type=Path,default=Path('/tmp/flexiv-gripper-limits.json'))
    args=parser.parse_args()
    if not args.execute:
        print('PREVIEW: each empty GN01 separately: Move 90mm, aperture feedback 99.5mm, '
              'Move 99.9mm, bounded Stop; 5N / 0.05m/s; no arm commands.')
        return
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            argv=(p/'cmdline').read_bytes().decode().split('\0')
        except (OSError,UnicodeError):
            continue
        if (argv and Path(argv[0]).name.startswith('python') and any(
                Path(a).name in ('robot-record','record_local.py','run_record.py',
                                 'robot-reset','reset_local.py') for a in argv[1:3])):
            raise RuntimeError('Stop policy/record/reset before isolated test: '+p.name)
    import sys
    import numpy as np
    import flexivrdk
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from robots.dual_flexiv_rizon4s.config_flexiv import FlexivDualArmConfig
    from robots.dual_flexiv_rizon4s.flexiv_dual_arm import FlexivDualArm
    adapter=FlexivDualArm(FlexivDualArmConfig(
        debug=False,use_gripper=True,left_gripper_name='Flexiv-GN01',right_gripper_name='Flexiv-GN01',
        switch_tool_on_connect=False,initialize_gripper_on_connect=False,
        gripper_control_mode='force_feedback',gripper_force=5.,gripper_speed=.05,
        enable_on_connect=False,clear_fault_on_connect=False,go_home_on_connect=False,
        reset_go_home=False,switch_cartesian_mode_on_connect=False,cameras={},
    ))
    adapter._flexivrdk=flexivrdk
    report=dict(arm_motion_commands=0,arm_enable_calls=0,home_calls=0,clear_fault_calls=0,
                force_n=5.,speed_m_s=.05,trials=[],preflight={},outcome='incomplete')
    robots={}

    def snapshot(side):
        r=robots[side];g=getattr(adapter,f'_{side}_gripper');s=g.states()
        result=dict(t=time.monotonic(),width=float(s.width),force=float(s.force),
                    moving=bool(s.is_moving),fault=r.fault(),mode=str(r.mode()))
        if result['fault'] or not r.operational() or result['mode']!='Mode.IDLE':
            raise RuntimeError(side+' arm readiness changed; no arm recovery attempted')
        if not np.isfinite(s.width) or not -.002<=s.width<=.102:
            raise RuntimeError(side+' feedback outside probe envelope')
        return result

    try:
        # Validate both arms before sending any jaw command.
        for side,sn in (('left','Rizon4s-063173'),('right','Rizon4s-063278')):
            r=flexivrdk.Robot(sn);robots[side]=r
            status=dict(fault=bool(r.fault()),operational=bool(r.operational()),
                        operational_status=str(r.operational_status()),
                        estop_released=bool(r.estop_released()),mode=str(r.mode()),
                        gripper_enabled=bool(flexivrdk.Device(r).enabled('Flexiv-GN01')))
            report['preflight'][side]=status
            if status['fault'] or not status['operational'] or status['mode']!='Mode.IDLE':
                raise RuntimeError(f'{side} not already operational/IDLE: {status}; '
                                   'no enable or fault clear sent')
            if not status['gripper_enabled']:
                raise RuntimeError(side+' GN01 not already enabled; no initialization attempted')
            setattr(adapter,f'_{side}_robot',r)
        for side in robots:
            adapter._prepare_gripper(side,robots[side])
        report['initial_joints']={s:list(r.states().q) for s,r in robots.items()}
        for side in ('left','right'):
            g=getattr(adapter,f'_{side}_gripper');rows=[]
            trial=dict(side=side,samples=rows,stages=[]);report['trials'].append(trial)
            for target,production in ((.09,False),(.0995,True),(.0999,True)):
                if not production:
                    width,velocity,force=adapter._prepare_gripper_move(side,g,target)
                    g.Move(width,velocity,force)
                for frame in range(90):
                    frame_start=time.monotonic()
                    if production:
                        action={f'{side}_gripper_width':target}
                        adapter._update_gripper_cache(action)
                    row=snapshot(side);row.update(requested=target,stage='aperture' if production else 'Move')
                    rows.append(row)
                    time.sleep(max(0,1/30-(time.monotonic()-frame_start)))
                error=rows[-1]['width']-target
                trial['stages'].append(dict(target_m=target,measured_m=rows[-1]['width'],
                                            error_m=error,within_2mm=abs(error)<=.002))
                # The intermediate force-feedback step also measures tracking;
                # poor tracking is reported separately from endpoint/limit safety.
                # Never suppress a fault or invalid feedback from snapshot().
                if abs(error)>.002 and target!=.0995:
                    raise RuntimeError(f'{side}: width did not reach {target}; no arm commands sent')
                print(f'{side} target={target:.6f} measured={rows[-1]["width"]:.6f} '
                      f'error_mm={error*1000:.3f} within_2mm={abs(error)<=.002} fault=False',flush=True)
            adapter._close_gripper_feedback()
            g.Stop()
            trial['recent_commands']=list(g._recent)
            for _ in range(10):
                rows.append(dict(snapshot(side),stage='bounded Stop'))
                time.sleep(.03)
            trial['events']=[str(e) for e in robots[side].event_log()]
        report['final_joints']={s:list(r.states().q) for s,r in robots.items()}
        report['joint_max_change_rad']={s:float(np.max(np.abs(
            np.array(report['final_joints'][s])-report['initial_joints'][s]))) for s in robots}
        report['outcome']='completed_gripper_limit_test'
        report['all_tracking_within_2mm']=all(stage['within_2mm'] for trial in report['trials']
                                               for stage in trial['stages'])
    except BaseException as exc:
        report['error']=str(exc)
        raise
    finally:
        try:
            adapter._close_gripper_feedback()
        except Exception as exc:
            report['cleanup_error']=str(exc)
        # Do not call adapter.disconnect(): that path also sends robot.Stop().
        for side in ('left','right'):
            setattr(adapter,f'_{side}_gripper',None)
            setattr(adapter,f'_{side}_robot',None)
        adapter.is_connected=False
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')
        print(args.output,flush=True)


if __name__=='__main__':
    main()
