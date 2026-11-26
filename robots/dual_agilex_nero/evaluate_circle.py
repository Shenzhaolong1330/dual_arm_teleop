"""Nero XY/XZ circle evaluation. Preview by default; --execute moves hardware.

No enabling, Home, gripper or electronic-stop calls. The server must already be
ready and the site checked. Each arm is tested separately about its current TCP.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

try:
    from physical_protocol import integrate_pose, pose_delta, tool_pose, validate_receipt
except ImportError:
    from .physical_protocol import integrate_pose, pose_delta, tool_pose, validate_receipt

TCP = [.201, 0, -.0235, 1, 0, 0, 0]
RATE = 50.
PERIOD = 8.
RADIUS = .01
DURATION = 20.  # approach, spin up, two 8s circles, spin down, return

def smooth(u):
    return 10*u**3-15*u**4+6*u**5


def integral_smooth(u):
    return 2.5*u**4-3*u**5+u**6


def trajectory(t, plane, radius=RADIUS, period=PERIOD):
    """C2 approach/angular transitions; bounded translation, no rotation."""
    if (plane not in ('xy', 'xz') or not np.isfinite(t) or t < 0
            or not np.isfinite(radius) or not .005 <= radius <= .05
            or not np.isfinite(period) or not 6 <= period <= 12):
        raise ValueError('Invalid circle plane/time')
    axis = 1 if plane == 'xy' else 2
    result = np.zeros(6)
    omega = 2*np.pi/period
    circle_end = 2+2*period
    if t <= 1:
        result[0] = radius*smooth(t)
        return result, 'approach'
    if t <= 2:
        theta = omega*integral_smooth(t-1)
        phase = 'spin_up'
    elif t <= circle_end:
        theta = omega*(.5+t-2)
        phase = 'circle'
    elif t <= circle_end+1:
        u = t-circle_end
        theta = omega*(2*period+.5+u-integral_smooth(u))
        phase = 'spin_down'
    else:
        theta = omega*(2*period+1)
        factor = 1-smooth(min(t-circle_end-1, 1.))
        result[[0, axis]] = radius*factor*np.array([np.cos(theta), np.sin(theta)])
        return result, 'return' if t < circle_end+2 else 'hold'
    result[[0, axis]] = radius*np.array([np.cos(theta), np.sin(theta)])
    return result, phase


def record_processes():
    found = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            argv=(proc/'cmdline').read_bytes().decode(errors='replace').split('\0')
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if (argv and Path(argv[0]).name.startswith('python') and any(
                Path(a).name in ('robot-record','record_local.py','run_record.py') for a in argv[1:3])):
            found.append(proc.name)
    return found


def save(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def evaluation_offset(t,plane,radius,period,micro_probe=False):
    duration=4+2*period
    if micro_probe and t>=duration+3:
        u=t-duration-3
        result=np.zeros(6)
        if u<6:
            result[0]=.0003*np.sin(np.pi*u)**3
            return result,'micro_probe'
        return result,'final_hold'
    return trajectory(t,plane,radius,period)


def execute(output, radius=RADIUS, period=PERIOD, micro_probe=False, sides=('left','right')):
    trajectory(0, 'xy', radius, period)  # Validate before opening a client.
    duration=4+2*period
    processes=record_processes()
    if processes:
        raise RuntimeError('Stop record before isolated evaluation: '+str(processes))
    import zerorpc
    rpc=zerorpc.Client(timeout=5, heartbeat=5)
    rpc.connect('tcp://192.168.2.103:4242')
    report=dict(schema='nero.circle-evaluation.v1',radius_m=radius,period_s=period,
                rate_hz=RATE,orientation='rotvec spatial',frame='selected_arm_base',
                sdk_feedback_is_external_metrology=False,trials=[],gripper_commands=0,
                enable_calls=0,home_calls=0,micro_probe=micro_probe,outcome='incomplete')
    try:
        protocol=rpc.get_teleop_protocol()
        report['protocol']=protocol
        direct = (protocol.get('controller') == 'direct_pose_ik'
                  and protocol.get('controller_revision') == 'bounded_direct_pose_ik_v19'
                  and protocol.get('command_delivery') == 'one_target_one_js_v1'
                  and protocol.get('reference_tracking') == 'accepted_command_fk_v1'
                  and protocol.get('ik_bounds') == 'original_output_box_v1'
                  and protocol.get('partial_target') == 'command_fk_receipt_v1'
                  and protocol.get('clutch_gate') == 'explicit_hold_v1')
        reference = (protocol.get('controller') == 'differential_servo'
                     and protocol.get('controller_revision') == 'reference_horizon_v15'
                     and protocol.get('reference_velocity') == 'finite_input_horizon_v1'
                     and protocol.get('measured_feedback') is False)
        if not (direct or reference):
            raise RuntimeError('Expected reviewed bounded direct IK v19 or reference-only v15 Server')
        workers=rpc.get_cartesian_servo_status()
        if any(s.get('fault') or s.get('active') or s.get('enabled') or s.get('stopping') for s in workers.values()):
            raise RuntimeError('Another client owns the servo or a fault is present')
        expected={'left':[0,-.2,0,1.87,-.7,0,1.1],'right':[0,-.2,0,1.87,.7,0,1.1]}
        for side,q_home in expected.items():
            state=getattr(rpc,side+'_robot_get_arm_status')()
            if not (state.get('arm_status')==0 and state.get('ctrl_mode')==1
                    and state.get('all_joints_enabled') is True):
                raise RuntimeError(side+' not ready: '+str(state))
            q=getattr(rpc,side+'_robot_get_joint_positions')()
            if not np.allclose(q,q_home,atol=.03,rtol=0):
                raise RuntimeError(side+' not near verified Home; no target sent')
        for side in sides:
            for plane in ('xy','xz'):
                arm=side+'_robot'
                rpc.set_cartesian_servo_enabled(arm, True)
                anchor=rpc.servo_p_OL_v2(arm,[0.]*6,TCP)
                validate_receipt(anchor)
                if not anchor['accepted']:
                    raise RuntimeError('Initial anchor rejected')
                origin=np.asarray(anchor['target_pose'])
                trial=dict(side=side,plane=plane,origin=origin.tolist(),samples=[])
                report['trials'].append(trial)
                previous=np.zeros(6)
                for frame in range(int((duration+(12 if micro_probe else 3))*RATE)+1):
                    frame_started=time.monotonic()
                    wanted,phase=evaluation_offset(frame/RATE,plane,radius,period,micro_probe)
                    delta=wanted-previous
                    receipt=rpc.servo_p_OL_v2(arm,delta.tolist(),TCP)
                    previous=wanted
                    validate_receipt(receipt)
                    if not receipt['accepted']:
                        raise RuntimeError('Circle target rejected')
                    native=rpc.get_ee_pose_v2(side)
                    actual=tool_pose(native['pose'],TCP)
                    states=rpc.get_cartesian_servo_status()
                    state=states[arm]
                    if state['fault']:
                        raise RuntimeError('Servo fault: '+str(state))
                    q=getattr(rpc,side+'_robot_get_joint_positions')()
                    desired=integrate_pose(origin,wanted)
                    accepted=np.asarray(receipt['target_pose'])
                    error=pose_delta(accepted,actual)
                    excursion=pose_delta(origin,actual)
                    sample=dict(frame=frame,t=frame/RATE,phase=phase,
                        local_monotonic=time.monotonic(),delta_ee=delta.tolist(),wanted=desired.tolist(),
                        receipt=receipt,actual=actual.tolist(),feedback=native,
                        joints=q,servo=state,error=error.tolist())
                    trial['samples'].append(sample)
                    if (np.linalg.norm(excursion[:3])>radius+.010 or np.linalg.norm(excursion[3:])>.035
                            or np.linalg.norm(error[:3])>.015):
                        raise RuntimeError('Observed excursion/error exceeds circle evaluation envelope')
                    if frame % 200 == 0:
                        print(json.dumps(dict(side=side,plane=plane,t=frame/RATE,phase=phase,
                            position_error_mm=float(np.linalg.norm(error[:3])*1000))),flush=True)
                    elapsed=time.monotonic()-frame_started
                    sample['evaluation_frame_ms']=elapsed*1000
                    if elapsed>.05:
                        raise RuntimeError(f'Circle evaluator took {elapsed*1000:.1f}ms, exceeding 50ms deadline; no catch-up targets sent')
                    # Never burst stale commands to catch up. Disk checkpoints
                    # are made only after releasing the arm, outside this loop.
                    time.sleep(max(0,1/RATE-elapsed))
                rpc.set_cartesian_servo_enabled(arm,False)
                time.sleep(.6)
                trial['final_status']=rpc.get_cartesian_servo_status()
                save(output,report)
        report['outcome']='completed_sdk_measurements'
    except BaseException as exc:
        report['error']=str(exc)
        raise
    finally:
        for side in ('left','right'):
            try:
                rpc.set_cartesian_servo_enabled(side+'_robot',False)
            except Exception as exc:
                report.setdefault('cleanup_errors',[]).append(str(exc))
        try:
            report['server_trace']=rpc.get_cartesian_servo_trace()
            report['final_status']=rpc.get_cartesian_servo_status()
        except Exception as exc:
            report.setdefault('cleanup_errors',[]).append(str(exc))
        rpc.close()
        save(output,report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--output',type=Path,default=Path('/tmp/nero-circle.json'))
    parser.add_argument('--radius-mm',type=float,default=RADIUS*1000)
    parser.add_argument('--period',type=float,default=PERIOD)
    parser.add_argument('--micro-probe',action='store_true',help='After each circle: hold, 0.3mm micro-motion for 6s in the same Grip, then hold')
    parser.add_argument('--side',choices=('both','left','right'),default='both')
    args=parser.parse_args()
    radius=args.radius_mm/1000
    try:
        trajectory(0,'xy',radius,args.period)
    except ValueError:
        parser.error('Radius must be 5..50 mm and period 6..12 seconds')
    if not args.execute:
        print(f'PREVIEW only: {args.radius_mm:g}mm radius XY/XZ circles about each current TCP, one arm at a time;')
        print(f'two {args.period:g}s revolutions per plane; smooth approach/spin-up/spin-down/return; no rotation.')
        print('Requires checked workspace and reviewed v19/v15 near original Home; no Home/enable/gripper calls.')
        return
    execute(args.output,radius,args.period,args.micro_probe,
            ('left','right') if args.side=='both' else (args.side,))


if __name__=='__main__':
    main()
