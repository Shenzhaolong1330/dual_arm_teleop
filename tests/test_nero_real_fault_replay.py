"""Actual pre-failure state: a fast Quest delta followed by neutral input.

The frozen real-URDF Jacobian/FK values reproduce the first failing velocity
problem without Pinocchio or hardware. The default path must never call SLSQP.
"""
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import pytest
from robots.dual_agilex_nero import cartesian_servo as servo

FIXTURE=json.loads((Path(__file__).parent/'fixtures/nero_neutral_velocity_20261111.json').read_text())
TCP=[.201,0,-.0235,1,0,0,0]


class FrozenRealBackend:
    limits=np.array(FIXTURE['limits'])

    def pose(self,q,tcp):
        origin=np.array(FIXTURE['q'])-np.array(FIXTURE['holding_offset'])
        return np.array(FIXTURE['pose'])+np.array(FIXTURE['jacobian'])@(q-origin)

    def pose_jacobian(self,q,tcp):
        return self.pose(q,tcp),np.array(FIXTURE['jacobian'])


def pre_fault_core():
    c=servo.DifferentialServo(FrozenRealBackend())
    c.reset(np.array(FIXTURE['q']),TCP)
    for name,key in [('velocity','velocity'),('target','target'),('posture','posture'),
                     ('holding_offset','holding_offset'),('previous_feedback','previous_feedback')]:
        setattr(c,name,np.array(FIXTURE[key]))
    c.motion_started=True
    c.quiet_time=.03
    c.accept_delta(np.zeros(6),input_dt=.03)
    return c


def reject_slsqp(*args,**kwargs):
    raise AssertionError('Default stationary teleop must not call nonlinear/equality optimizer')


@pytest.mark.parametrize('dt',[.01,.00999,.00995,.0098,.0095,.009,.008,.007,.005])
def test_actual_full_speed_to_neutral_state_uses_bounded_solver(dt,monkeypatch):
    monkeypatch.setattr(servo,'minimize',reject_slsqp)
    c=pre_fault_core();before=c.velocity.copy()
    c.step(dt,measured_q=np.array(FIXTURE['feedback']))
    assert np.all(np.isfinite(c.q))
    assert np.max(np.abs(c.velocity-before))<=2*dt+1e-9
    assert np.max(np.abs(c.velocity))<=.8+1e-9
    assert np.all(c.q>=c.lower-1e-9) and np.all(c.q<=c.upper+1e-9)


def test_worker_survives_actual_fast_to_neutral_and_freezes_without_record_fault(monkeypatch):
    clock=SimpleNamespace(now=100.)
    monkeypatch.setattr(servo,'time',SimpleNamespace(monotonic=lambda:clock.now,time=lambda:clock.now,
        perf_counter=time.perf_counter,sleep=time.sleep))
    monkeypatch.setattr(servo,'minimize',reject_slsqp)
    robot=SimpleNamespace(q=np.array(FIXTURE['feedback']),writes=[])
    robot.get_joint_angles=lambda:SimpleNamespace(msg=robot.q.copy(),timestamp=clock.now)
    robot.get_arm_status=lambda:SimpleNamespace(msg=SimpleNamespace(arm_status=0,ctrl_mode=1),timestamp=clock.now)
    robot.get_joints_enable_status_list=lambda:[True]*7
    def write(q):
        robot.q=np.array(q);robot.writes.append(robot.q.copy())
    robot.move_js=write
    w=servo.ArmServoWorker(robot,FrozenRealBackend());w.core=pre_fault_core()
    w.thread=object();w.enabled=w.initialized=w.active=True
    w.last_tick=w.last_input=w.last_motion_input=clock.now
    for _ in range(100):
        clock.now+=.01
        w.submit(np.zeros(6),TCP,None)
        before=w.core.velocity.copy();w.tick(clock.now)
        assert np.max(np.abs(w.core.velocity-before))<=.02000001
    assert not w.active and w.enabled and w.holding and w.fault is None
    count=len(robot.writes);held=w.core.q.copy()
    for _ in range(100):
        clock.now+=.01;w.submit(np.zeros(6),TCP,None);w.tick(clock.now)
    assert len(robot.writes)==count
    np.testing.assert_array_equal(w.core.q,held)
