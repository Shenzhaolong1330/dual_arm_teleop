"""GN01 limit, stop and RDK concurrency regressions; no hardware instances."""
from types import SimpleNamespace
import threading
from unittest.mock import Mock

import numpy as np
import pytest

from robots.dual_flexiv_rizon4s.config_flexiv import FlexivDualArmConfig
from robots.dual_flexiv_rizon4s.flexiv_dual_arm import FlexivDualArm
from robots.dual_flexiv_rizon4s.gripper_transport import GuardedGripper


def rig(side='left'):
    robot = FlexivDualArm(FlexivDualArmConfig(
        use_gripper=True, debug=False, left_gripper_name="Flexiv-GN01", right_gripper_name="Flexiv-GN01",
        switch_tool_on_connect=False, gripper_max_open=.1,
    ))
    arm, raw, device = Mock(), Mock(), Mock()
    arm.fault.return_value = False
    raw.params.return_value = SimpleNamespace(
        min_width=0., max_width=float(np.float32(.1)), min_vel=.001,
        max_vel=.2, min_force=-80., max_force=80.,
    )
    state = SimpleNamespace(width=.05, force=0., is_moving=False)
    raw.states.return_value = state
    robot._flexivrdk = SimpleNamespace(Gripper=lambda _: raw, Device=lambda _: device)
    setattr(robot,f'_{side}_robot',arm)
    robot._prepare_gripper(side, arm)
    return robot, arm, raw, device, state


@pytest.mark.parametrize('side',['left','right'])
@pytest.mark.parametrize('mode',['move','force_feedback'])
@pytest.mark.parametrize('requested,expected',[(0.,0.),(.015,0.),(.029999,0.),
                                             (.03,.03),(.030001,.030001),(.05,.05)])
def test_small_width_goals_close_fully_and_report_delivered_action(side,mode,requested,expected):
    robot,arm,raw,device,state=rig(side)
    robot.config.gripper_control_mode=mode
    action={f'{side}_gripper_width':requested}
    try:
        robot._update_gripper_cache(action)
        assert action[f'{side}_gripper_width']==pytest.approx(expected)
        assert getattr(robot,f'_{side}_gripper_target_width')==pytest.approx(expected)
        if mode=='move' or expected==0.:
            assert raw.Move.call_args.args[0]==pytest.approx(expected)
        elif expected!=state.width:
            raw.Grasp.assert_called_once()
    finally:
        robot._close_gripper_feedback()


@pytest.mark.parametrize("width",[.1003,.10000000149,.09998,-.0002])
def test_stop_bounds_measured_feedback_instead_of_forwarding_it(width):
    robot,arm,raw,device,state=rig()
    state.width=width
    robot._left_gripper.Stop()
    name,command=device.Command.call_args.args
    assert name=="Flexiv-GN01"
    assert set(command)=={"targetWidth","targetVel"}  # preserve force
    assert 0<=command['targetWidth']<=.099901
    assert .001<=command['targetVel']<=.2
    raw.Stop.assert_not_called()


@pytest.mark.parametrize("requested",[.10000000149,.12,1.,1000.,-.1])
def test_policy_overshoot_reports_bounded_delivered_target(requested):
    robot,arm,raw,device,state=rig()
    action={'left_gripper_width':requested}
    robot._update_gripper_cache(action)
    target=raw.Move.call_args.args[0]
    assert 0<=target<=.099901
    assert action['left_gripper_width']==target
    assert target==pytest.approx(0 if requested<0 else .0999,abs=2e-9)


@pytest.mark.parametrize("width",[float('nan'),float('inf'),.3])
def test_invalid_stop_feedback_never_becomes_a_device_command(width):
    robot,arm,raw,device,state=rig()
    state.width=width
    with pytest.raises(RuntimeError,match='invalid width'):
        robot._left_gripper.Stop()
    device.Command.assert_not_called()
    raw.Stop.assert_not_called()


def test_delivery_failure_is_latched_and_does_not_accept_an_action():
    robot,arm,raw,device,state=rig()
    raw.Move.side_effect=RuntimeError('delivery failed')
    action={'left_gripper_width':.04}
    with pytest.raises(RuntimeError,match='delivery failed'):
        robot._update_gripper_cache(action)
    assert getattr(robot,'_left_gripper_target_width',None) is None
    assert robot._left_gripper_cmd==1.0
    with pytest.raises(RuntimeError,match='reconnect required'):
        robot._left_gripper.Grasp(5.)
    raw.Grasp.assert_not_called()
    assert raw.Move.call_count==1
    # A healthy bounded stop can replace the failed command, without retrying it.
    robot._left_gripper.Stop()
    device.Command.assert_called_once()


def test_failed_stop_is_not_repeated_by_cleanup_or_watchdog():
    robot,arm,raw,device,state=rig()
    device.Command.side_effect=RuntimeError('stop delivery failed')
    with pytest.raises(RuntimeError,match='stop delivery failed'):
        robot._left_gripper.Stop()
    with pytest.raises(RuntimeError,match='no automatic retry'):
        robot._left_gripper.Stop()
    device.Command.assert_called_once()


def test_stop_holds_valid_feedback_without_returning_to_a_narrower_task_range():
    robot,arm,raw,device,state=rig()
    guarded=GuardedGripper(raw,device,'Flexiv-GN01',robot._left_robot_lock,arm,
                           minimum=0,maximum=.05,side='left')
    state.width=.07
    guarded.Stop()
    assert device.Command.call_args.args[1]['targetWidth']==.07


@pytest.mark.parametrize('reported,expected',[(.002000000095,.002),(.0015,.0015),
                                            (.1,.002),(-.001,0.),(float('nan'),0.)])
def test_device_arrival_tolerance_is_bounded_and_does_not_change_width_limits(reported,expected):
    robot,arm,raw,device,state=rig()
    device.params.return_value={'widthTolerance':reported}
    assert robot._left_gripper.settled_width_tolerance()==expected
    robot._left_gripper.Move(.11,.1,5.)
    assert raw.Move.call_args.args[0]==pytest.approx(.0999,abs=2e-9)


def test_faulted_arm_blocks_gripper_and_cartesian_writes():
    robot,arm,raw,device,state=rig()
    arm.fault.return_value=True
    for call in (lambda:robot._left_gripper.Move(.05,.1,10),
                 lambda:robot._left_gripper.Grasp(5),robot._left_gripper.Stop,
                 lambda:robot._send_cartesian_pose_targets(np.zeros(7),np.zeros(7))):
        with pytest.raises(RuntimeError,match='faulted'):
            call()
    raw.Move.assert_not_called();raw.Grasp.assert_not_called()
    device.Command.assert_not_called();arm.SendCartesianMotionForce.assert_not_called()


def test_gripper_sdk_call_cannot_overlap_the_same_arm_stream():
    robot,arm,raw,device,state=rig()
    entered,finished=threading.Event(),threading.Event()
    raw.Grasp.side_effect=lambda _:entered.set()
    def send():
        try:robot._left_gripper.Grasp(5.)
        finally:finished.set()
    with robot._left_robot_lock:
        thread=threading.Thread(target=send);thread.start()
        assert not entered.wait(.03)
    assert finished.wait(1.)
    thread.join()
    assert entered.is_set()
