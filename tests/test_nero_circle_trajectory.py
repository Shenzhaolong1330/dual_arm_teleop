"""Check the physical evaluation envelope and smooth trajectory boundaries."""
import numpy as np
import pytest
from robots.dual_agilex_nero.evaluate_circle import trajectory, evaluation_offset, DURATION


@pytest.mark.parametrize('plane,axis',[('xy',1),('xz',2)])
def test_circle_stays_in_reviewed_envelope_and_returns_without_rotation(plane,axis):
    values=np.array([trajectory(t,plane)[0] for t in np.linspace(0,DURATION+3,2301)])
    assert np.max(np.linalg.norm(values[:,:3],axis=1))<=.010000001
    np.testing.assert_array_equal(values[:,3:],0)
    np.testing.assert_array_equal(values[:,3-axis],0)
    np.testing.assert_array_equal(values[[0,-1]],0)
    assert np.max(np.linalg.norm(np.diff(values[:,:3],axis=0)/.01,axis=1))<.019


@pytest.mark.parametrize('boundary',[1.,2.,18.,19.,20.])
def test_no_position_velocity_or_acceleration_jump_at_phase_boundaries(boundary):
    h=1e-4
    def p(t):return trajectory(t,'xy')[0]
    v_left=(p(boundary)-p(boundary-h))/h
    v_right=(p(boundary+h)-p(boundary))/h
    a_left=(p(boundary)-2*p(boundary-h)+p(boundary-2*h))/h**2
    a_right=(p(boundary+2*h)-2*p(boundary+h)+p(boundary))/h**2
    assert np.linalg.norm(v_left-v_right)<1e-5
    assert np.linalg.norm(a_left-a_right)<.001


@pytest.mark.parametrize('radius,period',[(.02,6.),(.03,12.),(.05,12.)])
def test_larger_circle_profile_keeps_boundaries_and_delta_envelope(radius,period):
    end=4+2*period
    values=np.array([trajectory(t,'xz',radius,period)[0]
                     for t in np.arange(0,end+3+.001,.02)])
    assert np.max(np.linalg.norm(values[:,:3],axis=1))<=radius+1e-12
    assert np.max(np.linalg.norm(np.diff(values,axis=0),axis=1))<.038*radius
    np.testing.assert_array_equal(values[[0,-1]],0)
    np.testing.assert_array_equal(values[:,3:],0)
    for boundary in (1.,2.,2+2*period,3+2*period,end):
        h=1e-4
        def p(t):return trajectory(t,'xz',radius,period)[0]
        vl=(p(boundary)-p(boundary-h))/h
        vr=(p(boundary+h)-p(boundary))/h
        al=(p(boundary)-2*p(boundary-h)+p(boundary-2*h))/h**2
        ar=(p(boundary+2*h)-2*p(boundary+h)+p(boundary))/h**2
        assert np.linalg.norm(vl-vr)<1e-5
        assert np.linalg.norm(al-ar)<.003


@pytest.mark.parametrize('radius,period',[(.051,8.),(.004,8.),(.02,5.),(.02,float('nan'))])
def test_unreviewed_circle_profile_is_rejected(radius,period):
    with pytest.raises(ValueError):
        trajectory(0,'xy',radius,period)


def test_micro_probe_is_small_and_has_exact_final_zero_hold():
    start=4+2*12+3
    values=np.array([evaluation_offset(t,'xz',.05,12,True)[0]
                     for t in np.arange(start,start+9+.001,.02)])
    assert np.max(np.linalg.norm(values[:,:3],axis=1))<=.000300001
    assert np.max(np.linalg.norm(np.diff(values,axis=0),axis=1))<.000023
    np.testing.assert_array_equal(values[:,1:],0)
    np.testing.assert_array_equal(evaluation_offset(start+6,'xz',.05,12,True)[0],0)
