"""Run candidate method bodies with fakes; no SDK imports, CAN sockets or robot objects."""
import ast
import importlib.util
import os
import re
import sys
import tempfile
from unittest import mock
from collections.abc import Callable
import errno
import math
from pathlib import Path
import threading
import time
from types import SimpleNamespace as NS
from typing import Optional, TypeVar
import unittest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("nero_sdk_installer_test", REPO / "robots/dual_agilex_nero/install_sdk_reliability.py")
installer = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = installer
_spec.loader.exec_module(installer)

FIXTURE_FILLERS = {
    'pyAgxArm/protocols/can_protocol/drivers/nero/default/driver.py': {
        1: '''class Driver:
''',
        252: '''        """
        return None
''',
    },
    'pyAgxArm/protocols/can_protocol/comms/can_comm.py': {
        53: '''class CanCommImpl:
    def __init__(self, config: dict, comm_type: str = "can") -> None:
        self.recv_bus = None
''',
        148: '''    def connect(self, **kwargs):
        if self.recv_bus is not None and self.send_bus is not None:
            return

        common_kwargs = dict(
            channel=self._channel,
            interface=self._interface,
            bitrate=self._bitrate,
            receive_own_messages=self._receive_own_messages,
            local_loopback=self._local_loopback,
        )

        try:
            self.recv_bus = can.interface.Bus(**common_kwargs)
            self.send_bus = self.recv_bus
            self._is_connected = True
            self._is_stopped = False
            self.last_error = None
        except Exception as exc:
            self.last_error = exc
            self.close()
            raise can.CanInitializationError(
                "Failed to open CAN bus "
                "(interface='%s', channel='%s', bitrate=%s)."
                % (self._interface, self._channel, self._bitrate)
            )
''',
        175: '''    def close(self):
        try:
            self.recv_bus.shutdown()
        except Exception:
            pass

        try:
            self.send_bus.shutdown()
        except Exception:
            pass

        self.recv_bus = None
        self.send_bus = None
        self._is_connected = False
        self._is_stopped = True
''',
        207: '''    def recv(self):
        if self.recv_bus is None:
            self.close()
            raise RuntimeError("CAN bus is not connected.")

        try:
            msg = self.recv_bus.recv(self._timeout)
            if msg is not None:
                if not msg.is_error_frame:
                    self.last_error = None
                    self._trigger_callback(msg)
                    return msg
        except Exception as exc:
            self.last_error = exc
            err_kind = self._classify_can_error(exc)
            if err_kind in (errno.ENOBUFS, errno.ENETDOWN):
                return
            self.close()
            raise self.last_error
''',
    },
    'pyAgxArm/protocols/can_protocol/drivers/core/driver_context.py': {
        13: '''class DriverContext:
    def __init__(self, config: dict):
        self.comm = None
''',
        200: '''    def _validate_timeout(self, timeout: float) -> None:
        """Validate common `timeout` argument."""
        if timeout < 0.0:
            raise ValueError("Timeout should be greater than 0.0")

    def _validate_min_interval(self, min_interval: float) -> None:
        """Validate common `min_interval` argument."""
        if min_interval < 0.0:
            raise ValueError("min_interval should be greater than or equal to 0.0")

    def _wait_for_response(self, func: Callable, timeout: float = 1.0):
        """
        Poll `func()` until it returns truthy or timeout expires.

        Returns
        -------
        bool
            True if `func()` returned True before timeout, False otherwise.
        """
        self._validate_timeout(timeout)
        if self.has_comm_error():
            return False

        if timeout == 0.0:
            # Non-blocking mode.
            return func()

        start_time = time.time()
        while time.time() - start_time < timeout:
            if self.has_comm_error():
                return False
            if func():
                return True
            time.sleep(0.0005)
        return False

    def _request_and_get(
        self,
        *,
        request: Callable[[], None],
        is_ready: Callable[[], bool],
        get_value: Callable[[], T],
        clear: Optional[Callable[[], None]]= None,
        timeout: float = 1.0,
        min_interval: float = 0.0,
        stamp_attr: str,
    ):
        """
        Compose "request → wait → read cached value → clear cache" into one template.

        This is intended for query/config APIs that follow a request/response pattern:
        - send a request frame (once per `min_interval`)
        - wait for parser-side cache to be updated (`_wait_for_response`)
        - read and optionally clear cached data

        Notes
        -----
        - `timeout == 0.0` runs `is_ready()` once and returns immediately.
        - This function does NOT change the waiting mechanism; it reuses the existing
          polling implementation in `_wait_for_response`.
        """
        self._validate_timeout(timeout)
        self._validate_min_interval(min_interval)

        def throttle_request() -> None:
            last_ts = self._req_stamp.get(stamp_attr, 0.0)
            now = time.time()
            if now - last_ts >= min_interval:
                request()
                self._req_stamp[stamp_attr] = now

        throttle_request()
        if not self._wait_for_response(is_ready, timeout):
            return None

        value = get_value()
        if clear is not None:
            clear()
        self._req_stamp[stamp_attr] = 0.0
        return value

''',
    },
}

# Reconstruct only the reviewed patch preimage plus unchanged class scaffolding.
# This fixture is self-contained and cannot import or construct a vendor driver.
def pristine_sdk(root):
    contents = {}
    current = None
    old_line = None
    for line in installer.PATCH_PATH.read_text().splitlines(keepends=True):
        if line.startswith("--- a/"):
            current = line[6:].strip()
            contents[current] = {}
            old_line = None
        elif line.startswith("+++ "):
            continue
        elif line.startswith("@@"):
            old_line = int(re.match(r"@@ -(\d+)", line).group(1))
        elif current is not None and old_line is not None:
            if line.startswith((" ", "-")):
                contents[current][old_line] = line[1:]
                old_line += 1
    for relative, lines in contents.items():
        for first, text in FIXTURE_FILLERS[relative].items():
            for number, line in enumerate(text.splitlines(keepends=True), first):
                if number in lines and lines[number] != line:
                    raise AssertionError(f"Conflicting fixture preimage: {relative}:{number}")
                lines[number] = line
        source = ''.join(lines.get(number, '\n') for number in range(1, max(lines)+1))
        ast.parse(source)
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    return root

_fixture_directory = tempfile.TemporaryDirectory(prefix="nero-sdk-unit-")
_fixture_root = pristine_sdk(Path(_fixture_directory.name))
installer.install(_fixture_root, apply=True)
CANDIDATE = _fixture_root / 'pyAgxArm/protocols/can_protocol'

class Message:
    def __init__(self, msg_type='none', msg=None, *, timestamp=0, hz=0):
        self.msg_type, self.msg, self.timestamp, self.hz = msg_type, msg, timestamp, hz

def load_methods(path, name, methods, extra):
    tree = ast.parse(path.read_text())
    cls = next(c for c in tree.body if isinstance(c,ast.ClassDef) and c.name == name)
    selected = [n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in methods]
    for node in selected:
        node.decorator_list=[]
    fake = ast.ClassDef(name='Candidate',bases=[],keywords=[],body=selected,decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[fake],type_ignores=[]))
    ns = dict(extra)
    exec(compile(module,str(path),'exec'),ns)
    return ns['Candidate']

JointDriver = load_methods(CANDIDATE/'drivers/nero/default/driver.py','Driver',['get_joint_angles'],
    dict(MessageAbstract=Message,ArmMsgFeedbackJointStates=NS(type_='joint'),
         Validator=NS(is_joints=lambda values,length: len(values)==length and all(math.isfinite(v) for v in values))))
Comm = load_methods(CANDIDATE/'comms/can_comm.py','CanCommImpl',
    ['send','recv','connect'],dict(Message=Message,errno=errno))
Context = load_methods(CANDIDATE/'drivers/core/driver_context.py','DriverContext',
    ['get_comm_error','has_comm_error','_wait_for_response','_request_and_get',
     '_validate_timeout','_validate_min_interval'],
    dict(time=time,Callable=Callable,Optional=Optional,T=TypeVar('T')))

def joint_driver():
    driver = JointDriver()
    driver._JOINT_NUMS=7
    driver._ctx=NS(fps=NS(get_fps=lambda kind: dict(a=200,b=200,c=199,d=200)[kind]))
    driver._parser=NS()
    for name,indices,kind in [('joint_12',(1,2),'a'),('joint_34',(3,4),'b'),
                              ('joint_56',(5,6),'c'),('joint_7',(7,),'d')]:
        setattr(driver._parser,name,Message(msg=NS(**{f'joint_{i}':i*.1 for i in indices}),
                                          timestamp=100+indices[0],msg_type=kind))
    return driver

class Bus:
    def __init__(self,error=None):
        self.error=error
        self.sent=[]
        self.shutdown_count=0
    def send(self,msg,timeout):
        if self.error: raise self.error
        self.sent.append(msg)
    def recv(self,_):
        return NS(is_error_frame=False,msg='fresh RX')
    def shutdown(self):
        self.shutdown_count+=1

def comm(error=None):
    obj=Comm()
    obj.send_bus=obj.recv_bus=Bus(error)
    obj.last_error=obj.last_tx_error=None
    obj._tx_error_lock=threading.Lock()
    obj._classify_can_error=lambda exc:getattr(exc,'errno',None)
    obj._timeout=1.
    obj._trigger_callback=lambda msg: None
    obj.close=lambda:setattr(obj,'closed',True)
    obj.closed=False
    return obj

class JointTests(unittest.TestCase):
    def test_complete_snapshot_oldest_stamp_and_minimum_rate(self):
        result=joint_driver().get_joint_angles()
        self.assertEqual(result.timestamp,101.)
        self.assertEqual(result.hz,199.)
        self.assertEqual(len(result.msg),7)
    def test_each_missing_part_rejects_partial(self):
        for name in ['joint_12','joint_34','joint_56','joint_7']:
            with self.subTest(name=name):
                obj=joint_driver()
                delattr(obj._parser,name)
                self.assertIsNone(obj.get_joint_angles())
    def test_bad_timestamps_rejected(self):
        for stamp in [0.,-1.,float('nan'),float('inf')]:
            with self.subTest(stamp=stamp):
                obj=joint_driver()
                obj._parser.joint_12.timestamp=stamp
                self.assertIsNone(obj.get_joint_angles())
    def test_nonfinite_joint_rejected(self):
        obj=joint_driver()
        obj._parser.joint_7.msg.joint_7=float('nan')
        self.assertIsNone(obj.get_joint_angles())
    def test_old_part_stays_visible_despite_fresh_joint7(self):
        obj=joint_driver()
        obj._parser.joint_12.timestamp=time.time()-10
        obj._parser.joint_7.timestamp=time.time()
        result=obj.get_joint_angles()
        self.assertGreater(time.time()-result.timestamp,9)
    def test_results_do_not_alias_parser_or_each_other(self):
        obj=joint_driver()
        first=obj.get_joint_angles()
        obj._parser.joint_12.msg.joint_1=8.
        second=obj.get_joint_angles()
        self.assertIsNot(first,second)
        self.assertIsNot(first.msg,second.msg)
        self.assertEqual(first.msg[0],.1)
        second.msg[0]=99
        self.assertEqual(obj.get_joint_angles().msg[0],8.)

class TransmitTests(unittest.TestCase):
    def test_successful_send_preserves_none_result(self):
        obj=comm()
        self.assertIsNone(obj.send('frame'))
        self.assertEqual(obj.send_bus.sent,['frame'])
        self.assertIsNone(obj.last_tx_error)
    def test_enobufs_and_enetdown_raise_and_latch(self):
        for code in [errno.ENOBUFS,errno.ENETDOWN]:
            with self.subTest(code=code):
                fault=OSError(code,'synthetic CAN failure')
                obj=comm(fault)
                with self.assertRaises(OSError):obj.send('frame')
                self.assertIs(obj.last_tx_error,fault)
                self.assertFalse(obj.closed)
    def test_rx_cannot_clear_transmit_latch_or_make_context_healthy(self):
        obj=comm(OSError(errno.ENOBUFS,'full'))
        with self.assertRaises(OSError):obj.send('frame')
        fault=obj.last_tx_error
        self.assertIsNotNone(obj.recv())
        self.assertIsNone(obj.last_error)
        self.assertIs(obj.last_tx_error,fault)
        ctx=Context()
        ctx.comm=obj
        self.assertTrue(ctx.has_comm_error())
        self.assertIs(ctx.get_comm_error(),fault)
    def test_fault_latch_blocks_later_send_even_if_bus_recovers(self):
        obj=comm(OSError(errno.ENOBUFS,'full'))
        with self.assertRaises(OSError):obj.send('bad')
        obj.send_bus.error=None
        with self.assertRaises(RuntimeError):obj.send('later')
        self.assertEqual(obj.send_bus.sent,[])
    def test_hard_error_closes_and_still_raises(self):
        obj=comm(OSError(errno.ENODEV,'gone'))
        with self.assertRaises(OSError):obj.send('frame')
        self.assertTrue(obj.closed)
        self.assertIsNotNone(obj.last_tx_error)
    def test_missing_bus_is_latched_error(self):
        obj=comm()
        obj.send_bus=None
        with self.assertRaises(RuntimeError):obj.send('frame')
        self.assertIsNotNone(obj.last_tx_error)
    def test_partial_command_burst_aborts_on_first_failure(self):
        obj=comm()
        sent_count=0
        def send(msg,timeout):
            nonlocal sent_count
            sent_count+=1
            if sent_count==3:raise OSError(errno.ENOBUFS,'third CAN part failed')
        obj.send_bus.send=send
        with self.assertRaises(OSError):
            for item in range(5):obj.send(item)
        self.assertEqual(sent_count,3)
    def test_query_send_failure_propagates_no_false_ack(self):
        obj=comm(OSError(errno.ENOBUFS,'full'))
        ctx=Context()
        ctx.comm=obj
        ctx._req_stamp={}
        with self.assertRaises(OSError):
            ctx._request_and_get(request=lambda:obj.send('query'),is_ready=lambda:True,
                                 get_value=lambda:'stale ACK',stamp_attr='test')
    def test_connect_noop_does_not_clear_latch(self):
        obj=comm(OSError(errno.ENOBUFS,'full'))
        with self.assertRaises(OSError):obj.send('frame')
        old=obj.last_tx_error
        obj.connect()
        self.assertIs(obj.last_tx_error,old)
    def test_real_reconnect_clears_latch_and_allows_new_session(self):
        obj=comm(OSError(errno.ENOBUFS,'full'))
        with self.assertRaises(OSError):obj.send('frame')
        obj.send_bus=obj.recv_bus=None
        obj._channel='fake_can'
        obj._interface='fake'
        obj._bitrate=1000000
        obj._receive_own_messages=False
        obj._local_loopback=False
        # The extracted connect method receives a bus factory fake, never python-can.
        obj.connect.__globals__['can']=NS(interface=NS(Bus=lambda **kwargs:Bus()),
                                         CanInitializationError=RuntimeError)
        obj.connect()
        self.assertIsNone(obj.last_tx_error)
        self.assertIsNone(obj.send('new session'))
        self.assertEqual(obj.send_bus.sent,['new session'])

class InstallerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="nero-sdk-installer-test-")
        self.addCleanup(self.directory.cleanup)
        self.root = pristine_sdk(Path(self.directory.name))
        self.original = {relative: (self.root / relative).read_bytes() for relative in installer.TARGETS}

    def assert_original(self):
        self.assertEqual({relative: (self.root / relative).read_bytes() for relative in installer.TARGETS},
                         self.original)

    def test_default_dry_run_changes_no_sdk_files_or_backups(self):
        result = installer.install(self.root)
        self.assertFalse(result['apply'])
        self.assertFalse(result['already_installed'])
        self.assert_original()
        self.assertEqual(sum(path.is_file() for path in self.root.rglob('*')),3)

    def test_apply_preserves_sha_backups_permissions_and_is_idempotent(self):
        for relative in installer.TARGETS:
            os.chmod(self.root / relative,0o640)
        first = installer.install(self.root,apply=True)
        self.assertFalse(first['already_installed'])
        for info,relative in zip(first['files'],installer.TARGETS):
            path = self.root / relative
            self.assertEqual(Path(info['backup']).read_bytes(),self.original[relative])
            self.assertEqual(installer.sha256(path.read_bytes()),info['result_sha256'])
            self.assertEqual(path.stat().st_mode & 0o777,0o640)
        backups = {path:path.read_bytes() for path in self.root.rglob('*before-nero-sdk*')}
        second = installer.install(self.root,apply=True)
        self.assertTrue(second['already_installed'])
        self.assertEqual({path:path.read_bytes() for path in self.root.rglob('*before-nero-sdk*')},backups)

    def test_unknown_context_fails_closed(self):
        path = self.root / installer.TARGETS[0]
        path.write_text(path.read_text().replace('self._joint_angles.msg[0]', 'self.unsupported[0]'))
        before = {relative:(self.root / relative).read_bytes() for relative in installer.TARGETS}
        with self.assertRaisesRegex(ValueError,'unknown or partially patched'):
            installer.install(self.root,apply=True)
        self.assertEqual(before,{relative:(self.root / relative).read_bytes() for relative in installer.TARGETS})
        self.assertFalse(list(self.root.rglob('*before-nero-sdk*')))

    def test_partially_installed_patch_is_not_silently_completed(self):
        _,plans,_ = installer.prepare(self.root)
        (self.root / plans[0].relative).write_bytes(plans[0].updated)
        with self.assertRaisesRegex(ValueError,'partially patched'):
            installer.install(self.root,apply=True)
        self.assertFalse(list(self.root.rglob('*before-nero-sdk*')))

    def test_source_change_after_staging_is_preserved_and_refused(self):
        real_prepare = installer.prepare
        changed = self.root / installer.TARGETS[0]
        def mutate(root):
            result = real_prepare(root)
            changed.write_bytes(changed.read_bytes()+b'\n# concurrent edit\n')
            return result
        with mock.patch.object(installer,'prepare',side_effect=mutate):
            with self.assertRaisesRegex(RuntimeError,'changed after review'):
                installer.install(self.root,apply=True)
        self.assertTrue(changed.read_bytes().endswith(b'# concurrent edit\n'))
        self.assertFalse(list(self.root.rglob('*before-nero-sdk*')))

    def test_symlink_source_is_refused(self):
        path = self.root / installer.TARGETS[0]
        alternate = path.with_name('elsewhere.py')
        alternate.write_bytes(path.read_bytes())
        path.unlink()
        path.symlink_to(alternate)
        with self.assertRaisesRegex(ValueError,'symbolic link'):
            installer.install(self.root,apply=True)
        self.assertTrue(path.is_symlink())

    def test_backup_conflict_preserves_all_sources(self):
        _,plans,_ = installer.prepare(self.root)
        plans[0].backup_path(self.root).write_text('not the original source')
        with self.assertRaises(FileExistsError):
            installer.install(self.root,apply=True)
        self.assert_original()

    def test_symlink_backup_is_refused(self):
        _,plans,_ = installer.prepare(self.root)
        plans[0].backup_path(self.root).symlink_to(self.root / plans[0].relative)
        with self.assertRaises(FileExistsError):
            installer.install(self.root,apply=True)
        self.assert_original()

    def test_invalid_staged_python_never_reaches_sources(self):
        real_patch = installer._patch
        def corrupt(stage,**kwargs):
            result = real_patch(stage,**kwargs)
            if not kwargs.get('dry_run',False) and result.returncode == 0:
                (stage / installer.TARGETS[0]).write_text('this is invalid Python !')
            return result
        with mock.patch.object(installer,'_patch',side_effect=corrupt):
            with self.assertRaises(SyntaxError):
                installer.install(self.root,apply=True)
        self.assert_original()
        self.assertFalse(list(self.root.rglob('*before-nero-sdk*')))

    def test_failed_second_replacement_rolls_back_owned_first_file(self):
        real_replace = installer._atomic_replace
        calls = 0
        def fail_second(*args):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError('simulated second-file write failure')
            return real_replace(*args)
        with mock.patch.object(installer,'_atomic_replace',side_effect=fail_second):
            with self.assertRaisesRegex(OSError,'second-file'):
                installer.install(self.root,apply=True)
        self.assert_original()
        self.assertEqual(len(list(self.root.rglob('*before-nero-sdk*'))),3)

    def test_missing_patch_tool_is_read_only_failure(self):
        with mock.patch.object(installer.shutil,'which',return_value=None):
            with self.assertRaisesRegex(RuntimeError,'patch executable'):
                installer.install(self.root,apply=True)
        self.assert_original()

    def test_patch_cannot_expand_reviewed_file_scope(self):
        bad_patch = self.root / 'different.patch'
        bad_patch.write_text(installer.PATCH_PATH.read_text().replace(
            '+++ b/pyAgxArm/protocols/can_protocol/drivers/nero/default/driver.py',
            '+++ b/../../unreviewed.py'))
        with mock.patch.object(installer,'PATCH_PATH',bad_patch):
            with self.assertRaisesRegex(ValueError,'reviewed file list'):
                installer.install(self.root,apply=True)
        self.assert_original()


if __name__=='__main__':
    unittest.main(verbosity=2)
