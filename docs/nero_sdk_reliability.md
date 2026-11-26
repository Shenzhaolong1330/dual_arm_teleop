# Nero SDK feedback and CAN transmit reliability

The installer applies three reviewed SDK changes without importing the SDK or
opening CAN. It does not start, stop, restart or enable the robot server. Motion
limits, command rates, CAN IDs, joint units and the public message type are
unchanged.

`get_joint_angles()` now requires all four joint feedback components, copies the
seven values into a new result, and uses the oldest component timestamp. One fresh
joint 7 message can no longer hide stale joints 1–6. The reported rate is the
minimum of the four component rates. The result is a conservative freshness
snapshot; CAN components are not claimed to have identical sampling times.

CAN transmit exceptions, including `ENOBUFS` and `ENETDOWN`, now propagate to the
caller and latch separately from receive errors. Receiving a frame does not prove
that an earlier command was sent and cannot clear that TX latch. Subsequent sends
fail until a genuine close/reconnect starts a new communication session. Calling
`connect()` on an already open bus does not reset the latch. The existing servo
worker then exposes an asynchronous fault rather than silently advancing its
last-sent command. Already sent parts of a CAN command cannot be rolled back.

The CAN change affects all writers using the same communication object, including
gripper and startup/configuration queries. A send failure aborts SDK query APIs
instead of allowing an old cached ACK to look successful. Server startup logs and
rethrows these exceptions; its existing gripper wrappers return `False`, which
callers must respect. This patch does not make the legacy zero-joint startup
fallback into a validated robot observation.

## Review and install

Keep `install_sdk_reliability.py` and `sdk_reliability.patch` in the same directory.
`--sdk-root` names the parent directory containing `pyAgxArm`. For the NUC runtime:

```bash
python3 /path/to/install_sdk_reliability.py \
  --sdk-root /home/dc/szl_ws/nero-runtime/src/agilex_teleop
```

This default dry-run creates only temporary staged copies. It runs GNU `patch`
with zero fuzz and validates the resulting Python AST/syntax. It prints the
source/result SHA256 values and proposed backup paths without writing SDK files.
Unexpected patch context, partial installations, unsafe symlinks and syntax errors
are rejected. Unrelated source text outside the patch is preserved.

After reviewing that output, explicitly apply the staged change:

```bash
python3 /path/to/install_sdk_reliability.py \
  --sdk-root /home/dc/szl_ws/nero-runtime/src/agilex_teleop --apply
```

The installer checks source hashes, file identities and permissions again before
writing; concurrent source edits cause refusal. Every changed file first receives
a same-directory backup named
`<filename>.before-nero-sdk-reliability-v1.<original_sha256>`. Existing backup
contents must match that SHA. Validated replacements use atomic rename and retain
file permissions. If a later replacement fails, already written files are rolled
back only when their contents still match this installer's output; concurrent
edits are preserved and reported for manual review.

Applying a fully installed patch again is a safe no-op. A mixed original/patched
tree is rejected so that an interrupted or manually edited installation remains
visible. The installer never restarts the running service; a previously imported
SDK remains the running version until a separately controlled server restart.

The three deployment files are:

- `pyAgxArm/protocols/can_protocol/drivers/nero/default/driver.py`
- `pyAgxArm/protocols/can_protocol/comms/can_comm.py`
- `pyAgxArm/protocols/can_protocol/drivers/core/driver_context.py`

## Offline verification

```bash
python3 tests/test_nero_sdk_reliability.py
```

These tests reconstruct a self-contained patch fixture and run the candidate
method bodies against fake messages/buses. They do not import the vendor SDK,
create a robot object or open CAN. Sixteen SDK behavior checks cover complete and
stale feedback, independent copies, send exceptions, sticky TX faults, partial
bursts, query failures and session reset. Twelve installer checks cover dry-run,
idempotence, backups, permissions, changed sources, partial patches, symlinks,
syntax validation, scoped patch targets and rollback. Offline results do not
establish physical robot accuracy or response speed.
