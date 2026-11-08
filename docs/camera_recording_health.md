# Camera failures during recording

Franka, Flexiv and Nero require every configured camera to provide fresh SDK
reads. A camera read exception, an empty image, or no new frame within
`camera_frame_timeout_sec` (default **0.5 s**) raises `CameraStreamError`.
Franka/Flexiv background readers latch the first failure; the recording loop
cannot continue using their last cached RGB. Nero applies the same policy to
its synchronous reads. Repeated identical pixels from successful reads are
valid, so a stationary scene does not trigger an error.

The recorder checks camera health before sending normal actions, appending
frames, and saving an episode. On a camera fault it exits with status 1,
disconnects the teleoperator/robot through the existing cleanup path, discards
the current unsaved episode buffer/images, and finalizes previously saved
episodes. It does not prompt to delete the dataset, trigger a home movement,
silently reconnect, or resume the failed episode. Repair the camera/USB
connection and restart the recording process. Configuration/source changes
take effect on the next process launch.

The 0.5 s limit describes camera freshness checked by the recording loop;
SDK/RPC calls and cleanup can take additional time to return. This is a data
integrity mechanism, not a hardware emergency stop. It uses successful SDK
reads and host monotonic time. It does not record hardware frame IDs or prove
cross-camera exposure synchronization. An SDK that falsely returns an old
frame as a new successful read needs a separate source-frame-ID guard.

Offline regression tests cover cached-frame rejection after a read error,
stalled readers, all-camera completeness, stationary scenes, both background
reader implementations, synchronous read failures, and save-boundary rejection
with preservation of the saved-episode count. These are unit tests; they do not
replace an end-to-end recording or an unplug/replug test with hardware after
the USB problem has been repaired.
