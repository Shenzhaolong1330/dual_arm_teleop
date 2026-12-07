# Quest Touch and optical wrist reader

The native activity publishes headset tracking and button input to Android logcat. It reads each side in OpenXR local-floor space, using local space if the runtime lacks local-floor support. Both sources share a single predicted display time. The activity requests hand tracking and discovers multimodal capability at runtime.

## Build on Linux

The station build used NDK r21e (21.4.7075529), Android build-tools 30.0.3, the API 26 platform jar, OpenJDK 17, and Khronos Android loader 1.1.53. The packaged app targets API 32. The builder checks the AAR SHA-256, compiles for arm64, includes the license notices, signs with an Android development key, and verifies the APK. Use the same development key when updating an installed copy.

```bash
curl -fLo /tmp/quest-openxr-1.1.53.aar \
  https://repo.maven.apache.org/maven2/org/khronos/openxr/openxr_loader_for_android/1.1.53/openxr_loader_for_android-1.1.53.aar
python teleoperators/oculus_teleoperator/oculus/quest_multimodal/build.py \
  --ndk "$ANDROID_NDK_ROOT" --build-tools "$ANDROID_BUILD_TOOLS" \
  --android-jar "$ANDROID_PLATFORM_JAR" --java "$JAVA_HOME/bin/java" \
  --openxr-aar /tmp/quest-openxr-1.1.53.aar --keystore "$ANDROID_DEBUG_KEYSTORE" \
  --output outputs/quest-reader/tracking-multimodal.apk
```

The station uses the public Android development key included in the Berkeley reader source at revision `2cf70ab489348f68a25a40e0ce0878de3f587c3a` under `app_source/Projects/Android/android.debug.keystore`.

## Read the current state

```bash
adb install -r outputs/quest-reader/tracking-multimodal.apk
adb shell am start -n com.rail.oculus.teleop.multimodal/android.app.NativeActivity
adb logcat -T 1 -s QuestTrackingStatus:I QuestTouchOptical:I
```

The green indicator for each source means the position and orientation are both tracked and valid. The dedicated package and log tags allow the original Touch-only APK to stay installed.

| Field | Meaning |
| --- | --- |
| `lg`, `rg` | Physical Touch-family interaction profile, active grip action and valid + tracked grip position and orientation. The normal hand user path takes priority over a genuinely tracked detached-controller path. |
| `lw`, `rw` | Active wrist from a hand tracker created with only the unobstructed source, confirmed as unobstructed on this frame. Wrist position and orientation both satisfy the tracked + valid check. |
| `trackingGripProtocol`, `opticalFallbackProtocol` | The grip revision is 2. Optical capability is 1 after the multimodal session resumes successfully with one or more camera-only tracker handles. Individual poses require live observations. |
| `frameTimeUs`, `trackingSession`, `recenterCount` | Predicted display time in microseconds, session-start monotonic timestamp in microseconds and reference-change counter. Losing foreground focus also advances the counter. |
| `lDetached`, `rDetached` | Value 1 indicates a selected detached grip or an exclusively detached physical controller profile. Value 0 indicates the normal hand path. The marker is omitted when the path is unknown. |
| `focused`, `lRemote`, `rRemote` | Foreground OpenXR session and detected physical interaction profiles. A detected profile can remain present while the pose has lost tracking. |

`QuestTrackingStatus` reports profile presence, action activity and OpenXR location flags for both physical paths on each transition. `flags=0xf` has both tracked and valid components. `0x3` has only the valid components, and `0x0` has none. The reader emits an empty pose set while unfocused. The optical wrist represents the user's hand, so the host calibrates the wrist-to-grip transform during overlapping observations.

The GLES dashboard and NativeActivity setup derive from the MIT-licensed Quest Hand Tracking Probe at commit `186c55b73450006568d2c62d83216f741db1b400`. Meta's sample at commit `bbed2f20e38a5df7113630771c83cb8279e4fc26` documents the held and detached OpenXR action paths. [Quest Hand Tracking Probe](https://github.com/alferiko/quest-hand-tracking-probe/tree/186c55b73450006568d2c62d83216f741db1b400) · [Meta OpenXR sample](https://github.com/meta-quest/Meta-OpenXR-SDK/blob/bbed2f20e38a5df7113630771c83cb8279e4fc26/Samples/XrSamples/XrHandsAndControllers/Src/main.cpp) · [Meta hand data sources](https://developers.meta.com/vr/documentation/native/android/native-capsense/)
