// NativeActivity, GLES and dashboard adapted from alferiko/quest-hand-tracking-probe (MIT, see
// LICENSE-probe).
#define XR_USE_PLATFORM_ANDROID
#define XR_USE_GRAPHICS_API_OPENGL_ES
#include <jni.h>
#include <EGL/egl.h>
#include <GLES3/gl3.h>
#include <openxr/openxr.h>
#include <openxr/openxr_platform.h>
#include <android_native_app_glue.h>
#include <android/log.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <sstream>
#include <iomanip>

static void note(const char *fmt, ...) {
    char buf[2048];
    va_list args;
    va_start(args, fmt);
    vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    __android_log_print(ANDROID_LOG_INFO, "QuestTrackingStatus", "%s", buf);
}
static void check(XrResult r, const char *call) {
    if (XR_FAILED(r)) {
        note("ERROR %s result=%d", call, r);
        throw std::runtime_error(call);
    }
}
#define XR(call) check((call), #call)
template <class T> static T proc(XrInstance instance, const char *name) {
    PFN_xrVoidFunction f{};
    XR(xrGetInstanceProcAddr(instance, name, &f));
    return reinterpret_cast<T>(f);
}
static XrPosef identity() {
    XrPosef p{};
    p.orientation.w = 1;
    return p;
}

// Small, dependency-free bitmap dashboard. RGBA bytes match GL_RGBA.
constexpr int W = 256, H = 112;
constexpr uint32_t BG = 0xff17110c, WHITE = 0xffe9e3dd, GRAY = 0xffaaa096, GREEN = 0xff87ee6a;
struct Canvas {
    std::vector<uint32_t> pixels = std::vector<uint32_t>(W * H, BG);
    void rect(int x, int y, int w, int h, uint32_t c) {
        for (int yy = std::max(0, y); yy < std::min(H, y + h); ++yy)
            for (int xx = std::max(0, x); xx < std::min(W, x + w); ++xx)
                pixels[(H - 1 - yy) * W + xx] = c;
    }
    void text(int x, int y, const std::string &s, uint32_t color = WHITE, int scale = 3) {
        // Five column glyphs, bits bottom-to-top within seven rows.
        static const char *chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-.:/=?+()";
        static const uint8_t font[][5] = {
            {126, 17, 17, 17, 126}, {127, 73, 73, 73, 54}, {62, 65, 65, 65, 34},  {127, 65, 65, 34, 28},
            {127, 73, 73, 73, 65},  {127, 9, 9, 9, 1},     {62, 65, 73, 73, 122}, {127, 8, 8, 8, 127},
            {0, 65, 127, 65, 0},    {32, 64, 65, 63, 1},   {127, 8, 20, 34, 65},  {127, 64, 64, 64, 64},
            {127, 2, 12, 2, 127},   {127, 4, 8, 16, 127},  {62, 65, 65, 65, 62},  {127, 9, 9, 9, 6},
            {62, 65, 81, 33, 94},   {127, 9, 25, 41, 70},  {70, 73, 73, 73, 49},  {1, 1, 127, 1, 1},
            {63, 64, 64, 64, 63},   {31, 32, 64, 32, 31},  {63, 64, 56, 64, 63},  {99, 20, 8, 20, 99},
            {7, 8, 112, 8, 7},      {97, 81, 73, 69, 67},  {62, 81, 73, 69, 62},  {0, 66, 127, 64, 0},
            {66, 97, 81, 73, 70},   {33, 65, 69, 75, 49},  {24, 20, 18, 127, 16}, {39, 69, 69, 69, 57},
            {60, 74, 73, 73, 48},   {1, 113, 9, 5, 3},     {54, 73, 73, 73, 54},  {6, 73, 73, 41, 30},
            {8, 8, 8, 8, 8},        {0, 96, 96, 0, 0},     {0, 54, 54, 0, 0},     {32, 16, 8, 4, 2},
            {20, 20, 20, 20, 20},   {2, 1, 81, 9, 6},      {8, 8, 62, 8, 8},      {0, 28, 34, 65, 0},
            {0, 65, 34, 28, 0}};
        for (char c : s) {
            const char *f = strchr(chars, c);
            if (c != ' ' && f) {
                for (int col = 0; col < 5; ++col)
                    for (int row = 0; row < 7; ++row)
                        if (font[f - chars][col] & (1 << row))
                            rect(x + col * scale, y + row * scale, scale, scale, color);
            }
            x += 6 * scale;
        }
    }
};
struct Reader {
    android_app *app;
    XrInstance instance{};
    XrSystemId system{};
    XrSession session{};
    XrSpace viewSpace{}, localSpace{};

    XrSwapchain swapchain{};
    XrReferenceSpaceType trackingSpaceType = XR_REFERENCE_SPACE_TYPE_LOCAL;
    bool hasSource = false, hasHands = false, hasMulti = false, multiSupported = false, hasPlus = false,
         hasPro = false, hasDetached = false;
    bool running = false, exit = false, focused = false;
    XrResult multiResult = XR_ERROR_FEATURE_UNSUPPORTED;
    PFN_xrResumeSimultaneousHandsAndControllersTrackingMETA resume{};
    PFN_xrCreateHandTrackerEXT createHand{};
    PFN_xrDestroyHandTrackerEXT destroyHand{};
    PFN_xrLocateHandJointsEXT locateHand{};
    XrHandTrackerEXT optical[2]{};
    EGLDisplay display = EGL_NO_DISPLAY;
    EGLContext context = EGL_NO_CONTEXT;
    EGLSurface surface = EGL_NO_SURFACE;
    std::vector<XrSwapchainImageOpenGLESKHR> images;
    std::vector<uint64_t> uploaded;
    unsigned generation = 1;
    Canvas canvas;
    int lastStatus = -1;
    std::string lastGripStatus[2];
    int64_t sessionId = 0, recenterCount = 0;
    std::vector<XrTime> referenceChanges;
    XrActionSet actionSet{};
    XrAction grip{}, detachedGrip{}, trigger{}, squeeze{}, triggerPress{}, squeezePress{}, buttonA{},
        buttonB{}, stickPress{}, thumbProximity{}, stick{};
    XrPath users[2]{}, detachedUsers[2]{};
    std::vector<XrPath> touchProfiles;
    XrSpace gripSpaces[2]{}, detachedSpaces[2]{};
    explicit Reader(android_app *a) : app(a) {}
    ~Reader() {
        for (auto h : optical)
            if (h && destroyHand)
                destroyHand(h);
        for (auto s : gripSpaces)
            if (s)
                xrDestroySpace(s);
        for (auto s : detachedSpaces)
            if (s)
                xrDestroySpace(s);
        if (swapchain)
            xrDestroySwapchain(swapchain);
        if (viewSpace)
            xrDestroySpace(viewSpace);
        if (localSpace)
            xrDestroySpace(localSpace);
        if (session)
            xrDestroySession(session);
        if (actionSet)
            xrDestroyActionSet(actionSet);
        if (instance)
            xrDestroyInstance(instance);
        if (display != EGL_NO_DISPLAY) {
            eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
            if (context != EGL_NO_CONTEXT)
                eglDestroyContext(display, context);
            if (surface != EGL_NO_SURFACE)
                eglDestroySurface(display, surface);
            eglTerminate(display);
        }
    }
    void init() {
        auto loader = proc<PFN_xrInitializeLoaderKHR>(XR_NULL_HANDLE, "xrInitializeLoaderKHR");
        XrLoaderInitInfoAndroidKHR li{XR_TYPE_LOADER_INIT_INFO_ANDROID_KHR};
        li.applicationVM = app->activity->vm;
        li.applicationContext = app->activity->clazz;
        XR(loader(reinterpret_cast<XrLoaderInitInfoBaseHeaderKHR *>(&li)));
        uint32_t n = 0;
        XR(xrEnumerateInstanceExtensionProperties(nullptr, 0, &n, nullptr));
        std::vector<XrExtensionProperties> props(n, {XR_TYPE_EXTENSION_PROPERTIES});
        XR(xrEnumerateInstanceExtensionProperties(nullptr, n, &n, props.data()));
        auto has = [&](const char *name) {
            return std::any_of(props.begin(), props.end(),
                               [&](auto &p) { return strcmp(p.extensionName, name) == 0; });
        };

        std::vector<const char *> exts = {XR_KHR_ANDROID_CREATE_INSTANCE_EXTENSION_NAME,
                                          XR_KHR_OPENGL_ES_ENABLE_EXTENSION_NAME};
        auto optional = [&](const char *name) {
            bool yes = has(name);
            if (yes)
                exts.push_back(name);
            return yes;
        };
        const bool hasFloor = optional(XR_EXT_LOCAL_FLOOR_EXTENSION_NAME);
        const bool hasThumbProximity = optional(XR_FB_TOUCH_CONTROLLER_PROXIMITY_EXTENSION_NAME);
        hasHands = optional(XR_EXT_HAND_TRACKING_EXTENSION_NAME);
        hasSource = hasHands && optional(XR_EXT_HAND_TRACKING_DATA_SOURCE_EXTENSION_NAME);
        hasMulti = optional(XR_META_SIMULTANEOUS_HANDS_AND_CONTROLLERS_EXTENSION_NAME);
        hasPlus = optional(XR_META_TOUCH_CONTROLLER_PLUS_EXTENSION_NAME);
        hasPro = optional(XR_FB_TOUCH_CONTROLLER_PRO_EXTENSION_NAME);
        hasDetached = optional(XR_META_DETACHED_CONTROLLERS_EXTENSION_NAME);
        XrInstanceCreateInfoAndroidKHR ai{XR_TYPE_INSTANCE_CREATE_INFO_ANDROID_KHR};
        ai.applicationVM = app->activity->vm;
        ai.applicationActivity = app->activity->clazz;
        XrInstanceCreateInfo ci{XR_TYPE_INSTANCE_CREATE_INFO};
        ci.next = &ai;
        strcpy(ci.applicationInfo.applicationName, "Touch Optical Reader");
        ci.applicationInfo.apiVersion = XR_MAKE_VERSION(1, 0, 0);
        ci.enabledExtensionCount = exts.size();
        ci.enabledExtensionNames = exts.data();
        XR(xrCreateInstance(&ci, &instance));
        XrInstanceProperties ip{XR_TYPE_INSTANCE_PROPERTIES};
        XR(xrGetInstanceProperties(instance, &ip));
        note("RUNTIME %s version=%llu", ip.runtimeName, (unsigned long long)ip.runtimeVersion);
        XrSystemGetInfo gi{XR_TYPE_SYSTEM_GET_INFO};
        gi.formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
        XR(xrGetSystem(instance, &gi, &system));
        XrSystemHandTrackingPropertiesEXT hp{XR_TYPE_SYSTEM_HAND_TRACKING_PROPERTIES_EXT};
        XrSystemSimultaneousHandsAndControllersPropertiesMETA mp{
            XR_TYPE_SYSTEM_SIMULTANEOUS_HANDS_AND_CONTROLLERS_PROPERTIES_META};
        XrSystemProperties sp{XR_TYPE_SYSTEM_PROPERTIES};
        if (hasHands) {
            sp.next = &hp;
            if (hasMulti)
                hp.next = &mp;
        } else if (hasMulti)
            sp.next = &mp;
        XR(xrGetSystemProperties(instance, system, &sp));
        hasHands = hasHands && hp.supportsHandTracking;
        multiSupported = hasMulti && mp.supportsSimultaneousHandsAndControllers;
        note("SYSTEM %s hands=%d dataSource=%d multimodal=%d", sp.systemName, hasHands, hasSource,
             multiSupported);
        auto requirements =
            proc<PFN_xrGetOpenGLESGraphicsRequirementsKHR>(instance, "xrGetOpenGLESGraphicsRequirementsKHR");
        XrGraphicsRequirementsOpenGLESKHR req{XR_TYPE_GRAPHICS_REQUIREMENTS_OPENGL_ES_KHR};
        XR(requirements(instance, system, &req));
        display = eglGetDisplay(EGL_DEFAULT_DISPLAY);
        if (!eglInitialize(display, nullptr, nullptr))
            throw std::runtime_error("eglInitialize");
        const EGLint attrs[] = {EGL_RENDERABLE_TYPE,
                                EGL_OPENGL_ES3_BIT,
                                EGL_SURFACE_TYPE,
                                EGL_PBUFFER_BIT,
                                EGL_RED_SIZE,
                                8,
                                EGL_GREEN_SIZE,
                                8,
                                EGL_BLUE_SIZE,
                                8,
                                EGL_ALPHA_SIZE,
                                8,
                                EGL_NONE};
        EGLConfig config{};
        EGLint count = 0;
        if (!eglChooseConfig(display, attrs, &config, 1, &count) || !count)
            throw std::runtime_error("eglChooseConfig");
        EGLint ca[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
        context = eglCreateContext(display, config, EGL_NO_CONTEXT, ca);
        EGLint pa[] = {EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE};
        surface = eglCreatePbufferSurface(display, config, pa);
        if (!eglMakeCurrent(display, surface, surface, context))
            throw std::runtime_error("eglMakeCurrent");
        XrGraphicsBindingOpenGLESAndroidKHR binding{XR_TYPE_GRAPHICS_BINDING_OPENGL_ES_ANDROID_KHR};
        binding.display = display;
        binding.config = config;
        binding.context = context;
        XrSessionCreateInfo si{XR_TYPE_SESSION_CREATE_INFO};
        si.next = &binding;
        si.systemId = system;
        XR(xrCreateSession(instance, &si, &session));
        XrReferenceSpaceCreateInfo rs{XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
        rs.poseInReferenceSpace = identity();
        rs.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_VIEW;
        XR(xrCreateReferenceSpace(session, &rs, &viewSpace));
        // Match VrApi LOCAL_FLOOR heading. A room-defined STAGE can have a different yaw.
        rs.referenceSpaceType =
            hasFloor ? XR_REFERENCE_SPACE_TYPE_LOCAL_FLOOR_EXT : XR_REFERENCE_SPACE_TYPE_LOCAL;
        XrResult floor = xrCreateReferenceSpace(session, &rs, &localSpace);
        if (hasFloor && floor == XR_ERROR_REFERENCE_SPACE_UNSUPPORTED) {
            rs.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_LOCAL;
            XR(xrCreateReferenceSpace(session, &rs, &localSpace));
        } else
            XR(floor);
        trackingSpaceType = rs.referenceSpaceType;
        note("baseSpace=%d detached=%d", trackingSpaceType, hasDetached);

        setupInput(hasThumbProximity);
        if (hasHands && hasSource && multiSupported) {
            createHand = proc<PFN_xrCreateHandTrackerEXT>(instance, "xrCreateHandTrackerEXT");
            destroyHand = proc<PFN_xrDestroyHandTrackerEXT>(instance, "xrDestroyHandTrackerEXT");
            locateHand = proc<PFN_xrLocateHandJointsEXT>(instance, "xrLocateHandJointsEXT");
            XrHandTrackingDataSourceEXT source = XR_HAND_TRACKING_DATA_SOURCE_UNOBSTRUCTED_EXT;
            XrHandTrackingDataSourceInfoEXT ds{XR_TYPE_HAND_TRACKING_DATA_SOURCE_INFO_EXT};
            ds.requestedDataSources = &source;
            ds.requestedDataSourceCount = 1;
            for (int h = 0; h < 2; h++) {
                XrHandTrackerCreateInfoEXT hc{XR_TYPE_HAND_TRACKER_CREATE_INFO_EXT};
                hc.next = &ds;
                hc.hand = h ? XR_HAND_RIGHT_EXT : XR_HAND_LEFT_EXT;
                hc.handJointSet = XR_HAND_JOINT_SET_DEFAULT_EXT;
                XrHandTrackerEXT handle{};
                XrResult result = createHand(session, &hc, &handle);
                if (result == XR_SUCCESS)
                    optical[h] = handle;
                note("optical hand=%d create=%d", h, result);
            }
        }
        if (multiSupported)
            resume = proc<PFN_xrResumeSimultaneousHandsAndControllersTrackingMETA>(
                instance, "xrResumeSimultaneousHandsAndControllersTrackingMETA");
        XR(xrEnumerateSwapchainFormats(session, 0, &n, nullptr));
        std::vector<int64_t> formats(n);
        XR(xrEnumerateSwapchainFormats(session, n, &n, formats.data()));
        int64_t format = 0;
        for (auto f : formats)
            if (f == GL_RGBA8 || f == GL_SRGB8_ALPHA8) {
                format = f;
                if (f == GL_SRGB8_ALPHA8)
                    break;
            }
        if (!format)
            throw std::runtime_error("No RGBA swapchain format");
        XrSwapchainCreateInfo sc{XR_TYPE_SWAPCHAIN_CREATE_INFO};
        sc.usageFlags = XR_SWAPCHAIN_USAGE_SAMPLED_BIT | XR_SWAPCHAIN_USAGE_TRANSFER_DST_BIT;
        sc.format = format;
        sc.sampleCount = 1;
        sc.width = W;
        sc.height = H;
        sc.faceCount = 1;
        sc.arraySize = 1;
        sc.mipCount = 1;
        XR(xrCreateSwapchain(session, &sc, &swapchain));
        XR(xrEnumerateSwapchainImages(swapchain, 0, &n, nullptr));
        images.resize(n, {XR_TYPE_SWAPCHAIN_IMAGE_OPENGL_ES_KHR});
        XR(xrEnumerateSwapchainImages(swapchain, n, &n,
                                      reinterpret_cast<XrSwapchainImageBaseHeader *>(images.data())));
        uploaded.resize(n, 0);
    }
    XrPath path(const std::string &name) {
        XrPath p{};
        XR(xrStringToPath(instance, name.c_str(), &p));
        return p;
    }
    void setupInput(bool hasThumbProximity);
    void sample(XrTime);
    void poll() {
        XrEventDataBuffer event{XR_TYPE_EVENT_DATA_BUFFER};
        XrResult result;
        while ((result = xrPollEvent(instance, &event)) == XR_SUCCESS) {
            if (event.type == XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED) {
                const auto state = reinterpret_cast<XrEventDataSessionStateChanged *>(&event)->state;
                note("session state=%d", state);
                if (focused && state != XR_SESSION_STATE_FOCUSED)
                    ++recenterCount;
                focused = state == XR_SESSION_STATE_FOCUSED;
                if (state == XR_SESSION_STATE_READY) {
                    XrSessionBeginInfo begin{XR_TYPE_SESSION_BEGIN_INFO};
                    begin.primaryViewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
                    XR(xrBeginSession(session, &begin));
                    running = true;
                    sessionId = std::chrono::duration_cast<std::chrono::microseconds>(
                                    std::chrono::steady_clock::now().time_since_epoch())
                                    .count();
                    referenceChanges.clear();
                    lastGripStatus[0].clear();
                    lastGripStatus[1].clear();
                    if (resume && (optical[0] || optical[1])) {
                        XrSimultaneousHandsAndControllersTrackingResumeInfoMETA info{
                            XR_TYPE_SIMULTANEOUS_HANDS_AND_CONTROLLERS_TRACKING_RESUME_INFO_META};
                        multiResult = resume(session, &info);
                        note("multimodal resume=%d", multiResult);
                    }
                }
                if (state == XR_SESSION_STATE_STOPPING) {
                    XR(xrEndSession(session));
                    running = false;
                    multiResult = XR_ERROR_FEATURE_UNSUPPORTED;
                }
                if (state == XR_SESSION_STATE_EXITING || state == XR_SESSION_STATE_LOSS_PENDING)
                    exit = true;
            } else if (event.type == XR_TYPE_EVENT_DATA_REFERENCE_SPACE_CHANGE_PENDING) {
                const auto *change = reinterpret_cast<XrEventDataReferenceSpaceChangePending *>(&event);
                if (change->referenceSpaceType == trackingSpaceType)
                    referenceChanges.push_back(change->changeTime);
            } else if (event.type == XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING)
                exit = true;
            event = {XR_TYPE_EVENT_DATA_BUFFER};
        }
        if (result != XR_EVENT_UNAVAILABLE)
            check(result, "xrPollEvent");
    }
    void frame() {
        XrFrameWaitInfo wi{XR_TYPE_FRAME_WAIT_INFO};
        XrFrameState fs{XR_TYPE_FRAME_STATE};
        XR(xrWaitFrame(session, &wi, &fs));
        XrFrameBeginInfo bi{XR_TYPE_FRAME_BEGIN_INFO};
        XR(xrBeginFrame(session, &bi));
        sample(fs.predictedDisplayTime);
        XrCompositionLayerQuad quad{XR_TYPE_COMPOSITION_LAYER_QUAD};
        quad.space = viewSpace;
        quad.eyeVisibility = XR_EYE_VISIBILITY_BOTH;
        quad.pose = identity();
        quad.pose.position.y = -.35f;
        quad.pose.position.z = -1.2f;
        quad.size = {.48f, .21f};
        quad.subImage.swapchain = swapchain;
        quad.subImage.imageRect = {{0, 0}, {W, H}};
        if (fs.shouldRender) {
            uint32_t index = 0;
            XrSwapchainImageAcquireInfo ai{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
            XR(xrAcquireSwapchainImage(swapchain, &ai, &index));
            XrSwapchainImageWaitInfo wait{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
            wait.timeout = XR_INFINITE_DURATION;
            XR(xrWaitSwapchainImage(swapchain, &wait));
            if (uploaded[index] != generation) {
                glBindTexture(GL_TEXTURE_2D, images[index].image);
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE,
                                canvas.pixels.data());
                GLenum e = glGetError();
                if (e != GL_NO_ERROR) {
                    note("GL upload error=%u", e);
                    throw std::runtime_error("dashboard upload");
                }
                glFlush();
                uploaded[index] = generation;
            }
            XrSwapchainImageReleaseInfo ri{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
            XR(xrReleaseSwapchainImage(swapchain, &ri));
        }
        const XrCompositionLayerBaseHeader *layers[] = {
            reinterpret_cast<const XrCompositionLayerBaseHeader *>(&quad)};
        XrFrameEndInfo end{XR_TYPE_FRAME_END_INFO};
        end.displayTime = fs.predictedDisplayTime;
        end.environmentBlendMode = XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
        end.layerCount = fs.shouldRender ? 1 : 0;
        end.layers = fs.shouldRender ? layers : nullptr;
        XR(xrEndFrame(session, &end));
    }
};
void android_main(android_app *app) {
    JNIEnv *env = nullptr;
    app->activity->vm->AttachCurrentThread(&env, nullptr);
    {
        Reader reader(app);
        app->userData = &reader;
        try {
            reader.init();
            while (!app->destroyRequested && !reader.exit) {
                int eventsCount;
                android_poll_source *source;
                int timeout = reader.running ? 0 : 50;
                while (ALooper_pollOnce(timeout, nullptr, &eventsCount, reinterpret_cast<void **>(&source)) >=
                       0) {
                    if (source)
                        source->process(app, source);
                    if (app->destroyRequested)
                        break;
                    timeout = 0;
                }
                if (app->destroyRequested)
                    break;
                reader.poll();
                if (reader.running && !reader.exit)
                    reader.frame();
            }
        } catch (const std::exception &e) {
            note("FATAL %s", e.what());
            ANativeActivity_finish(app->activity);
        }
        app->userData = nullptr;
    }
    note("EXIT");
    app->activity->vm->DetachCurrentThread();
}

void Reader::setupInput(bool hasThumbProximity) {
    users[0] = path("/user/hand/left");
    users[1] = path("/user/hand/right");
    if (hasDetached) {
        detachedUsers[0] = path("/user/detached_controller_meta/left");
        detachedUsers[1] = path("/user/detached_controller_meta/right");
    }
    XrActionSetCreateInfo set{XR_TYPE_ACTION_SET_CREATE_INFO};
    strcpy(set.actionSetName, "teleop");
    strcpy(set.localizedActionSetName, "Teleoperation");
    XR(xrCreateActionSet(instance, &set, &actionSet));
    auto make = [&](const char *name, XrActionType type, const XrPath *paths) {
        XrActionCreateInfo info{XR_TYPE_ACTION_CREATE_INFO};
        strcpy(info.actionName, name);
        strcpy(info.localizedActionName, name);
        info.actionType = type;
        info.countSubactionPaths = 2;
        info.subactionPaths = paths;
        XrAction action{};
        XR(xrCreateAction(actionSet, &info, &action));
        return action;
    };
    grip = make("grip_pose", XR_ACTION_TYPE_POSE_INPUT, users);
    if (hasDetached)
        detachedGrip = make("detached_grip_pose", XR_ACTION_TYPE_POSE_INPUT, detachedUsers);
    trigger = make("trigger_value", XR_ACTION_TYPE_FLOAT_INPUT, users);
    squeeze = make("squeeze_value", XR_ACTION_TYPE_FLOAT_INPUT, users);
    triggerPress = make("trigger_pressed", XR_ACTION_TYPE_BOOLEAN_INPUT, users);
    squeezePress = make("squeeze_pressed", XR_ACTION_TYPE_BOOLEAN_INPUT, users);
    buttonA = make("primary_button", XR_ACTION_TYPE_BOOLEAN_INPUT, users);
    buttonB = make("secondary_button", XR_ACTION_TYPE_BOOLEAN_INPUT, users);
    stickPress = make("stick_pressed", XR_ACTION_TYPE_BOOLEAN_INPUT, users);
    thumbProximity = make("thumb_proximity", XR_ACTION_TYPE_BOOLEAN_INPUT, users);
    stick = make("stick_axes", XR_ACTION_TYPE_VECTOR2F_INPUT, users);
    std::vector<XrActionSuggestedBinding> bindings;
    for (int h = 0; h < 2; ++h) {
        std::string side = h ? "right" : "left";
        std::string base = "/user/hand/" + side + "/input/";
        auto bind = [&](XrAction a, const char *suffix) { bindings.push_back({a, path(base + suffix)}); };
        bind(grip, "grip/pose");
        bind(trigger, "trigger/value");
        bind(squeeze, "squeeze/value");
        bind(triggerPress, "trigger/value");
        bind(squeezePress, "squeeze/value");
        bind(buttonA, h ? "a/click" : "x/click");
        bind(buttonB, h ? "b/click" : "y/click");
        bind(stickPress, "thumbstick/click");
        bind(stick, "thumbstick");
        if (hasDetached)
            bindings.push_back(
                {detachedGrip, path("/user/detached_controller_meta/" + side + "/input/grip/pose")});
    }
    auto suggest = [&](const char *profile, bool supportsThumbProximity) {
        auto profileBindings = bindings;
        if (supportsThumbProximity) {
            profileBindings.push_back({thumbProximity, path("/user/hand/left/input/thumb_fb/proximity_fb")});
            profileBindings.push_back({thumbProximity, path("/user/hand/right/input/thumb_fb/proximity_fb")});
        }
        XrInteractionProfileSuggestedBinding info{XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING};
        info.interactionProfile = path(profile);
        info.countSuggestedBindings = profileBindings.size();
        info.suggestedBindings = profileBindings.data();
        XR(xrSuggestInteractionProfileBindings(instance, &info));
        touchProfiles.push_back(info.interactionProfile);
    };
    suggest("/interaction_profiles/oculus/touch_controller", hasThumbProximity);
    if (hasPlus)
        suggest("/interaction_profiles/meta/touch_controller_plus", false);
    if (hasPro)
        suggest("/interaction_profiles/facebook/touch_controller_pro", true);
    XrSessionActionSetsAttachInfo attach{XR_TYPE_SESSION_ACTION_SETS_ATTACH_INFO};
    attach.countActionSets = 1;
    attach.actionSets = &actionSet;
    XR(xrAttachSessionActionSets(session, &attach));
    auto space = [&](XrAction action, XrPath user, XrSpace *result) {
        XrActionSpaceCreateInfo info{XR_TYPE_ACTION_SPACE_CREATE_INFO};
        info.action = action;
        info.subactionPath = user;
        info.poseInActionSpace = identity();
        XR(xrCreateActionSpace(session, &info, result));
    };
    for (int h = 0; h < 2; ++h) {
        space(grip, users[h], &gripSpaces[h]);
        if (hasDetached)
            space(detachedGrip, detachedUsers[h], &detachedSpaces[h]);
    }
}

static bool reliable(XrSpaceLocationFlags flags, const XrPosef &pose) {
    constexpr XrSpaceLocationFlags required =
        XR_SPACE_LOCATION_POSITION_TRACKED_BIT | XR_SPACE_LOCATION_ORIENTATION_TRACKED_BIT |
        XR_SPACE_LOCATION_POSITION_VALID_BIT | XR_SPACE_LOCATION_ORIENTATION_VALID_BIT;
    if ((flags & required) != required)
        return false;
    const auto &p = pose.position;
    const auto &q = pose.orientation;
    float norm = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) && std::abs(norm - 1.f) < .0001f;
}

// Serialise OpenXR local-to-base with row-major order expected by OculusReader.
static void appendPose(std::ostringstream &out, bool &first, char side, char kind, const XrPosef &pose) {
    if (!first)
        out << '|';
    first = false;
    const auto [x, y, z, w] = pose.orientation;
    const auto p = pose.position;
    out << side << kind << ':' << 1 - 2 * (y * y + z * z) << ' ' << 2 * (x * y - w * z) << ' '
        << 2 * (x * z + w * y) << ' ' << p.x << ' ' << 2 * (x * y + w * z) << ' ' << 1 - 2 * (x * x + z * z)
        << ' ' << 2 * (y * z - w * x) << ' ' << p.y << ' ' << 2 * (x * z - w * y) << ' '
        << 2 * (y * z + w * x) << ' ' << 1 - 2 * (x * x + y * y) << ' ' << p.z << " 0 0 0 1";
}

void Reader::sample(XrTime time) {
    const auto expired = std::remove_if(referenceChanges.begin(), referenceChanges.end(),
                                        [&](XrTime change) { return change <= time; });
    recenterCount += referenceChanges.end() - expired;
    referenceChanges.erase(expired, referenceChanges.end());
    XrActiveActionSet active{actionSet, XR_NULL_PATH};
    XrActionsSyncInfo sync{XR_TYPE_ACTIONS_SYNC_INFO};
    sync.countActiveActionSets = 1;
    sync.activeActionSets = &active;
    const bool ready = focused && xrSyncActions(session, &sync) == XR_SUCCESS;
    bool opticalAvailable = multiResult == XR_SUCCESS;
    std::ostringstream poses, buttons;
    poses << std::setprecision(8);
    buttons << "trackingGripProtocol 2,opticalFallbackProtocol " << opticalAvailable << ",trackingSession "
            << sessionId << ",frameTimeUs " << time / 1000 << ",recenterCount " << recenterCount
            << ",focused " << focused;
    bool first = true;
    int status = opticalAvailable ? 16 : 0;
    for (int h = 0; h < 2 && ready; ++h) {
        const char side = h ? 'r' : 'l';
        struct GripObservation {
            bool physical = false;
            bool active = false;
            bool tracked = false;
            XrSpaceLocation location{XR_TYPE_SPACE_LOCATION};
        };
        auto observeGrip = [&](XrAction action, XrPath user, XrSpace space) {
            GripObservation grip;
            XrInteractionProfileState profile{XR_TYPE_INTERACTION_PROFILE_STATE};
            if (!user || xrGetCurrentInteractionProfile(session, user, &profile) != XR_SUCCESS ||
                std::find(touchProfiles.begin(), touchProfiles.end(), profile.interactionProfile) ==
                    touchProfiles.end())
                return grip;
            grip.physical = true;
            XrActionStateGetInfo info{XR_TYPE_ACTION_STATE_GET_INFO};
            info.action = action;
            info.subactionPath = user;
            XrActionStatePose state{XR_TYPE_ACTION_STATE_POSE};
            grip.active = xrGetActionStatePose(session, &info, &state) == XR_SUCCESS && state.isActive;
            if (grip.active && xrLocateSpace(space, localSpace, time, &grip.location) == XR_SUCCESS)
                grip.tracked = reliable(grip.location.locationFlags, grip.location.pose);
            return grip;
        };
        const auto held = observeGrip(grip, users[h], gripSpaces[h]);
        const auto detached = observeGrip(detachedGrip, detachedUsers[h], detachedSpaces[h]);
        std::ostringstream description;
        description << "held(profile=" << held.physical << " active=" << held.active << " flags=0x"
                    << std::hex << held.location.locationFlags << ") detached(profile=" << detached.physical
                    << " active=" << detached.active << " flags=0x" << detached.location.locationFlags << ")";
        const std::string gripStatus = description.str();
        if (gripStatus != lastGripStatus[h]) {
            note("%c grip %s", side, gripStatus.c_str());
            lastGripStatus[h] = gripStatus;
        }
        const bool detachedSelected = !held.tracked && detached.tracked;
        if (held.tracked || detachedSelected) {
            appendPose(poses, first, side, 'g', (held.tracked ? held : detached).location.pose);
            status |= 1 << (h * 2);
        }
        if (held.physical || detached.physical) {
            buttons << ',' << side << "Remote 1";
            if (held.tracked || detachedSelected || held.physical != detached.physical)
                buttons << ',' << side << "Detached " << (detachedSelected || !held.physical);
        }
        if (held.physical) {
            const std::string shortSide = h ? "R" : "L", longSide = h ? "right" : "left";
            buttons << ',' << shortSide;
            XrActionStateGetInfo info{XR_TYPE_ACTION_STATE_GET_INFO};
            info.subactionPath = users[h];
            auto flag = [&](XrAction action, const std::string &key, bool invert = false) {
                info.action = action;
                XrActionStateBoolean state{XR_TYPE_ACTION_STATE_BOOLEAN};
                if (xrGetActionStateBoolean(session, &info, &state) == XR_SUCCESS && state.isActive &&
                    (bool(state.currentState) != invert))
                    buttons << ',' << key;
            };
            auto analog = [&](XrAction action, const char *key) {
                info.action = action;
                XrActionStateFloat state{XR_TYPE_ACTION_STATE_FLOAT};
                if (xrGetActionStateFloat(session, &info, &state) == XR_SUCCESS && state.isActive)
                    buttons << ',' << longSide << key << ' ' << state.currentState;
            };
            flag(buttonA, h ? "A" : "X");
            flag(buttonB, h ? "B" : "Y");
            flag(stickPress, shortSide + "J");
            flag(thumbProximity, shortSide + "ThU", true);
            flag(triggerPress, shortSide + "Tr");
            flag(squeezePress, shortSide + "G");
            analog(trigger, "Trig");
            analog(squeeze, "Grip");
            info.action = stick;
            XrActionStateVector2f axes{XR_TYPE_ACTION_STATE_VECTOR2F};
            if (xrGetActionStateVector2f(session, &info, &axes) == XR_SUCCESS && axes.isActive)
                buttons << ',' << longSide << "JS " << axes.currentState.x << ' ' << axes.currentState.y;
        }
        if (opticalAvailable && optical[h]) {
            XrHandJointsLocateInfoEXT request{XR_TYPE_HAND_JOINTS_LOCATE_INFO_EXT};
            request.baseSpace = localSpace;
            request.time = time;
            XrHandJointLocationEXT joints[XR_HAND_JOINT_COUNT_EXT]{};
            XrHandTrackingDataSourceStateEXT source{XR_TYPE_HAND_TRACKING_DATA_SOURCE_STATE_EXT};
            XrHandJointLocationsEXT locations{XR_TYPE_HAND_JOINT_LOCATIONS_EXT};
            locations.next = &source;
            locations.jointCount = XR_HAND_JOINT_COUNT_EXT;
            locations.jointLocations = joints;
            const auto &wrist = joints[XR_HAND_JOINT_WRIST_EXT];
            if (locateHand(optical[h], &request, &locations) == XR_SUCCESS && locations.isActive &&
                source.isActive && source.dataSource == XR_HAND_TRACKING_DATA_SOURCE_UNOBSTRUCTED_EXT &&
                reliable(wrist.locationFlags, wrist.pose)) {
                appendPose(poses, first, side, 'w', wrist.pose);
                status |= 2 << (h * 2);
            }
        }
    }
    __android_log_print(ANDROID_LOG_INFO, "QuestTouchOptical", "%s&%s", poses.str().c_str(),
                        buttons.str().c_str());
    if (status != lastStatus) {
        std::fill(canvas.pixels.begin(), canvas.pixels.end(), BG);
        canvas.text(8, 8, opticalAvailable ? "TOUCH + OPTICAL" : "TOUCH ONLY", WHITE, 2);
        for (int h = 0; h < 2; h++) {
            int mask = status >> (h * 2), y = 40 + 32 * h;
            canvas.text(8, y, h ? "R" : "L", WHITE, 2);
            canvas.text(32, y, "TOUCH", (mask & 1) ? GREEN : GRAY, 2);
            canvas.text(124, y, "WRIST", (mask & 2) ? GREEN : GRAY, 2);
        }
        ++generation;
        lastStatus = status;
    }
}
