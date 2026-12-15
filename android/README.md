# Android wrapper (WebView) for the Pi detector

`MainActivity.kt` is the whole app: a full-screen WebView pointed at the
Pi's embedded page, plus a tiny JavaScript bridge that converts detection
events into native Android notifications.

## Manifest additions

Add to your app's `AndroidManifest.xml`:

```xml
<uses-permission android:name="android.permission.INTERNET" />

<application
    ...
    android:usesCleartextTraffic="true">
    <!-- required: the Pi serves plain HTTP on the home LAN -->
</application>
```

`usesCleartextTraffic="true"` (or a `networkSecurityConfig` scoped to the
Pi's address) is needed because Android blocks cleartext HTTP by default
on API 28+.

## Point it at your Pi

In `MainActivity.kt`, set `PI_URL` to the Pi's address on your WiFi, e.g.
`http://192.168.1.11:8080/`. Phone and Pi must be on the same WiFi/LAN —
there is no cloud relay and no auth (plain HTTP, trusted LAN only).
Give the Pi a DHCP reservation so its IP does not drift; or use its mDNS
name (`http://nruaif-test-drive.local:8080/`) if your router resolves
`.local` names from the phone.

## How notifications flow

1. Pi (`person_rest`) captures a frame — manually from the page's
   "Capture & classify" button, or automatically when auto-capture is on
   and a person is detected.
2. The Pi pushes an SSE event to `/api/events`.
3. The embedded page shows a toast and calls
   `Android.onDetection(message)` (the bridge in `MainActivity.kt`).
4. The app posts a native notification ("Person detected …"); tapping it
   reopens the live view.

While the WebView is alive the SSE connection stays open, so events
arrive promptly. If Android kills the app, notifications stop until the
app is reopened — that is the expected trade-off of a WebView wrapper
with no background service. `GET /api/detections` always returns the
recent event history, so nothing is lost.

## Pi side

```sh
cd ~/person_detect
./person_rest --param models/yolo26n_320/yolo320-int8.param \
    --bin models/yolo26n_320/yolo320-int8.bin --input-size 320
# add --auto-capture to snapshot + notify whenever a person is seen
```
