// MainActivity.kt - minimal Android wrapper for the Pi person detector.
//
// This is intentionally just a full-screen WebView around the Pi's
// embedded page (http://<pi-ip>:8080/), plus one JavascriptInterface:
// the page calls Android.onDetection(text) whenever a detection event
// arrives (manual capture with a person, or an auto-capture snapshot),
// and we turn that into a native Android notification so the user sees
// it even with the app in the background / screen off (subject to the
// usual battery-optimisation limits; the WebView keeps the SSE socket
// while the activity is alive).
//
// Setup in a fresh Android Studio project:
//   1. Replace its MainActivity with this file (package = yours).
//   2. Add the manifest entries from android/README.md
//      (INTERNET permission + usesCleartextTraffic: the Pi serves plain
//      HTTP on the home LAN).
//   3. Set PI_URL to your Pi's LAN address. Phone and Pi must be on the
//      same WiFi. Tip: give the Pi a DHCP reservation / static IP, or
//      use its mDNS name (http://nruaif-test-drive.local:8080/) if your
//      router resolves .local names.
//
// No AndroidX dependency: notifications use the framework API.

package com.example.personpi

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.webkit.JavascriptInterface
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.activity.ComponentActivity

class MainActivity : ComponentActivity() {

    companion object {
        // TODO: your Pi's address on the home WiFi.
        private const val PI_URL = "http://192.168.1.11:8080/"
        private const val CHANNEL_ID = "person_detections"
        private const val NOTIF_ID = 42
    }

    private inner class DetectionBridge {
        // Called from the web page (web_ui.h) on every detection event.
        @JavascriptInterface
        fun onDetection(message: String) {
            postNotification(message)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val webView = WebView(this).apply {
            settings.javaScriptEnabled = true
            settings.domStorageEnabled = true
            webViewClient = WebViewClient()
            addJavascriptInterface(DetectionBridge(), "Android")
            loadUrl(PI_URL)
        }
        setContentView(webView)
    }

    private fun postNotification(message: String) {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager

        // Notification channels are required on API 26+.
        val channel = NotificationChannel(
            CHANNEL_ID,
            "Person detections",
            NotificationManager.IMPORTANCE_DEFAULT
        )
        nm.createNotificationChannel(channel)

        // Tapping the notification brings the app (and its live view) back.
        val intent = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TOP
        }
        val pending = PendingIntent.getActivity(
            this, 0, intent,
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )

        @Suppress("DEPRECATION")
        val notification = Notification.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_dialog_info)
            .setContentTitle("Person detected")
            .setContentText(message)
            .setContentIntent(pending)
            .setAutoCancel(true)
            .build()

        nm.notify(NOTIF_ID, notification)
    }
}
