package com.khmer.ttsafk;

import android.annotation.SuppressLint;
import android.app.Activity;
import android.os.Bundle;
import android.speech.tts.TextToSpeech;
import android.speech.tts.UtteranceProgressListener;
import android.speech.tts.Voice;
import android.webkit.JavascriptInterface;
import android.webkit.WebChromeClient;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Toast;

import org.json.JSONArray;
import org.json.JSONObject;

import java.util.Locale;
import java.util.Set;

public class MainActivity extends Activity implements TextToSpeech.OnInitListener {
    private WebView webView;
    private TextToSpeech tts;
    private boolean ttsReady = false;

    @SuppressLint({"SetJavaScriptEnabled", "AddJavascriptInterface"})
    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        tts = new TextToSpeech(this, this);

        webView = new WebView(this);
        WebSettings settings = webView.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setAllowFileAccess(true);
        settings.setAllowContentAccess(true);
        settings.setMediaPlaybackRequiresUserGesture(false);
        settings.setMixedContentMode(WebSettings.MIXED_CONTENT_ALWAYS_ALLOW);

        webView.setWebChromeClient(new WebChromeClient());
        webView.setWebViewClient(new WebViewClient());
        webView.addJavascriptInterface(new KhmerBridge(), "KhmerBridge");
        webView.loadUrl("file:///android_asset/index.html");

        setContentView(webView);
    }

    @Override
    public void onInit(int status) {
        if (status == TextToSpeech.SUCCESS) {
            ttsReady = true;
            tts.setOnUtteranceProgressListener(new UtteranceProgressListener() {
                @Override
                public void onStart(String utteranceId) {
                    notifyJs("window.onNativeTtsEvent && window.onNativeTtsEvent('start')");
                }

                @Override
                public void onDone(String utteranceId) {
                    notifyJs("window.onNativeTtsEvent && window.onNativeTtsEvent('done')");
                }

                @Override
                public void onError(String utteranceId) {
                    notifyJs("window.onNativeTtsEvent && window.onNativeTtsEvent('error')");
                }
            });
            // Prefer Khmer locale when installed on the phone
            Locale km = new Locale("km", "KH");
            int res = tts.isLanguageAvailable(km);
            if (res >= TextToSpeech.LANG_AVAILABLE) {
                tts.setLanguage(km);
            }
            notifyJs("window.onNativeTtsReady && window.onNativeTtsReady()");
        } else {
            ttsReady = false;
            notifyJs("window.onNativeTtsEvent && window.onNativeTtsEvent('init_failed')");
        }
    }

    private void notifyJs(final String script) {
        if (webView == null) return;
        webView.post(() -> webView.evaluateJavascript(script, null));
    }

    @Override
    public void onBackPressed() {
        if (webView != null && webView.canGoBack()) {
            webView.goBack();
        } else {
            super.onBackPressed();
        }
    }

    @Override
    protected void onDestroy() {
        if (tts != null) {
            tts.stop();
            tts.shutdown();
        }
        if (webView != null) {
            webView.destroy();
        }
        super.onDestroy();
    }

    public class KhmerBridge {
        @JavascriptInterface
        public boolean isReady() {
            return ttsReady;
        }

        @JavascriptInterface
        public String getVoicesJson() {
            JSONArray arr = new JSONArray();
            if (!ttsReady || tts == null) {
                return arr.toString();
            }
            try {
                Set<Voice> voices = tts.getVoices();
                if (voices != null) {
                    for (Voice v : voices) {
                        Locale loc = v.getLocale();
                        if (loc == null) continue;
                        String tag = loc.toLanguageTag();
                        if (tag.startsWith("km") || tag.startsWith("en") || tag.startsWith("th") || tag.startsWith("fr")) {
                            JSONObject obj = new JSONObject();
                            obj.put("name", v.getName());
                            obj.put("lang", tag);
                            obj.put("label", loc.getDisplayName() + " — " + v.getName());
                            obj.put("khmer", tag.toLowerCase().startsWith("km"));
                            arr.put(obj);
                        }
                    }
                }
            } catch (Exception ignored) {
            }
            return arr.toString();
        }

        @JavascriptInterface
        public void speak(String text, String voiceName, String langTag, float rate, float pitch) {
            if (!ttsReady || tts == null || text == null || text.trim().isEmpty()) {
                notifyJs("window.onNativeTtsEvent && window.onNativeTtsEvent('error')");
                return;
            }
            try {
                tts.setSpeechRate(Math.max(0.4f, Math.min(2.2f, rate)));
                tts.setPitch(Math.max(0.5f, Math.min(1.8f, pitch)));

                boolean matchedVoice = false;
                if (voiceName != null && !voiceName.isEmpty() && tts.getVoices() != null) {
                    for (Voice v : tts.getVoices()) {
                        if (v.getName().equals(voiceName)) {
                            tts.setVoice(v);
                            matchedVoice = true;
                            break;
                        }
                    }
                }
                if (!matchedVoice) {
                    String target = (langTag != null && !langTag.isEmpty()) ? langTag : "km-KH";
                    String[] parts = target.split("-");
                    Locale loc = parts.length >= 2 ? new Locale(parts[0], parts[1]) : new Locale(parts[0]);
                    tts.setLanguage(loc);
                }

                Bundle params = new Bundle();
                params.putString(TextToSpeech.Engine.KEY_PARAM_UTTERANCE_ID, "km_utt_" + System.currentTimeMillis());
                tts.speak(text, TextToSpeech.QUEUE_FLUSH, params, "km_utt_" + System.currentTimeMillis());
            } catch (Exception e) {
                notifyJs("window.onNativeTtsEvent && window.onNativeTtsEvent('error')");
            }
        }

        @JavascriptInterface
        public void stop() {
            if (tts != null) {
                tts.stop();
            }
            notifyJs("window.onNativeTtsEvent && window.onNativeTtsEvent('stopped')");
        }

        @JavascriptInterface
        public void toast(final String message) {
            runOnUiThread(() -> Toast.makeText(MainActivity.this, message, Toast.LENGTH_SHORT).show());
        }
    }
}
