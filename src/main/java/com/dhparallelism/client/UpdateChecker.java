package com.dhparallelism.client;

import com.dhparallelism.DhParallelismMod;
import com.dhparallelism.config.DhParallelismConfig;
import com.dhparallelism.generator.WorldGeneratorManager;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.ChatFormatting;
import net.minecraft.client.Minecraft;
import net.minecraft.network.chat.ClickEvent;
import net.minecraft.network.chat.Component;
import net.minecraft.network.chat.HoverEvent;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Non-blocking GitHub release update checker. Queries the repository's latest GitHub release
 * once per game launch on a background daemon thread and, if a newer version is available,
 * displays a single clickable chat notification after the player joins a world.
 */
public final class UpdateChecker {
    public static final String GITHUB_OWNER = "realm2100";
    public static final String GITHUB_REPO = "dh-parallelism";
    public static final String LATEST_RELEASE_API_URL =
            "https://api.github.com/repos/" + GITHUB_OWNER + "/" + GITHUB_REPO + "/releases/latest";
    public static final String RELEASES_URL_PREFIX =
            "https://github.com/" + GITHUB_OWNER + "/" + GITHUB_REPO + "/releases";

    private static final Duration TIMEOUT = Duration.ofSeconds(5);
    private static final Pattern SEMVER_PATTERN =
            Pattern.compile("^[vV]?(\\d+)(?:\\.(\\d+))?(?:\\.(\\d+))?(?:-([0-9A-Za-z.-]+))?(?:\\+.*)?$");

    private static final AtomicBoolean checkStarted = new AtomicBoolean(false);
    private static final AtomicBoolean playerNotified = new AtomicBoolean(false);
    private static volatile UpdateInfo availableUpdate = null;

    public record UpdateInfo(String currentVersion, String latestVersion, String releaseUrl) {}

    private UpdateChecker() {}

    /**
     * Kicks off an asynchronous GitHub release check once per JVM launch (no-op if disabled in config).
     */
    public static void checkAsyncIfEnabled() {
        WorldGeneratorManager manager = DhParallelismMod.getManager();
        DhParallelismConfig cfg = manager != null ? manager.getConfig() : null;
        if (cfg != null && !cfg.checkForUpdates) {
            return;
        }
        if (!checkStarted.compareAndSet(false, true)) {
            return;
        }

        String currentVersion = resolveInstalledVersion();
        if (currentVersion == null || currentVersion.isBlank() || currentVersion.contains("${")) {
            return;
        }

        Thread worker = new Thread(() -> runCheck(currentVersion), "DH-Parallelism-UpdateCheck");
        worker.setDaemon(true);
        worker.setPriority(Thread.MIN_PRIORITY);
        worker.start();
    }

    /**
     * If a newer GitHub release was found and the player hasn't been notified yet this launch,
     * sends a one-time chat message with a clickable release link.
     */
    public static void maybeNotifyPlayer(Minecraft mc) {
        if (mc == null || mc.player == null) {
            return;
        }
        UpdateInfo info = availableUpdate;
        if (info == null) {
            return;
        }
        if (!playerNotified.compareAndSet(false, true)) {
            return;
        }

        URI uri;
        try {
            uri = URI.create(info.releaseUrl());
        } catch (IllegalArgumentException e) {
            return;
        }

        Component link = Component.translatable("dhparallelism.update.link")
                .withStyle(style -> style
                        .withColor(ChatFormatting.AQUA)
                        .withUnderlined(true)
                        .withClickEvent(new ClickEvent.OpenUrl(uri))
                        .withHoverEvent(new HoverEvent.ShowText(
                                Component.translatable("dhparallelism.update.hover", info.releaseUrl()))));

        Component msg = Component.translatable("dhparallelism.update.prefix")
                .withStyle(ChatFormatting.GOLD)
                .append(Component.translatable(
                        "dhparallelism.update.available",
                        formatDisplayVersion(info.latestVersion()),
                        formatDisplayVersion(info.currentVersion()))
                        .withStyle(ChatFormatting.GRAY))
                .append(Component.literal(" "))
                .append(link);

        mc.execute(() -> {
            if (mc.player != null) {
                mc.player.sendSystemMessage(msg);
            }
        });
    }

    private static void runCheck(String currentVersion) {
        try {
            HttpClient client = HttpClient.newBuilder()
                    .connectTimeout(TIMEOUT)
                    .followRedirects(HttpClient.Redirect.NORMAL)
                    .build();
            HttpRequest req = HttpRequest.newBuilder(URI.create(LATEST_RELEASE_API_URL))
                    .timeout(TIMEOUT)
                    .header("Accept", "application/vnd.github+json")
                    .header("User-Agent", "DH-Parallelism/" + currentVersion)
                    .GET()
                    .build();

            HttpResponse<String> resp = client.send(req, HttpResponse.BodyHandlers.ofString());
            if (resp.statusCode() != 200 || resp.body() == null || resp.body().isBlank()) {
                DhParallelismMod.LOGGER.debug("Update check skipped (HTTP {})", resp.statusCode());
                return;
            }

            UpdateInfo parsed = parseLatestReleaseJson(resp.body(), currentVersion);
            if (parsed != null) {
                availableUpdate = parsed;
                DhParallelismMod.LOGGER.info(
                        "New DH Parallelism release available: {} (installed: {}) — {}",
                        parsed.latestVersion(), parsed.currentVersion(), parsed.releaseUrl());
            }
        } catch (Throwable t) {
            // Silent when offline, firewalled, or rate-limited
            DhParallelismMod.LOGGER.debug("Update check failed: {}", t.getMessage());
        }
    }

    /**
     * Parses a GitHub {@code /releases/latest} JSON response and returns an {@link UpdateInfo}
     * only if the release is non-draft, non-prerelease, has a valid repository release URL, and
     * represents a strictly newer semantic version than {@code currentVersion}.
     */
    public static UpdateInfo parseLatestReleaseJson(String jsonBody, String currentVersion) {
        if (jsonBody == null || jsonBody.isBlank() || currentVersion == null || currentVersion.isBlank()) {
            return null;
        }
        JsonElement rootEl = JsonParser.parseString(jsonBody);
        if (!rootEl.isJsonObject()) {
            return null;
        }
        JsonObject obj = rootEl.getAsJsonObject();
        if (getBoolean(obj, "draft") || getBoolean(obj, "prerelease")) {
            return null;
        }
        String tagName = getString(obj, "tag_name");
        String htmlUrl = getString(obj, "html_url");
        if (tagName == null || tagName.isBlank() || htmlUrl == null || !isTrustedReleaseUrl(htmlUrl)) {
            return null;
        }
        if (!isNewerVersion(currentVersion, tagName)) {
            return null;
        }
        return new UpdateInfo(stripLeadingV(currentVersion), stripLeadingV(tagName), htmlUrl);
    }

    public static boolean isTrustedReleaseUrl(String url) {
        return url != null && url.startsWith(RELEASES_URL_PREFIX);
    }

    /**
     * Returns {@code true} if {@code candidate} is strictly newer than {@code current} according to
     * SemVer ({@code major.minor.patch[-prerelease]}, ignoring optional leading {@code v}).
     */
    public static boolean isNewerVersion(String current, String candidate) {
        ParsedVersion cur = parseSemVer(current);
        ParsedVersion cand = parseSemVer(candidate);
        if (cur == null || cand == null) {
            return false;
        }
        return cand.compareTo(cur) > 0;
    }

    private record ParsedVersion(int major, int minor, int patch, String prerelease) implements Comparable<ParsedVersion> {
        @Override
        public int compareTo(ParsedVersion other) {
            int c = Integer.compare(this.major, other.major);
            if (c != 0) return c;
            c = Integer.compare(this.minor, other.minor);
            if (c != 0) return c;
            c = Integer.compare(this.patch, other.patch);
            if (c != 0) return c;

            boolean thisPre = this.prerelease != null && !this.prerelease.isEmpty();
            boolean otherPre = other.prerelease != null && !other.prerelease.isEmpty();
            if (!thisPre && !otherPre) return 0;
            // Stable release > pre-release with same major.minor.patch (e.g. 4.0.0 > 4.0.0-dev3)
            if (!thisPre) return 1;
            if (!otherPre) return -1;
            return comparePrerelease(this.prerelease, other.prerelease);
        }
    }

    private static int comparePrerelease(String a, String b) {
        String[] pa = a.split("[.-]");
        String[] pb = b.split("[.-]");
        int len = Math.min(pa.length, pb.length);
        for (int i = 0; i < len; i++) {
            int cmp = comparePrereleaseToken(pa[i], pb[i]);
            if (cmp != 0) {
                return cmp;
            }
        }
        return Integer.compare(pa.length, pb.length);
    }

    private static int comparePrereleaseToken(String a, String b) {
        // Handle alphanumeric tokens with trailing numbers like "dev2" vs "dev10"
        int i = 0;
        while (i < a.length() && !Character.isDigit(a.charAt(i))) i++;
        int j = 0;
        while (j < b.length() && !Character.isDigit(b.charAt(j))) j++;
        String prefixA = a.substring(0, i);
        String prefixB = b.substring(0, j);
        int pCmp = prefixA.compareToIgnoreCase(prefixB);
        if (pCmp != 0) {
            return pCmp;
        }
        String numA = a.substring(i);
        String numB = b.substring(j);
        if (!numA.isEmpty() && !numB.isEmpty() && isAllDigits(numA) && isAllDigits(numB)) {
            try {
                return Long.compare(Long.parseLong(numA), Long.parseLong(numB));
            } catch (NumberFormatException ignored) {
            }
        }
        return a.compareToIgnoreCase(b);
    }

    private static boolean isAllDigits(String s) {
        for (int k = 0; k < s.length(); k++) {
            if (!Character.isDigit(s.charAt(k))) return false;
        }
        return true;
    }

    private static ParsedVersion parseSemVer(String raw) {
        if (raw == null) {
            return null;
        }
        Matcher m = SEMVER_PATTERN.matcher(raw.trim());
        if (!m.matches()) {
            return null;
        }
        try {
            int maj = Integer.parseInt(m.group(1));
            int min = m.group(2) != null ? Integer.parseInt(m.group(2)) : 0;
            int pat = m.group(3) != null ? Integer.parseInt(m.group(3)) : 0;
            String pre = m.group(4);
            return new ParsedVersion(maj, min, pat, pre);
        } catch (NumberFormatException e) {
            return null;
        }
    }

    private static String stripLeadingV(String version) {
        String trimmed = version.trim();
        return (trimmed.startsWith("v") || trimmed.startsWith("V")) ? trimmed.substring(1) : trimmed;
    }

    private static String formatDisplayVersion(String version) {
        return "v" + stripLeadingV(version);
    }

    private static String resolveInstalledVersion() {
        try {
            return FabricLoader.getInstance()
                    .getModContainer(DhParallelismMod.MOD_ID)
                    .map(c -> c.getMetadata().getVersion().getFriendlyString())
                    .orElse(null);
        } catch (Throwable ignored) {
            return null;
        }
    }

    private static boolean getBoolean(JsonObject obj, String key) {
        JsonElement el = obj.get(key);
        return el != null && el.isJsonPrimitive() && el.getAsJsonPrimitive().isBoolean() && el.getAsBoolean();
    }

    private static String getString(JsonObject obj, String key) {
        JsonElement el = obj.get(key);
        return (el != null && el.isJsonPrimitive() && el.getAsJsonPrimitive().isString()) ? el.getAsString() : null;
    }
}
