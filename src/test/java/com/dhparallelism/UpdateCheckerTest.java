package com.dhparallelism;

import com.dhparallelism.client.UpdateChecker;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Unit tests for {@link UpdateChecker} SemVer comparison and GitHub release JSON parsing.
 */
public class UpdateCheckerTest {

    @Test
    void testSemVerComparison() {
        assertTrue(UpdateChecker.isNewerVersion("4.0.0", "4.0.1"));
        assertTrue(UpdateChecker.isNewerVersion("4.0.0", "v4.1.0"));
        assertTrue(UpdateChecker.isNewerVersion("4.0.0", "5.0.0"));
        assertTrue(UpdateChecker.isNewerVersion("v3.0.0", "v4.0.0"));
        assertTrue(UpdateChecker.isNewerVersion("4.0.0-dev3", "4.0.0"));
        assertTrue(UpdateChecker.isNewerVersion("4.0.0-dev2", "4.0.0-dev10"));

        assertFalse(UpdateChecker.isNewerVersion("4.0.0", "4.0.0"));
        assertFalse(UpdateChecker.isNewerVersion("4.0.0", "v4.0.0"));
        assertFalse(UpdateChecker.isNewerVersion("4.0.0", "4.0.0-dev3"));
        assertFalse(UpdateChecker.isNewerVersion("4.1.0", "4.0.9"));
        assertFalse(UpdateChecker.isNewerVersion("4.0.0", "3.9.9"));
        assertFalse(UpdateChecker.isNewerVersion("not-a-version", "4.0.0"));
        assertFalse(UpdateChecker.isNewerVersion("4.0.0", "not-a-version"));
    }

    @Test
    void testParseLatestReleaseJson() {
        String validNewer = """
                {
                  "tag_name": "v4.1.0",
                  "html_url": "https://github.com/realm2100/dh-parallelism/releases/tag/v4.1.0",
                  "draft": false,
                  "prerelease": false
                }
                """;
        UpdateChecker.UpdateInfo info = UpdateChecker.parseLatestReleaseJson(validNewer, "4.0.0");
        assertNotNull(info);
        assertEquals("4.0.0", info.currentVersion());
        assertEquals("4.1.0", info.latestVersion());
        assertEquals("https://github.com/realm2100/dh-parallelism/releases/tag/v4.1.0", info.releaseUrl());

        // Same version -> no update
        assertNull(UpdateChecker.parseLatestReleaseJson(validNewer, "4.1.0"));
        assertNull(UpdateChecker.parseLatestReleaseJson(validNewer, "4.2.0"));

        // Draft or prerelease -> ignored
        String draftJson = """
                {
                  "tag_name": "v4.2.0",
                  "html_url": "https://github.com/realm2100/dh-parallelism/releases/tag/v4.2.0",
                  "draft": true,
                  "prerelease": false
                }
                """;
        assertNull(UpdateChecker.parseLatestReleaseJson(draftJson, "4.0.0"));

        String preJson = """
                {
                  "tag_name": "v4.2.0-rc1",
                  "html_url": "https://github.com/realm2100/dh-parallelism/releases/tag/v4.2.0-rc1",
                  "draft": false,
                  "prerelease": true
                }
                """;
        assertNull(UpdateChecker.parseLatestReleaseJson(preJson, "4.0.0"));

        // Untrusted URL -> rejected
        String untrustedUrl = """
                {
                  "tag_name": "v9.9.9",
                  "html_url": "https://evil.example.com/releases/tag/v9.9.9",
                  "draft": false,
                  "prerelease": false
                }
                """;
        assertNull(UpdateChecker.parseLatestReleaseJson(untrustedUrl, "4.0.0"));
    }
}
