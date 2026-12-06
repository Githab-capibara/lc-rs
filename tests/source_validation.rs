//! Behaviour of the source validator from the outside.
//!
//! These are the failures a user actually hits: a mistyped path, a path that
//! exists, and a bare video id that still belongs to `yt-dlp`. Before
//! `downloader::looks_like_local_path` existed, all three reached
//! `yt-dlp`, and the first two burned the whole ten-attempt client retry
//! loop and a Tor rotation each before reporting something unrelated.
use lc_rs::downloader::{looks_like_local_path, validate_source};
/// The fixture the happy-path assertions read.
fn fixture() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/osr_us_000_0010_16k.wav")
}

// ── the shape test ───────────────────────────────────────────────────────

#[test]
fn a_bare_id_is_not_a_path() {
    // `yt-dlp` resolves a bare word against every extractor it ships, so it
    // must reach the downloader rather than be rejected as a path.
    assert!(!looks_like_local_path("dQw4w9WgXcQ"));
    assert!(!looks_like_local_path("badmodelxyz"));
    // An id that looks like a filename with no media extension is still an
    // id: the downloader can decide.
    assert!(!looks_like_local_path("some.video"));
}

#[test]
fn an_absolute_relative_or_extension_bearing_source_is_a_path() {
    assert!(looks_like_local_path("/mnt/media/podcast.wav"));
    assert!(looks_like_local_path("./local.m4a"));
    assert!(looks_like_local_path("../sibling.mp3"));
    assert!(looks_like_local_path("bare.wav"));
    assert!(
        looks_like_local_path("clip.MP4"),
        "extensions are matched case-insensitively"
    );
    assert!(!looks_like_local_path("https://example.com/watch?v=x"));
    assert!(!looks_like_local_path("socks5://127.0.0.1:9050"));
}

// ── validation ───────────────────────────────────────────────────────────

#[test]
fn a_missing_local_file_is_rejected_on_the_first_pass() {
    for source in [
        "/nonexistent/file.wav",
        "./missing.mp4",
        "../missing.mkv",
        "missing.opus",
    ] {
        let error = validate_source(source).expect_err(&format!("{source} must be rejected"));
        let message = error.to_string();
        assert!(
            message.contains("local file not found"),
            "{source} should produce 'local file not found', got {message:?}"
        );
    }
}

#[test]
fn the_error_for_a_relative_path_names_the_lookup_directory() {
    let error = validate_source("./missing.wav").expect_err("should be rejected");
    let message = error.to_string();
    assert!(message.contains("./missing.wav"), "{message}");
    assert!(message.contains("looked in"), "{message}");
}

#[test]
fn the_error_for_an_absolute_path_does_not_repeat_a_directory() {
    let error = validate_source("/nonexistent/clip.wav").expect_err("should be rejected");
    assert_eq!(
        error.to_string(),
        "local file not found: /nonexistent/clip.wav"
    );
}

#[test]
fn an_existing_local_file_is_accepted() {
    let path = fixture().to_string_lossy().into_owned();
    assert!(validate_source(&path).is_ok(), "{path} should validate");
}

#[test]
fn a_url_is_left_to_the_scheme_check() {
    assert!(validate_source("https://www.youtube.com/watch?v=dQw4w9WgXcQ").is_ok());
    assert!(validate_source("https://example.com/audio.mp3").is_ok());
    assert!(validate_source("ftp://example.com/x").is_err());
    assert!(
        validate_source("https://").is_err(),
        "a scheme with no host is not a URL"
    );
}

/// The two rejections read the same from the outside, and that is the point:
/// both are "this source is not usable", only one of them is a path.
///
/// The path-shaped one is caught by `validate_source` and names the file; the
/// scheme-shaped one is caught by the scheme check and names the scheme.
/// Routing the first into the second is what cost ten attempts on a typo.
#[test]
fn the_two_kinds_of_unusable_source_are_told_apart_by_their_message() {
    let path_shaped = validate_source("./missing.wav").expect_err("path-shaped");
    let scheme_shaped = validate_source("gopher://example.com").expect_err("scheme-shaped");

    assert!(path_shaped.to_string().contains("local file not found"));
    assert!(
        scheme_shaped.to_string().contains("gopher"),
        "the scheme-shaped message names the scheme it rejected: {scheme_shaped}"
    );
    assert!(
        !scheme_shaped.to_string().contains("local file not found"),
        "a scheme-shaped failure is not a missing file: {scheme_shaped}"
    );
}
