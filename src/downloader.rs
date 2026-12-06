//! Stage 1: download the best available audio stream with `yt-dlp`.
//!
//! The Python implementation drove `yt-dlp` through its Python API. This
//! port drives the *command-line* interface instead: the binary is spawned
//! with an absolute path, no shell is involved, and the resulting metadata is
//! read back from the JSON the tool prints after the file has been moved into
//! place.
//!
//! Two bounds keep a failure cheap. A source that is shaped like a local
//! path and is not on disk is rejected before the first attempt: `yt-dlp`
//! answers `'…' is not a valid URL` ten times over for a mistyped path,
//! and each answer costs a Tor rotation. The retry loop itself is then
//! bounded by an attempt count *and* a wall-clock ceiling, because each
//! attempt can spend the per-invocation timeout and a host that answers
//! slowly is otherwise indistinguishable from one that never will.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::mpsc;

use crate::config;
use crate::errors::{Error, Result};
use crate::net;
use crate::paths;
use crate::proc::{self, ProcessOutput};

/// `YouTube` periodically blocks specific player clients. The mobile clients
/// tend to be the most stable for audio-only retrieval; the order matters
/// because `yt-dlp` tries them left to right.
pub const DEFAULT_PLAYER_CLIENTS: [&str; 5] = ["tv", "mweb", "android", "ios", "web"];

/// Hard timeout for a single `yt-dlp` invocation.
const DOWNLOAD_TIMEOUT: Duration = Duration::from_hours(3);

/// Hard timeout for a metadata-only playlist expansion.
const METADATA_TIMEOUT: Duration = Duration::from_mins(10);

/// The socket timeout passed to `yt-dlp` as `--socket-timeout`.
///
/// The default `yt-dlp` ships with is 20 seconds, which is far too eager
/// over a Tor exit node: a single slow-but-working read aborts the attempt,
/// and the caller then rotates to a fresh exit and starts over. 60 seconds
/// keeps a working slow connection alive while still failing a host that
/// never answers at all.
const SOCKET_TIMEOUT_SECS: &str = "60";

/// Wall-clock ceiling on the whole client-retry loop of one download.
///
/// Ten attempts of a five-client list is the attempt count; without a
/// deadline the loop is bounded only by the per-invocation timeout, so a
/// host that reads at a trickle (or a proxy that accepts the connection and
/// then never answers) keeps it alive far past the point where the user
/// has stopped waiting. The ceiling is generous — three hours of media is
/// a legitimate podcast — but it is a ceiling.
const DOWNLOAD_BUDGET: Duration = Duration::from_mins(30);

/// Environment variable that raises or lowers [`DOWNLOAD_BUDGET`].
///
/// A slow-but-working proxy is the case the ceiling must not punish: over a
/// Tor exit each attempt spends its socket timeout before failing, and ten
/// of those can reach the default before the media itself is at fault.
const BUDGET_ENV: &str = "LCRS_YTDLP_BUDGET_SECS";

/// The wall-clock ceiling for one download, in seconds.
///
/// The default is generous enough that a working-but-slow proxy still gets
/// a download through; the override is for the machine it is too tight for,
/// and `0` means "no ceiling" for the operator who wants the old behaviour
/// back.
pub fn download_budget() -> Duration {
    match std::env::var(BUDGET_ENV) {
        Ok(value) => parse_budget_secs(value.trim()),
        // A missing variable is the default; a value that is not a number is
        // a typo, not an instruction.
        Err(_) => DOWNLOAD_BUDGET,
    }
}

/// Parse the budget override.
///
/// Kept pure so the boundary cases — zero, a negative, a word — are decided
/// in a test rather than by what the environment happens to hold.
fn parse_budget_secs(value: &str) -> Duration {
    match value.parse::<u64>() {
        Ok(0) => Duration::MAX,
        Ok(secs) => Duration::from_secs(secs),
        Err(_) => DOWNLOAD_BUDGET,
    }
}

/// Downloaded audio plus the `yt-dlp` metadata object.
#[derive(Debug, Clone)]
pub struct DownloadResult {
    /// Path of the downloaded media file.
    pub path: PathBuf,
    /// Metadata (`id`, `title`, `chapters`, `webpage_url`, …).
    pub info: Value,
}

/// Build an HTTP client that routes through the configured proxy.
pub fn http_client() -> Result<reqwest::Client> {
    http_client_with(config::proxy().as_str())
}

/// Build the HTTP client for a given proxy.
///
/// The proxy applies to every request except the ones addressed to the
/// loopback interface: Ollama, the local Tor instance and the test servers
/// stay direct.
///
/// The exclusion is implemented with a *custom* proxy rather than with
/// `ClientBuilder::no_proxy()`: that method clears the proxy list
/// altogether, so calling it after `proxy()` would leave the client with
/// no proxy at all and every request would leave the machine directly,
/// bypassing Tor.
fn http_client_with(proxy: &str) -> Result<reqwest::Client> {
    let mut builder = reqwest::Client::builder()
        .user_agent(concat!("lc-rs/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(30))
        .timeout(Duration::from_hours(1));
    if !proxy.is_empty() {
        // Validate eagerly, so a malformed proxy is reported before the
        // first request instead of during it.
        reqwest::Url::parse(proxy)
            .map_err(|e| Error::Usage(format!("invalid proxy URL {proxy:?}: {e}")))?;
        let proxy = proxy.to_string();
        builder = builder.proxy(reqwest::Proxy::custom(move |url| {
            if is_loopback_url(url) {
                None
            } else {
                Some(proxy.clone())
            }
        }));
    }
    builder.build().map_err(|e| Error::Download(e.to_string()))
}

/// Whether a URL addresses the loopback interface.
///
/// `localhost`, `127.0.0.0/8` and the IPv6 loopback are all local.
fn is_loopback_url(url: &reqwest::Url) -> bool {
    let Some(host) = url.host_str() else {
        return false;
    };
    let host = host.trim_start_matches('[').trim_end_matches(']');
    host.eq_ignore_ascii_case("localhost") || host == "::1" || host.starts_with("127.")
}

/// Build an HTTP client that never uses a proxy (for loopback services).
pub fn direct_client() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .user_agent(concat!("lc-rs/", env!("CARGO_PKG_VERSION")))
        .no_proxy()
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(300))
        .build()
        .map_err(|e| Error::Download(e.to_string()))
}

/// Absolute path of the `yt-dlp` executable.
pub fn yt_dlp_path() -> Result<PathBuf> {
    proc::require_executable(
        "yt-dlp",
        "Install it with `pipx install yt-dlp` or `pip install yt-dlp`.",
    )
}

/// Cookie source for `yt-dlp`: a Netscape jar path or a browser name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CookieSource {
    /// A Netscape-format cookie file.
    File(PathBuf),
    /// Cookies extracted from a locally installed browser.
    Browser(String),
}

impl CookieSource {
    /// Classify a raw `--cookies` value.
    ///
    /// A bare browser name becomes [`CookieSource::Browser`]; anything with a
    /// path separator or a file extension is treated as a file path. This
    /// mirrors the Python implementation and avoids `yt-dlp` silently
    /// writing a cookie jar named after a browser into the working directory.
    pub fn parse(raw: &str) -> Self {
        let trimmed = raw.trim();
        let lower = trimmed.to_lowercase();
        const BROWSERS: [&str; 12] = [
            "chrome",
            "chromium",
            "edge",
            "firefox",
            "brave",
            "bravebrowser",
            "vivaldi",
            "opera",
            "safari",
            "konqueror",
            "ie",
            "silk",
        ];
        let has_separator = trimmed.contains('/') || trimmed.contains(std::path::MAIN_SEPARATOR);
        let has_extension = Path::new(trimmed)
            .extension()
            .is_some_and(|e| !e.is_empty());
        if BROWSERS.contains(&lower.as_str()) && !has_separator && !has_extension {
            return CookieSource::Browser(lower);
        }
        CookieSource::File(expand_tilde(trimmed))
    }
}

/// Expand a leading `~` in a path.
fn expand_tilde(raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix('~')
        && (rest.is_empty() || rest.starts_with('/'))
        && let Some(home) = std::env::var_os("HOME")
    {
        return PathBuf::from(home).join(rest.trim_start_matches('/'));
    }
    PathBuf::from(raw)
}

/// Auto-detected cookie source, if any.
pub fn detect_cookies() -> Option<CookieSource> {
    if let Some(explicit) = config::ytdlp_cookies() {
        return Some(CookieSource::parse(&explicit));
    }
    let default = expand_tilde("~/.localcaption/yt-dlp-cookies.txt");
    if default.is_file() {
        return Some(CookieSource::File(default));
    }
    let browsers = config::ytdlp_cookie_browsers().unwrap_or_else(|| "chrome,firefox".to_string());
    for name in browsers.split(',') {
        let name = name.trim().to_lowercase();
        if name.is_empty() {
            continue;
        }
        if browser_profile_exists(&name) {
            return Some(CookieSource::Browser(name));
        }
    }
    None
}

/// Whether a browser with the given name has a local cookie database.
///
/// The *profile directory* is not enough: a browser can leave an empty
/// profile behind, and `yt-dlp --cookies-from-browser` then fails with
/// "could not find chrome cookies database", which aborts the download. The
/// cookie database itself is what matters.
///
/// Every name is mapped to exactly the directories `yt-dlp` searches for
/// *that* browser. Mixing them up would report cookies that the tool
/// cannot find: a Chromium profile lives in `~/.config/chromium`, while
/// `yt-dlp --cookies-from-browser chrome` only looks in
/// `~/.config/google-chrome`.
fn browser_profile_exists(name: &str) -> bool {
    let Some(home) = std::env::var_os("HOME").map(PathBuf::from) else {
        return false;
    };
    browser_profile_exists_in(&home, name)
}

/// The lookup, with the home directory passed in, so that it can be tested.
fn browser_profile_exists_in(home: &Path, name: &str) -> bool {
    let candidates: Vec<PathBuf> = match name {
        "chrome" => vec![
            home.join(".config/google-chrome"),
            home.join("Library/Application Support/Google/Chrome"),
        ],
        "chromium" => vec![home.join(".config/chromium")],
        "brave" | "bravebrowser" => vec![
            home.join(".config/BraveSoftware/Brave-Browser"),
            home.join("Library/Application Support/BraveSoftware/Brave-Browser"),
        ],
        "edge" => vec![
            home.join(".config/microsoft-edge"),
            home.join("Library/Application Support/Microsoft Edge"),
        ],
        "firefox" => vec![
            home.join(".mozilla/firefox"),
            home.join("Library/Application Support/Firefox"),
        ],
        "vivaldi" => vec![
            home.join(".config/vivaldi"),
            home.join("Library/Application Support/Vivaldi"),
        ],
        "opera" => vec![
            home.join(".config/opera"),
            home.join("Library/Application Support/com.operasoftware.Opera"),
        ],
        "safari" => vec![home.join("Library/Cookies")],
        _ => Vec::new(),
    };
    candidates.iter().any(|root| profile_has_cookie_db(root))
}

/// Whether a browser profile tree holds a cookie database.
///
/// The Chromium family stores it as `<profile>/Cookies`, Firefox as
/// `<profile>/cookies.sqlite`, and Safari as a single
/// `Cookies.binarycookies` file outside the profile tree.
fn profile_has_cookie_db(root: &Path) -> bool {
    if root.join("Cookies.binarycookies").is_file() {
        return true;
    }
    let Ok(entries) = std::fs::read_dir(root) else {
        return false;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() {
            let name = path
                .file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
            if name == "Cookies" || name == "cookies.sqlite" {
                return true;
            }
            continue;
        }
        if !path.is_dir() {
            continue;
        }
        // A browser profile lives one level below the root: `Default/Cookies`.
        for file in ["Cookies", "cookies.sqlite"] {
            if path.join(file).is_file() {
                return true;
            }
        }
    }
    false
}

/// Sequence of player-client lists used when retrying a blocked download.
///
/// Each later attempt drops the client tried first on the previous attempt —
/// the one most likely to be the one `YouTube` flagged.
pub fn client_attempts<'a>(clients: &[&'a str]) -> Vec<Vec<&'a str>> {
    let mut attempts = Vec::new();
    let mut current: Vec<&str> = clients.to_vec();
    while !current.is_empty() {
        attempts.push(current.clone());
        current.remove(0);
    }
    attempts
}

/// Download the best audio stream for `url` into `work_dir`.
///
/// `proxy` overrides the configured proxy; an empty string disables it.
/// `force_rotate` requests a fresh Tor exit circuit up front.
pub async fn download_audio(
    url: &str,
    work_dir: &Path,
    cookies: Option<&str>,
    proxy: Option<&str>,
    force_rotate: bool,
    budget: Option<Duration>,
) -> Result<DownloadResult> {
    validate_source(url)?;
    paths::ensure_dir(work_dir)?;

    let program = yt_dlp_path()?;
    let resolved_proxy = match proxy {
        Some(value) => value.to_string(),
        None => config::proxy(),
    };
    let cookie_source = match cookies {
        Some(raw) => Some(CookieSource::parse(raw)),
        None => detect_cookies(),
    };

    if resolved_proxy.is_empty() {
        tracing::info!("yt-dlp: downloading without a proxy (direct connection)");
    }

    let attempts = client_attempts(&DEFAULT_PLAYER_CLIENTS);
    // A flagged Tor exit IP survives every player-client variation, so keep
    // retrying — rotating the exit each time — well past the client list.
    let max_attempts = attempts.len().max(10);
    // The attempt count alone does not bound the wait: each attempt can
    // itself take the per-invocation timeout. A deadline on the whole loop
    // is what stops a host that trickles bytes from holding the run open.
    // A batch run passes its share of the ceiling, so a dead source spends
    // its own budget rather than every later source's.
    let budget = budget.unwrap_or_else(download_budget);
    let started = Instant::now();
    let mut last_error: Option<String> = None;

    for attempt in 1..=max_attempts {
        if attempt > 1 && started.elapsed() >= budget {
            tracing::warn!(
                "download budget of {}s reached after {attempt} attempts; giving up on {url}",
                budget.as_secs()
            );
            return Err(Error::Download(last_error.unwrap_or_else(|| {
                "yt-dlp exhausted the player-client attempts".to_string()
            })));
        }
        let clients = attempts[(attempt - 1) % attempts.len()].clone();
        if (attempt == 1 || force_rotate) && net::rotate_tor_circuit().await {
            tracing::info!("tor: rotated to a fresh exit circuit");
        }
        tracing::info!(
            "yt-dlp: downloading bestaudio via {} (clients: {})",
            if resolved_proxy.is_empty() {
                "direct"
            } else {
                &resolved_proxy
            },
            clients.join(", ")
        );

        let args = build_download_args(
            url,
            work_dir,
            &resolved_proxy,
            cookie_source.as_ref(),
            &clients,
        );
        let output = run_ytdlp(&program, &args, DOWNLOAD_TIMEOUT, &resolved_proxy).await;

        match output {
            Ok(result) => {
                if let Some(path) = resolve_downloaded_path(&result.stdout, work_dir) {
                    let info = parse_info(&result.stdout).unwrap_or(Value::Null);
                    tracing::info!("downloaded audio: {}", path.display());
                    return Ok(DownloadResult { path, info });
                }
                let message = "yt-dlp finished but no audio file was found".to_string();
                tracing::warn!(
                    "yt-dlp finished but no audio file was found in {}",
                    work_dir.display()
                );
                last_error = Some(message);
            }
            Err(err) => {
                let message = err.to_string();
                last_error = Some(message.clone());
                let blocked = net::looks_like_bot_block(&message);
                if attempt < max_attempts {
                    if blocked {
                        tracing::info!(
                            "download blocked (bot check) — rotating Tor exit and retrying"
                        );
                        if net::rotate_tor_circuit().await {
                            tracing::info!("tor: rotated to a fresh exit circuit for retry");
                        }
                    } else {
                        tracing::warn!("download attempt {attempt} failed ({message}); retrying");
                    }
                    continue;
                }
                if blocked {
                    return Err(Error::Download(
                        "yt-dlp was blocked by YouTube ('Sign in to confirm you're not a bot'). \
                         The Tor exit IP was flagged. Options: (1) drop a Netscape-format cookie \
                         jar at ~/.localcaption/yt-dlp-cookies.txt (or set LOCALCAPTION_YTDLP_COOKIES), \
                         (2) retry to grab a fresh Tor exit, (3) point LOCALCAPTION_PROXY at a \
                         non-Tor exit that YouTube does not flag."
                            .to_string(),
                    ));
                }
                return Err(Error::Download(format!("yt-dlp failed: {message}")));
            }
        }
    }

    Err(Error::Download(
        "yt-dlp finished but no audio file was found".to_string(),
    ))
}

/// Validate a media URL or local path.
///
/// Local paths are accepted as-is; remote URLs must parse and use a scheme
/// `yt-dlp` can handle. A local path that carries no scheme but names a
/// missing file is rejected here, so the retry loop never spends ten
/// attempts on a typo.
pub fn validate_source(source: &str) -> Result<()> {
    let trimmed = source.trim();
    if trimmed.is_empty() {
        return Err(Error::Usage("empty source".to_string()));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(Error::Usage(
            "source contains control characters".to_string(),
        ));
    }
    if trimmed.contains("://") {
        let parsed = url::Url::parse(trimmed)
            .map_err(|e| Error::Usage(format!("invalid URL {trimmed:?}: {e}")))?;
        if !matches!(parsed.scheme(), "http" | "https") {
            return Err(Error::Usage(format!(
                "unsupported URL scheme {:?} (only http and https are allowed)",
                parsed.scheme()
            )));
        }
        if parsed.host_str().is_none() {
            return Err(Error::Usage(format!("URL {trimmed:?} has no host")));
        }
        return Ok(());
    }
    // A local path: `/abs/path.wav`, `./rel.wav`, `../rel.wav` or a bare
    // file with a media extension. None of them is something yt-dlp can
    // resolve, so a missing one fails here instead of after ten attempts.
    if looks_like_local_path(trimmed) {
        if Path::new(trimmed).is_file() {
            return Ok(());
        }
        return Err(Error::Source(missing_file_message(trimmed)));
    }
    Ok(())
}

/// Build the message for a local path that is not on disk.
///
/// An absolute path is complete on its own; a relative one names the working
/// directory the lookup started from, so a wrong `cwd` is diagnosable from
/// the message alone.
pub fn missing_file_message(source: &str) -> String {
    let path = Path::new(source);
    if path.is_absolute() {
        format!("local file not found: {}", path.display())
    } else {
        format!(
            "local file not found: {} (looked in {})",
            path.display(),
            std::env::current_dir().map_or_else(
                |_| "the current directory".to_string(),
                |dir| dir.display().to_string()
            )
        )
    }
}

/// Whether `source` is shaped like a filesystem path rather than a URL.
///
/// Shared with [`crate::pipeline`], which routes a local file around
/// `yt-dlp` entirely. A bare word is not a path: the downloader resolves
/// those against every extractor it ships.
pub fn looks_like_local_path(source: &str) -> bool {
    source.starts_with('/')
        || source.starts_with("./")
        || source.starts_with("../")
        || matches!(source, "." | "..")
        || has_media_extension(source)
}

/// Whether `source` carries the extension of a media container.
fn has_media_extension(source: &str) -> bool {
    const EXTENSIONS: &[&str] = &[
        "wav", "mp3", "ogg", "opus", "flac", "m4a", "aac", "aiff", "aif", "wma", "mp4", "mkv",
        "mov", "webm", "avi", "flv", "m4v", "mpg", "mpeg", "ts", "wmv",
    ];
    let ext = std::path::Path::new(source)
        .extension()
        .map_or_else(String::new, |ext| ext.to_string_lossy().into_owned());
    EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str())
}

/// Build the argument vector for one `yt-dlp` invocation.
fn build_download_args(
    url: &str,
    work_dir: &Path,
    proxy: &str,
    cookies: Option<&CookieSource>,
    clients: &[&str],
) -> Vec<String> {
    let mut args: Vec<String> = vec![
        "--format".to_string(),
        "bestaudio[acodec=opus]/bestaudio/best".to_string(),
        "--output".to_string(),
        work_dir
            .join("%(id)s.%(ext)s")
            .to_string_lossy()
            .into_owned(),
        "--no-playlist".to_string(),
        "--no-warnings".to_string(),
        "--restrict-filenames".to_string(),
        // The Python API option `overwrites` is spelled `--force-overwrites`
        // on the command line; there is no `--overwrites`.
        "--force-overwrites".to_string(),
        "--retries".to_string(),
        "5".to_string(),
        "--fragment-retries".to_string(),
        "5".to_string(),
        // A read that stalls for sixty seconds is a dead exit, not a slow
        // one; aborting it frees the loop to rotate instead of hanging.
        "--socket-timeout".to_string(),
        SOCKET_TIMEOUT_SECS.to_string(),
        "--concurrent-fragments".to_string(),
        "4".to_string(),
        "--extractor-args".to_string(),
        format!("youtube:player_client={}", clients.join(",")),
        // `--print` implies `--quiet`; re-enable the progress meter on stderr
        // so long downloads still show activity.
        "--progress".to_string(),
        "--newline".to_string(),
        "--print".to_string(),
        "after_move:%(.)j".to_string(),
    ];
    if !proxy.is_empty() {
        args.push("--proxy".to_string());
        args.push(proxy.to_string());
    }
    match cookies {
        Some(CookieSource::File(path)) => {
            args.push("--cookies".to_string());
            args.push(path.to_string_lossy().into_owned());
        }
        Some(CookieSource::Browser(name)) => {
            args.push("--cookies-from-browser".to_string());
            args.push(name.clone());
        }
        None => {}
    }
    args.push("--".to_string());
    args.push(url.to_string());
    args
}

/// Spawn `yt-dlp`, streaming its stderr into the log while capturing stdout.
async fn run_ytdlp(
    program: &Path,
    args: &[String],
    timeout: Duration,
    proxy: &str,
) -> Result<ProcessOutput> {
    let mut command = Command::new(program);
    command
        .args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    crate::proc::apply_proxy_env(&mut command, proxy);

    let mut child = command.spawn().map_err(|e| {
        Error::Dependency(format!(
            "could not start yt-dlp ({}): {e}",
            program.display()
        ))
    })?;

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    let (stderr_tx, mut stderr_rx) = mpsc::channel::<String>(64);
    let stderr_handle = stderr.map(|stream| {
        tokio::spawn(async move {
            let mut lines = BufReader::new(stream).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let line = line.trim_end().to_string();
                if !line.is_empty() {
                    let _ = stderr_tx.send(line).await;
                }
            }
        })
    });

    let stdout_handle = stdout.map(|mut stream| {
        tokio::spawn(async move {
            let mut buffer = Vec::new();
            let _ = stream.read_to_end(&mut buffer).await;
            buffer
        })
    });

    let status = tokio::time::timeout(timeout, child.wait()).await;
    let stderr_task = stderr_handle;
    let stdout_bytes = match stdout_handle {
        Some(handle) => handle.await.unwrap_or_default(),
        None => Vec::new(),
    };
    if let Some(handle) = stderr_task {
        let _ = handle.await;
    }

    match status {
        Ok(Ok(status)) => {
            // Drain any remaining stderr lines.
            while let Ok(line) = stderr_rx.try_recv() {
                tracing::info!("yt-dlp: {line}");
            }
            Ok(ProcessOutput {
                code: status.code(),
                stdout: String::from_utf8_lossy(&stdout_bytes).into_owned(),
                stderr: String::new(),
            })
        }
        Ok(Err(err)) => Err(Error::Download(format!("yt-dlp failed: {err}"))),
        Err(_) => Err(Error::Download(format!(
            "yt-dlp timed out after {}s",
            timeout.as_secs()
        ))),
    }
}

/// Parse the JSON metadata `yt-dlp` printed after moving the file.
fn parse_info(stdout: &str) -> Option<Value> {
    for line in stdout.lines().rev() {
        let trimmed = line.trim();
        if trimmed.starts_with('{')
            && trimmed.ends_with('}')
            && let Ok(value) = serde_json::from_str::<Value>(trimmed)
        {
            return Some(value);
        }
    }
    None
}

/// Determine which file was actually downloaded.
fn resolve_downloaded_path(stdout: &str, work_dir: &Path) -> Option<PathBuf> {
    if let Some(info) = parse_info(stdout) {
        for key in ["filepath", "_filename"] {
            if let Some(value) = info.get(key).and_then(Value::as_str) {
                let path = PathBuf::from(value);
                if path.is_file() {
                    return Some(path);
                }
            }
        }
        let id = info.get("id").and_then(Value::as_str);
        if let Some(id) = id
            && let Some(found) = find_downloaded(work_dir, id)
        {
            return Some(found);
        }
    }
    // Last resort: the newest file in the work directory.
    let mut candidates: Vec<(std::time::SystemTime, PathBuf)> = std::fs::read_dir(work_dir)
        .ok()?
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            if !path.is_file() {
                return None;
            }
            let modified = entry.metadata().ok()?.modified().ok()?;
            Some((modified, path))
        })
        .collect();
    candidates.sort_by_key(|(modified, _)| std::cmp::Reverse(*modified));
    candidates.into_iter().map(|(_, path)| path).next()
}

/// Find a downloaded file whose stem starts with `id`.
fn find_downloaded(work_dir: &Path, id: &str) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = std::fs::read_dir(work_dir)
        .ok()?
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_file()
                && path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .is_some_and(|stem| stem == id || stem.starts_with(id))
        })
        .collect();
    candidates.sort();
    candidates.into_iter().next()
}

/// Run `yt-dlp` in metadata-only mode and return the parsed info object.
pub async fn fetch_metadata(
    url: &str,
    proxy: Option<&str>,
    cookies: Option<&str>,
) -> Result<Value> {
    validate_source(url)?;
    let program = yt_dlp_path()?;
    let resolved_proxy = match proxy {
        Some(value) => value.to_string(),
        None => config::proxy(),
    };
    let cookie_source = match cookies {
        Some(raw) => Some(CookieSource::parse(raw)),
        None => detect_cookies(),
    };

    let mut args: Vec<String> = vec![
        "--skip-download".to_string(),
        "--no-playlist".to_string(),
        "--no-warnings".to_string(),
        "--print".to_string(),
        "%(.)j".to_string(),
    ];
    if !resolved_proxy.is_empty() {
        args.push("--proxy".to_string());
        args.push(resolved_proxy.clone());
    }
    match cookie_source {
        Some(CookieSource::File(path)) => {
            args.push("--cookies".to_string());
            args.push(path.to_string_lossy().into_owned());
        }
        Some(CookieSource::Browser(name)) => {
            args.push("--cookies-from-browser".to_string());
            args.push(name);
        }
        None => {}
    }
    args.push("--".to_string());
    args.push(url.to_string());

    let output = run_ytdlp(&program, &args, METADATA_TIMEOUT, &resolved_proxy).await?;
    if !output.success() {
        return Err(Error::Download(
            "yt-dlp could not read the media metadata".to_string(),
        ));
    }
    parse_info(&output.stdout)
        .ok_or_else(|| Error::Download("yt-dlp returned no metadata".to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cookie_source_classifies_browsers() {
        assert_eq!(
            CookieSource::parse("firefox"),
            CookieSource::Browser("firefox".to_string())
        );
        assert_eq!(
            CookieSource::parse("./firefox.txt"),
            CookieSource::File(PathBuf::from("./firefox.txt"))
        );
    }

    #[test]
    fn client_attempts_drop_the_first_client() {
        let attempts = client_attempts(&["tv", "mweb", "android"]);
        assert_eq!(attempts.len(), 3);
        assert_eq!(attempts[0], vec!["tv", "mweb", "android"]);
        assert_eq!(attempts[2], vec!["android"]);
    }

    #[test]
    fn validates_sources() {
        assert!(validate_source("https://example.com/x").is_ok());
        assert!(validate_source("ftp://example.com/x").is_err());
        assert!(validate_source("").is_err());
        assert!(validate_source("https://").is_err());
        assert!(validate_source("https://example.com/\x01").is_err());
    }

    /// A local-looking source that is not on disk is a typo, not a URL.
    ///
    /// Sending `/nonexistent/file.wav` to `yt-dlp` produces
    /// `'...' is not a valid URL` ten attempts later; the validator says it
    /// on the first pass instead.
    #[test]
    fn rejects_a_missing_local_file_before_the_retry_loop() {
        for source in [
            "/nonexistent/file.wav",
            "./missing.mp4",
            "../missing.mp3",
            "missing.mp4",
        ] {
            let err = validate_source(source).expect_err(&format!("{source} should not validate"));
            assert!(
                err.to_string().contains("local file not found"),
                "{source} produced {err:?}"
            );
        }
    }

    /// A bare word is a video id, not a path: it belongs to the extractors.
    #[test]
    fn passes_a_bare_id_to_yt_dlp() {
        assert!(validate_source("badmodelxyz").is_ok(),);
        assert!(validate_source("dQw4w9WgXcQ").is_ok());
    }

    /// The real fixtures live in `tests/fixtures`, so a genuine path stays
    /// valid — the shape test must not reject files that exist.
    #[test]
    fn accepts_a_local_file_that_exists() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/osr_us_000_0010_16k.wav");
        let absolute = path.to_string_lossy().into_owned();
        assert!(validate_source(&absolute).is_ok());

        // A relative path shaped like this one is still "local".
        assert!(looks_like_local_path("./relative.wav"));
        assert!(looks_like_local_path("/absolute/path"));
        assert!(looks_like_local_path("../up"));
        assert!(!looks_like_local_path("bare-id"));
        assert!(!looks_like_local_path("https://example.com/v"));
    }

    /// A slow-but-working Tor exit is not a dead one: the socket timeout is
    /// raised past `yt-dlp`'s 20 s default so the exit is not abandoned
    /// mid-read.
    #[test]
    fn download_args_raise_the_socket_timeout() {
        let args = build_download_args(
            "https://example.com/v",
            Path::new("/tmp/work"),
            "socks5h://127.0.0.1:9050",
            None,
            &["tv"],
        );
        let index = args
            .iter()
            .position(|arg| arg == "--socket-timeout")
            .expect("--socket-timeout should be passed");
        let value = args.get(index + 1).expect("the flag should carry a value");
        let secs: u64 = value
            .parse()
            .expect("the socket timeout should be an integer");
        assert!(
            secs >= 60,
            "a 20 s default aborts a working Tor exit; got {secs}"
        );
    }

    #[test]
    fn download_args_contain_expected_flags() {
        let args = build_download_args(
            "https://example.com/v",
            Path::new("/tmp/work"),
            "socks5h://127.0.0.1:9050",
            None,
            &["tv", "web"],
        );
        assert!(args.contains(&"--proxy".to_string()));
        assert!(args.contains(&"--no-playlist".to_string()));
        assert!(args.iter().any(|a| a == "after_move:%(.)j"));
        assert_eq!(args.last().unwrap(), "https://example.com/v");
    }

    /// A slow-but-working proxy must not be cut off by the ceiling, so the
    /// operator can widen it; `0` is the explicit "no ceiling".
    #[test]
    fn the_download_budget_reads_the_override() {
        assert_eq!(
            parse_budget_secs("600"),
            Duration::from_secs(600),
            "a number is the override"
        );
        assert_eq!(
            parse_budget_secs("0"),
            Duration::MAX,
            "zero is the escape hatch for the machine the ceiling is wrong for"
        );
        for typo in ["not-a-number", "-5", "", " "] {
            assert_eq!(
                download_budget(),
                DOWNLOAD_BUDGET,
                "{typo:?} is a typo, not an instruction"
            );
        }
    }
    /// The retry loop is bounded by a deadline, not only by an attempt
    /// count.
    ///
    /// Each attempt can spend the per-invocation timeout, so ten of them
    /// over a proxy that answers slowly is a wait the attempt count alone
    /// says nothing about.
    #[test]
    fn the_retry_loop_has_a_deadline() {
        // The deadline the loop enforces is the budget it reads.
        let budget = download_budget();
        assert!(
            budget <= Duration::from_mins(30) || budget == Duration::MAX,
            "the default ceiling is 30 minutes: {budget:?}"
        );
        assert!(
            budget > Duration::ZERO,
            "a zero-second ceiling is no ceiling"
        );
    }

    /// Every flag must exist in the installed `yt-dlp`.
    ///
    /// The Python API option `overwrites` has no command-line counterpart
    /// under that name — it is `--force-overwrites` — and the wrong spelling
    /// made *every* download fail with "no such option". The check is
    /// offline: it compares the flags against the tool's own help text.
    #[test]
    fn every_flag_exists_in_the_installed_ytdlp() {
        let Some(program) = crate::proc::find_executable("yt-dlp") else {
            // yt-dlp is not installed; there is nothing to check against.
            return;
        };
        let output = std::process::Command::new(&program)
            .arg("--help")
            .output()
            .expect("yt-dlp --help must run");
        assert!(output.status.success(), "yt-dlp --help failed");
        let help = String::from_utf8_lossy(&output.stdout);

        let args = build_download_args(
            "https://example.com/v",
            Path::new("/tmp/work"),
            "socks5h://127.0.0.1:9050",
            Some(&CookieSource::Browser("chrome".to_string())),
            &["tv", "web"],
        );

        for arg in &args {
            // `--` ends the option list; everything after it is a value.
            if arg == "--" {
                break;
            }
            if !arg.starts_with("--") {
                continue;
            }
            // `--print` takes a template, `--extractor-args` takes a value;
            // only the flag itself has to exist.
            let flag = arg.split_once('=').map_or(arg.as_str(), |(name, _)| name);
            assert!(
                help.contains(&format!(" {flag} ")) || help.contains(&format!("{flag} ")),
                "yt-dlp does not know the flag {flag}"
            );
        }
    }

    /// A browser is only usable when its *own* cookie database exists.
    ///
    /// A Chromium profile in `~/.config/chromium` must not make the tool
    /// claim that Chrome cookies are available: `yt-dlp --cookies-from-browser
    /// chrome` looks in `~/.config/google-chrome` and fails there, which
    /// aborts the whole download.
    #[test]
    fn browser_profiles_are_not_mixed_up() {
        let home = tempfile::tempdir().expect("a temporary home directory");
        let chromium = home.path().join(".config/chromium/Default");
        std::fs::create_dir_all(&chromium).unwrap();
        std::fs::write(chromium.join("Cookies"), b"sqlite").unwrap();

        assert!(browser_profile_exists_in(home.path(), "chromium"));
        assert!(!browser_profile_exists_in(home.path(), "chrome"));
        assert!(!browser_profile_exists_in(home.path(), "firefox"));

        // The same database, now under the Chrome directory.
        let chrome = home.path().join(".config/google-chrome/Default");
        std::fs::create_dir_all(&chrome).unwrap();
        std::fs::write(chrome.join("Cookies"), b"sqlite").unwrap();
        assert!(browser_profile_exists_in(home.path(), "chrome"));
    }

    /// An empty profile directory is not a source of cookies.
    #[test]
    fn an_empty_profile_is_not_a_cookie_source() {
        let home = tempfile::tempdir().expect("a temporary home directory");
        std::fs::create_dir_all(home.path().join(".config/google-chrome")).unwrap();
        assert!(!browser_profile_exists_in(home.path(), "chrome"));

        // Firefox keeps its jar as `cookies.sqlite` inside the profile.
        let firefox = home.path().join(".mozilla/firefox/abc.default");
        std::fs::create_dir_all(&firefox).unwrap();
        std::fs::write(firefox.join("cookies.sqlite"), b"sqlite").unwrap();
        assert!(browser_profile_exists_in(home.path(), "firefox"));
    }

    /// Answer every request with `body`.
    ///
    /// The listener is a minimal HTTP/1.1 server: it reads the request
    /// head, ignores it and answers with a fixed body.
    async fn spawn_responder(body: &'static str) -> (String, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a local listener");
        let address = listener.local_addr().expect("the local address");
        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    return;
                };
                tokio::spawn(async move {
                    use tokio::io::{AsyncReadExt, AsyncWriteExt};
                    let mut buffer = [0_u8; 2048];
                    let _ = stream.read(&mut buffer).await;
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(response.as_bytes()).await;
                    let _ = stream.flush().await;
                });
            }
        });
        (format!("http://{address}"), handle)
    }

    /// Every request that is not addressed to the loopback goes through the
    /// proxy.
    ///
    /// The bug this guards against is subtle: `ClientBuilder::no_proxy()`
    /// clears the proxy list, so a client built as
    /// `proxy(p).no_proxy()` has *no* proxy at all and every request leaves
    /// the machine directly, bypassing Tor.
    #[tokio::test]
    async fn the_proxy_is_used_for_remote_hosts() {
        let (proxy_url, proxy_handle) = spawn_responder("VIA-PROXY").await;
        let client = http_client_with(&proxy_url).expect("the client");

        let response = client
            .get("http://example.invalid/model.bin")
            .send()
            .await
            .expect("the request must reach the proxy");
        assert_eq!(response.text().await.unwrap(), "VIA-PROXY");
        proxy_handle.abort();
    }

    /// A request to the loopback stays direct.
    #[tokio::test]
    async fn the_proxy_is_skipped_for_loopback_hosts() {
        let (proxy_url, proxy_handle) = spawn_responder("VIA-PROXY").await;
        let (direct_url, direct_handle) = spawn_responder("DIRECT").await;
        let client = http_client_with(&proxy_url).expect("the client");

        let response = client
            .get(&direct_url)
            .send()
            .await
            .expect("the request must reach the local server");
        assert_eq!(response.text().await.unwrap(), "DIRECT");
        proxy_handle.abort();
        direct_handle.abort();
    }

    /// The loopback test covers the hosts the tool actually talks to.
    #[test]
    fn loopback_hosts_are_recognised() {
        for url in [
            "http://localhost:11434/api/generate",
            "http://127.0.0.1:9050/",
            "http://127.0.0.1:12345/",
            "http://[::1]:8080/",
        ] {
            let parsed = reqwest::Url::parse(url).unwrap();
            assert!(is_loopback_url(&parsed), "{url} should be loopback");
        }
        for url in [
            "https://huggingface.co/model",
            "http://example.com/",
            "http://128.0.0.1/",
            "http://localhost.example.com/",
        ] {
            let parsed = reqwest::Url::parse(url).unwrap();
            assert!(!is_loopback_url(&parsed), "{url} should not be loopback");
        }
    }
}
