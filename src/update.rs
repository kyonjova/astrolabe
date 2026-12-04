use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use serde_json::Value;

const REPO: &str = "original-el8/astrolabe";
const LATEST_RELEASE_API: &str = "https://api.github.com/repos/original-el8/astrolabe/releases/latest";

#[derive(Clone, Debug)]
pub struct ReleaseInfo {
    pub tag: String,
    pub version: String,
    pub asset_name: String,
    pub download_url: String,
}

#[derive(Clone, Debug)]
pub enum UpdateOutcome {
    AlreadyUpToDate { current: String, latest: String },
    Updated { from: String, to: String, exe_path: PathBuf },
}

pub fn current_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

pub fn expected_asset_name() -> Result<&'static str> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => Ok("astrolabe-linux-x86_64.tar.gz"),
        ("linux", "aarch64") => Ok("astrolabe-linux-aarch64.tar.gz"),
        ("macos", "aarch64") => Ok("astrolabe-darwin-aarch64.tar.gz"),
        (os, arch) => bail!("no prebuilt release asset for {os}-{arch} (use cargo install --git)"),
    }
}

/// Parses `vX.Y.Z` or `X.Y.Z` into `(major, minor, patch)`.
pub fn parse_semver(raw: &str) -> Option<(u64, u64, u64)> {
    let clean = raw.trim().trim_start_matches(['v', 'V']);
    let core = clean.split(['-', '+']).next()?;
    let mut parts = core.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts.next().unwrap_or("0").parse().ok()?;
    Some((major, minor, patch))
}

pub fn is_newer(latest: &str, current: &str) -> bool {
    match (parse_semver(latest), parse_semver(current)) {
        (Some(l), Some(c)) => l > c,
        _ => latest.trim_start_matches('v') != current.trim_start_matches('v'),
    }
}

/// Checks GitHub Releases for the latest Astrolabe release matching this OS/architecture.
pub async fn check_latest_release() -> Result<ReleaseInfo> {
    let asset_name = expected_asset_name()?;
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(4))
        .timeout(Duration::from_secs(10))
        .user_agent(format!("astrolabe/{}", current_version()))
        .build()?;

    let resp = client
        .get(LATEST_RELEASE_API)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await
        .context("failed to query GitHub releases")?;

    if !resp.status().is_success() {
        bail!("GitHub releases API returned HTTP {}", resp.status());
    }
    let val: Value = resp.json().await.context("invalid GitHub releases JSON")?;
    let tag = val["tag_name"]
        .as_str()
        .ok_or_else(|| anyhow!("release missing tag_name"))?
        .to_string();
    let version = tag.trim_start_matches(['v', 'V']).to_string();

    let download_url = val["assets"]
        .as_array()
        .and_then(|arr| {
            arr.iter().find_map(|a| {
                let name = a["name"].as_str()?;
                if name == asset_name {
                    a["browser_download_url"].as_str().map(str::to_owned)
                } else {
                    None
                }
            })
        })
        .ok_or_else(|| {
            anyhow!(
                "release {tag} has no asset named {asset_name} yet (CI may still be building it)"
            )
        })?;

    Ok(ReleaseInfo {
        tag,
        version,
        asset_name: asset_name.to_string(),
        download_url,
    })
}

/// Downloads the latest release binary (if newer or `force == true`), verifies it executes
/// cleanly, and atomically replaces the current executable.
pub async fn perform_self_update(force: bool) -> Result<UpdateOutcome> {
    let current = current_version().to_string();
    let rel = check_latest_release().await?;
    if !force && !is_newer(&rel.version, &current) {
        return Ok(UpdateOutcome::AlreadyUpToDate {
            current,
            latest: rel.version,
        });
    }

    let exe_path = std::env::current_exe().context("cannot determine current executable path")?;
    let exe_dir = exe_path
        .parent()
        .ok_or_else(|| anyhow!("executable has no parent directory"))?;

    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(6))
        .timeout(Duration::from_secs(60))
        .user_agent(format!("astrolabe/{}", current_version()))
        .build()?;

    let bytes = client
        .get(&rel.download_url)
        .send()
        .await
        .context("failed to download release tarball")?
        .error_for_status()
        .context("release tarball download failed")?
        .bytes()
        .await
        .context("failed reading release tarball body")?;

    let exe_path_clone = exe_path.clone();
    let exe_dir_clone = exe_dir.to_path_buf();
    let asset_name = rel.asset_name.clone();
    let bytes_vec = bytes.to_vec();

    tokio::task::spawn_blocking(move || {
        install_tarball_over_exe(&bytes_vec, &asset_name, &exe_dir_clone, &exe_path_clone)
    })
    .await
    .context("update install task panicked")??;

    Ok(UpdateOutcome::Updated {
        from: current,
        to: rel.version,
        exe_path,
    })
}

fn install_tarball_over_exe(
    tarball_bytes: &[u8],
    asset_name: &str,
    exe_dir: &Path,
    exe_path: &Path,
) -> Result<()> {
    let stage_dir = std::env::temp_dir().join(format!("astrolabe-update-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&stage_dir);
    std::fs::create_dir_all(&stage_dir).context("failed to create temp update dir")?;

    let result = (|| -> Result<()> {
        let tar_path = stage_dir.join(asset_name);
        std::fs::write(&tar_path, tarball_bytes).context("failed to write downloaded tarball")?;

        let status = Command::new("tar")
            .args(["-xzf"])
            .arg(&tar_path)
            .arg("-C")
            .arg(&stage_dir)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .status()
            .context("failed to run `tar` to extract release")?;
        if !status.success() {
            bail!("`tar -xzf` failed with {status}");
        }

        let extracted = stage_dir.join("astrolabe");
        if !extracted.is_file() {
            bail!("downloaded archive did not contain `astrolabe` binary");
        }

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&extracted, std::fs::Permissions::from_mode(0o755))?;
        }

        // Verify the downloaded binary actually executes on this machine before swapping.
        let verify = Command::new(&extracted)
            .arg("--version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .context("failed to execute downloaded binary for verification")?;
        if !verify.success() {
            bail!("downloaded binary failed `--version` verification check");
        }

        // Copy into target directory as a sibling temp file, then atomically rename over exe_path
        // (avoids EXDEV across filesystems and ETXTBSY while the current binary is running).
        let sibling_tmp = exe_dir.join(format!(".astrolabe.new.{}", std::process::id()));
        if let Err(e) = std::fs::copy(&extracted, &sibling_tmp) {
            bail!(
                "cannot write to {} ({e}) — try running `curl -fsSL https://raw.githubusercontent.com/{REPO}/main/install.sh | bash`",
                exe_dir.display()
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&sibling_tmp, std::fs::Permissions::from_mode(0o755));
        }
        if let Err(e) = std::fs::rename(&sibling_tmp, exe_path) {
            let _ = std::fs::remove_file(&sibling_tmp);
            bail!("atomic replace of {} failed: {e}", exe_path.display());
        }
        Ok(())
    })();

    let _ = std::fs::remove_dir_all(&stage_dir);
    result
}

/// Replaces the current process with the newly updated binary using the original CLI arguments.
#[cfg(unix)]
pub fn exec_restart(exe_path: &Path) -> Result<()> {
    use std::os::unix::process::CommandExt;
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    let err = Command::new(exe_path).args(args).exec();
    Err(anyhow!("failed to re-exec {}: {err}", exe_path.display()))
}

#[cfg(not(unix))]
pub fn exec_restart(_exe_path: &Path) -> Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compares_semver_tags_accurately() {
        assert!(is_newer("v0.1.2", "0.1.1"));
        assert!(is_newer("0.1.10", "0.1.9"));
        assert!(is_newer("v0.2.0", "0.1.99"));
        assert!(!is_newer("v0.1.1", "0.1.1"));
        assert!(!is_newer("0.1.0", "0.1.1"));
    }

    #[test]
    fn parses_valid_and_prerelease_semver() {
        assert_eq!(parse_semver("v1.2.3"), Some((1, 2, 3)));
        assert_eq!(parse_semver("0.1.2-rc1"), Some((0, 1, 2)));
        assert_eq!(parse_semver("invalid"), None);
    }
}
