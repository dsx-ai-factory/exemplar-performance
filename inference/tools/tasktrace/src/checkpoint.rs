// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A saved copy of a profile container's files after a recorded step.
//!
//! `--save-checkpoint DIR` profiles steps 1 through `--through-step` in Docker
//! and commits the container's files to a tagged image. `--checkpoint DIR`
//! starts a later profile from that image at the next step instead of
//! replaying the earlier ones. A checkpoint holds files, not running
//! processes, so saving needs Docker, which can see a process a step left
//! running and warn that a resumed profile starts without it; Enroot kills
//! such processes unseen when its container stops.

use crate::profile_container::CheckpointImage;
use crate::step_range::StepRange;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::io;
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};

const SCHEMA_VERSION: &str = "tasktrace-checkpoint.v1";
const MANIFEST: &str = "checkpoint.json";
const REPLAY_REPORT: &str = "replay_report.json";

/// What a profile resuming from a checkpoint must share with the run that saved it.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Setup {
    /// `atif` or `trace`.
    format: String,
    source_sha256: String,
    runtime: String,
    pacing: String,
    /// Where and how the replay runs commands; `patch_roots` is ATIF's only.
    workdir: String,
    shell: String,
    patch_roots: Vec<String>,
    /// Only a digest of the `--env` assignments, which can hold secrets; the
    /// saved image keeps their names with empty values.
    environment_sha256: String,
}

impl Setup {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        format: &str,
        source: &Path,
        runtime: &str,
        pacing: &str,
        workdir: &str,
        shell: &str,
        patch_roots: &[String],
        environment: &[String],
    ) -> io::Result<Self> {
        let digest = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        Ok(Self {
            format: format.to_owned(),
            source_sha256: digest(&fs::read(source)?),
            runtime: runtime.to_owned(),
            pacing: pacing.to_owned(),
            workdir: workdir.to_owned(),
            shell: shell.to_owned(),
            patch_roots: patch_roots.to_vec(),
            environment_sha256: digest(&serde_json::to_vec(environment)?),
        })
    }
}

/// The image `docker commit` saved, and the tag that keeps it from being pruned.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
struct SavedImage {
    image: String,
    tag: String,
}

/// What `--save-checkpoint` records in `DIR/checkpoint.json`.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
struct Checkpoint {
    schema_version: String,
    #[serde(flatten)]
    setup: Setup,
    through_step: NonZeroU64,
    /// The save run's `--image`, and its identity.
    source_image: String,
    source_image_identity: Value,
    saved_image: SavedImage,
    /// What was still running after `through_step`: a checkpoint holds files,
    /// not processes, so a resumed profile starts without these.
    left_running: Vec<String>,
    /// Where the container mounted Docker volumes, whose files `docker
    /// commit` leaves out, so a resumed profile starts without them.
    unsaved_volumes: Vec<String>,
    /// It ran after `through_step`, so its changes are in the saved files.
    verification_command: Option<String>,
    /// Whether the replay through `through_step` reproduced every recorded
    /// outcome.
    valid: bool,
}

impl Checkpoint {
    fn read(directory: &Path) -> Result<Self, String> {
        let path = directory.join(MANIFEST);
        let read =
            || -> io::Result<Self> { Ok(serde_json::from_str(&fs::read_to_string(&path)?)?) };
        let checkpoint = read()
            .map_err(|error| format!("unable to read checkpoint {}: {error}", path.display()))?;
        if checkpoint.schema_version != SCHEMA_VERSION {
            return Err(format!(
                "unsupported checkpoint schema {:?} in {}",
                checkpoint.schema_version,
                path.display()
            ));
        }
        if !checkpoint.valid {
            return Err(format!(
                "checkpoint {} is invalid; its save run's pipeline_report.json says why",
                path.display()
            ));
        }
        Ok(checkpoint)
    }

    /// Print, as the profile command does, how the saved files differ from
    /// the recording's state after `through_step`.
    fn warn(&self) {
        let step = self.through_step;
        let mut warnings = Vec::new();
        if !self.left_running.is_empty() {
            warnings.push(format!(
                "still running after step {step}, so a profile resumed from this checkpoint starts without it: {}",
                self.left_running.join("; ")
            ));
        }
        if !self.unsaved_volumes.is_empty() {
            warnings.push(format!(
                "docker commit does not save files in Docker volumes, so a profile resumed from this checkpoint starts without the files under: {}",
                self.unsaved_volumes.join(", ")
            ));
        }
        if let Some(command) = &self.verification_command {
            warnings.push(format!(
                "--verification-command ran after step {step}, so its changes are in the checkpoint: {command}"
            ));
        }
        for warning in warnings {
            eprintln!(
                "tasktrace profile {}: warning: {warning}",
                self.setup.format
            );
        }
    }

    /// Start a profile with `setup` from the saved image at the step after the checkpoint.
    fn start(
        &self,
        setup: &Setup,
        image: &mut Option<String>,
        step_range: &mut StepRange,
    ) -> Result<(), String> {
        let saved = &self.setup;
        for (option, saved, now) in [
            ("input format", &saved.format, &setup.format),
            ("--runtime", &saved.runtime, &setup.runtime),
            ("--pacing", &saved.pacing, &setup.pacing),
            ("--workdir", &saved.workdir, &setup.workdir),
            ("--shell", &saved.shell, &setup.shell),
            (
                "--patch-root",
                &saved.patch_roots.join(" "),
                &setup.patch_roots.join(" "),
            ),
        ] {
            if saved != now {
                return Err(format!(
                    "--checkpoint was saved with {option} {saved}, not {now}"
                ));
            }
        }
        if saved.source_sha256 != setup.source_sha256 {
            return Err(format!(
                "--checkpoint was saved from a different {} file",
                saved.format
            ));
        }
        if saved.environment_sha256 != setup.environment_sha256 {
            return Err("--checkpoint was saved with different --env assignments".to_owned());
        }
        if image.is_some() {
            return Err("--checkpoint supplies the image; drop --image".to_owned());
        }
        let from_step = self
            .through_step
            .checked_add(1)
            .ok_or("checkpoint step is out of range")?;
        if let Some(step) = step_range.from_step.filter(|step| *step != from_step) {
            return Err(format!(
                "--checkpoint resumes at step {from_step}, not --from-step {step}"
            ));
        }
        step_range.from_step = Some(from_step);
        *image = Some(self.saved_image.image.clone());
        Ok(())
    }
}

/// A profile's `--checkpoint` and `--save-checkpoint` options.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CheckpointArgs {
    resume_from: Option<PathBuf>,
    save_to: Option<PathBuf>,
    /// The checkpoint resumed from, once validated.
    resumed: Option<Checkpoint>,
    /// This profile's setup, once validated.
    setup: Option<Setup>,
    /// A save run's `--verification-command`, once validated.
    verification_command: Option<String>,
}

impl CheckpointArgs {
    /// Take the directory that `option` (`--checkpoint` or `--save-checkpoint`) names.
    pub fn set(&mut self, option: &str, directory: String) {
        *if option == "--checkpoint" {
            &mut self.resume_from
        } else {
            &mut self.save_to
        } = Some(directory.into());
    }

    pub fn resumes(&self) -> bool {
        self.resume_from.is_some()
    }

    pub fn saves(&self) -> bool {
        self.save_to.is_some()
    }

    /// The `--image` of the save run whose checkpoint this profile resumes.
    pub fn source_image(&self) -> Option<&str> {
        self.resumed
            .as_ref()
            .map(|checkpoint| checkpoint.source_image.as_str())
    }

    /// How the tag of the image a save run commits starts: the checkpoint
    /// directory's name, in the characters a Docker tag allows.
    pub fn image_label(&self) -> Option<String> {
        let name: String = self
            .save_to
            .as_ref()?
            .file_name()?
            .to_string_lossy()
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || "._-".contains(c) {
                    c
                } else {
                    '-'
                }
            })
            .take(100)
            .collect();
        let name = name.trim_start_matches(['.', '-']);
        Some(if name.is_empty() { "checkpoint" } else { name }.to_owned())
    }

    /// Start the profile from `--checkpoint`, which supplies its image and
    /// first step, and check that `--save-checkpoint` can save. `prepare`
    /// names a given option that changes files before step 1, which a resumed
    /// profile must not run again. Saving needs Docker, one replay of every
    /// step up to the checkpoint, and a new directory.
    pub fn validate(
        mut self,
        setup: impl FnOnce() -> io::Result<Setup>,
        image: &mut Option<String>,
        step_range: &mut StepRange,
        prepare: Option<&str>,
        verification_command: Option<&str>,
        allowlist: bool,
    ) -> Result<Self, String> {
        if !self.resumes() && !self.saves() {
            return Ok(self);
        }
        let setup =
            setup().map_err(|error| format!("unable to read the checkpointed input: {error}"))?;
        if let Some(directory) = &mut self.resume_from {
            if let Some(option) = prepare {
                return Err(format!(
                    "--checkpoint already holds what {option} did before step 1; drop {option}"
                ));
            }
            let checkpoint = Checkpoint::read(directory)?;
            checkpoint.start(&setup, image, step_range)?;
            *directory = fs::canonicalize(&*directory).map_err(|error| error.to_string())?;
            self.resumed = Some(checkpoint);
        }
        if let Some(directory) = &self.save_to {
            let refusals = [
                (
                    setup.runtime != "docker",
                    "--save-checkpoint needs --runtime docker, which can see a process a step left running",
                ),
                (
                    step_range.through_step.is_none(),
                    "--save-checkpoint needs --through-step",
                ),
                (
                    step_range.from_step.is_some(),
                    "--save-checkpoint replays from step 1; drop --from-step and --checkpoint",
                ),
                // The allowlist proxy's environment would stay in the saved image.
                (
                    allowlist,
                    "--save-checkpoint does not support --network-policy allowlist",
                ),
                (
                    fs::read_dir(directory).is_ok_and(|mut entries| entries.next().is_some()),
                    "--save-checkpoint directory must be new or empty",
                ),
            ];
            if let Some((_, refusal)) = refusals.into_iter().find(|(refused, _)| *refused) {
                return Err(refusal.to_owned());
            }
            self.verification_command = verification_command.map(str::to_owned);
        }
        self.setup = Some(setup);
        Ok(self)
    }

    /// Before a resumed run, put the save run's replay report where the resumed
    /// replay reads the Claude Code shell it left.
    pub fn stage_prefix_report(&self, output_dir: &Path) -> io::Result<()> {
        if let Some(directory) = &self.resume_from {
            let prefix = output_dir.join("replay/prefix");
            fs::create_dir_all(&prefix)?;
            fs::copy(directory.join(REPLAY_REPORT), prefix.join(REPLAY_REPORT))?;
        }
        Ok(())
    }

    /// Record the checkpoint in a profile's report fields. A resumed profile's
    /// prefix is the save run's replay of the earlier steps, copied here, and
    /// the pipeline judges its outcomes as usual; what the saved files lack
    /// or add is recorded beside it. A save run's replay is judged as the
    /// prefix of the range that will resume from it.
    pub fn report_into(&self, fields: &mut Value, output_dir: &Path) -> io::Result<()> {
        if let (Some(directory), Some(checkpoint)) = (&self.resume_from, &self.resumed) {
            let prefix = output_dir.join("replay/prefix");
            fs::create_dir_all(&prefix)?;
            fs::copy(directory.join(REPLAY_REPORT), prefix.join(REPLAY_REPORT))?;
            fields["step_range"]["prefix"] = json!({
                "through_step": checkpoint.through_step,
                "replay_report": prefix.join(REPLAY_REPORT).to_string_lossy(),
                "checkpoint": directory.join(MANIFEST).to_string_lossy(),
                "source_image_identity": checkpoint.source_image_identity,
                "left_running": checkpoint.left_running,
                "unsaved_volumes": checkpoint.unsaved_volumes,
                "verification_command": checkpoint.verification_command,
            });
            checkpoint.warn();
        }
        if self.saves() {
            fields["checkpoint"] = json!({
                "replay_report": output_dir.join("replay").join(REPLAY_REPORT).to_string_lossy(),
            });
        }
        Ok(())
    }

    /// Write `DIR/checkpoint.json` for a finished save run, with a copy of its
    /// replay report, and leave the run's image to it. Unless the write
    /// succeeds and the checkpoint is valid, dropping `image` removes it: a
    /// resume refuses an invalid checkpoint, and its reports say why.
    pub fn save(
        &self,
        step_range: StepRange,
        report: &Value,
        output_dir: &Path,
        image: Option<CheckpointImage>,
    ) -> Result<(), String> {
        let (Some(directory), Some(setup)) = (&self.save_to, &self.setup) else {
            return Ok(());
        };
        // Processes at the finish gate, ATIF background sessions the replay
        // ended, and trace helpers it killed.
        let replay: Value = fs::read(output_dir.join("replay").join(REPLAY_REPORT))
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_default();
        let left_running = [
            &report["checkpoint_image"]["left_running"],
            &replay["summary"]["sessions_terminated_at_end"],
            &replay["orphan_adoption"]["helpers_killed_after_last_action"],
        ]
        .into_iter()
        .flat_map(|left| left.as_array().into_iter().flatten())
        .map(|left| match left.as_str() {
            Some(session) => format!("background session {session}"),
            None => ["cmdline", "name", "comm"]
                .into_iter()
                .find_map(|key| left[key].as_str().filter(|text| !text.is_empty()))
                .map_or_else(|| format!("pid {}", left["pid"]), str::to_owned),
        })
        .collect();
        let checkpoint = Checkpoint {
            schema_version: SCHEMA_VERSION.to_owned(),
            setup: setup.clone(),
            through_step: step_range
                .through_step
                .ok_or("--save-checkpoint needs --through-step")?,
            source_image: report["image"].as_str().unwrap_or_default().to_owned(),
            source_image_identity: report["image_identity"].clone(),
            saved_image: SavedImage::deserialize(&report["checkpoint_image"])
                .map_err(|_| "the profile saved no checkpoint image")?,
            left_running,
            unsaved_volumes: Vec::deserialize(&report["checkpoint_image"]["unsaved_volumes"])
                .unwrap_or_default(),
            verification_command: self.verification_command.clone(),
            valid: report["checkpoint"]["valid"] == true,
        };
        // Write into a directory beside DIR that only this save creates, then
        // rename it onto DIR: the rename replaces only a missing or empty DIR,
        // so a checkpoint's files come from one save run even when another
        // run names the same directory.
        let name = directory
            .file_name()
            .ok_or("--save-checkpoint needs a directory name")?;
        let id = checkpoint.saved_image.image.trim_start_matches("sha256:");
        let staging = directory.with_file_name(format!(
            ".{}.saving-{}",
            name.to_string_lossy(),
            &id[..id.len().min(12)]
        ));
        let failed = |error: io::Error| {
            format!(
                "unable to write checkpoint {}: {error}",
                directory.display()
            )
        };
        if let Some(parent) = staging.parent() {
            fs::create_dir_all(parent).map_err(failed)?;
        }
        fs::create_dir(&staging).map_err(failed)?;
        let write = || -> io::Result<()> {
            fs::copy(
                output_dir.join("replay").join(REPLAY_REPORT),
                staging.join(REPLAY_REPORT),
            )?;
            let mut bytes = serde_json::to_vec_pretty(&checkpoint)?;
            bytes.push(b'\n');
            fs::write(staging.join(MANIFEST), bytes)?;
            fs::rename(&staging, directory)
        };
        write().map_err(|error| {
            let _ = fs::remove_dir_all(&staging);
            failed(error)
        })?;
        if checkpoint.valid {
            if let Some(image) = image {
                image.keep();
            }
        } else if let Some(image) = image {
            drop(image);
            eprintln!(
                "tasktrace profile {}: warning: the checkpoint is invalid, so its image was removed; this run's pipeline_report.json says why",
                setup.format
            );
        }
        checkpoint.warn();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn range(from_step: u64, through_step: u64) -> StepRange {
        StepRange {
            from_step: NonZeroU64::new(from_step),
            through_step: NonZeroU64::new(through_step),
        }
    }

    /// The setup of an ATIF profile of `source`, unpaced, with `--env A=1`.
    fn setup(source: &Path, runtime: &str) -> io::Result<Setup> {
        Setup::new(
            "atif",
            source,
            runtime,
            "unpaced",
            "/app",
            "/bin/bash",
            &["/tmp".to_owned()],
            &["A=1".to_owned()],
        )
    }

    fn options(option: &str, directory: &Path) -> CheckpointArgs {
        let mut options = CheckpointArgs::default();
        options.set(option, directory.to_string_lossy().into_owned());
        options
    }

    /// Save a checkpoint through step 3 of `source` the way a finished save
    /// run would.
    fn saved(
        root: &Path,
        source: &Path,
        valid: bool,
        image: Option<CheckpointImage>,
    ) -> Result<PathBuf, String> {
        let directory = root.join("checkpoint");
        let mut step_range = range(0, 3);
        let save = options("--save-checkpoint", &directory)
            .validate(
                || setup(source, "docker"),
                &mut Some("sha256:source".to_owned()),
                &mut step_range,
                None,
                None,
                false,
            )
            .unwrap();
        let output = root.join("save-run");
        fs::create_dir_all(output.join("replay")).unwrap();
        fs::write(output.join("replay/replay_report.json"), "{}").unwrap();
        let report = json!({
            "image_identity": {"id": "sha256:source"},
            "checkpoint_image": {"image": "sha256:saved", "tag": "tasktrace-checkpoint:1"},
            "checkpoint": {"valid": valid},
        });
        save.save(step_range, &report, &output, image)?;
        Ok(directory)
    }

    /// A saved image that a fake `docker` in `bin` removes, recording the
    /// removal in `bin/calls`.
    fn image(bin: &Path, tag: &str) -> CheckpointImage {
        let docker = bin.join("docker");
        if !docker.exists() {
            let record = format!(
                "#!/bin/sh\necho \"$@\" >> '{}'\n",
                bin.join("calls").display()
            );
            fs::write(&docker, record).unwrap();
            fs::set_permissions(&docker, fs::Permissions::from_mode(0o755)).unwrap();
        }
        CheckpointImage::new(&docker.to_string_lossy(), tag)
    }

    fn removed(bin: &Path) -> String {
        fs::read_to_string(bin.join("calls")).unwrap_or_default()
    }

    #[test]
    fn a_checkpoint_resumes_at_the_next_step_from_its_saved_image() {
        let root = tempfile::tempdir().unwrap();
        let source = root.path().join("trajectory.json");
        fs::write(&source, "{}").unwrap();
        let directory = saved(root.path(), &source, true, None).unwrap();
        let manifest = fs::read_to_string(directory.join(MANIFEST)).unwrap();
        assert!(!manifest.contains("A=1"), "{manifest}");

        let resume = |setup: io::Result<Setup>,
                      image: Option<&str>,
                      from_step: u64,
                      prepare: Option<&str>| {
            let (mut image, mut step_range) = (image.map(str::to_owned), range(from_step, 0));
            options("--checkpoint", &directory)
                .validate(|| setup, &mut image, &mut step_range, prepare, None, false)
                .map(|resumed| (resumed, image, step_range))
        };
        let (resumed, image, step_range) = resume(setup(&source, "docker"), None, 0, None).unwrap();
        assert_eq!(image.as_deref(), Some("sha256:saved"));
        assert_eq!(step_range, range(4, 0));
        let output = root.path().join("resumed");
        let mut fields = json!({"step_range": {"from_step": 4, "prefix": null}});
        resumed.report_into(&mut fields, &output).unwrap();
        assert_eq!(fields["step_range"]["prefix"]["through_step"], 3);
        assert_eq!(
            fields["step_range"]["prefix"]["source_image_identity"],
            json!({"id": "sha256:source"})
        );
        assert!(output.join("replay/prefix/replay_report.json").is_file());

        let other = root.path().join("other.json");
        fs::write(&other, "[]").unwrap();
        let changed = |change: fn(&mut Setup)| {
            setup(&source, "docker").map(|mut setup| {
                change(&mut setup);
                setup
            })
        };
        let unchanged = || setup(&source, "docker");
        for (setup, image, from_step, prepare, reason) in [
            (
                changed(|setup| setup.format = "trace".into()),
                None,
                0,
                None,
                "input format atif, not trace",
            ),
            (
                setup(&source, "enroot"),
                None,
                0,
                None,
                "--runtime docker, not enroot",
            ),
            (
                changed(|setup| setup.pacing = "recorded".into()),
                None,
                0,
                None,
                "--pacing unpaced, not recorded",
            ),
            (
                changed(|setup| setup.workdir = "/src".into()),
                None,
                0,
                None,
                "--workdir /app, not /src",
            ),
            (
                changed(|setup| setup.shell = "/bin/sh".into()),
                None,
                0,
                None,
                "--shell /bin/bash, not /bin/sh",
            ),
            (
                changed(|setup| setup.patch_roots = vec!["/repo".into()]),
                None,
                0,
                None,
                "--patch-root /tmp, not /repo",
            ),
            (
                setup(&other, "docker"),
                None,
                0,
                None,
                "different atif file",
            ),
            (
                changed(|setup| setup.environment_sha256.clear()),
                None,
                0,
                None,
                "different --env",
            ),
            (unchanged(), Some("x"), 0, None, "drop --image"),
            (unchanged(), None, 2, None, "not --from-step 2"),
            (
                unchanged(),
                None,
                0,
                Some("--prepare-command"),
                "drop --prepare-command",
            ),
        ] {
            let error = resume(setup, image, from_step, prepare).unwrap_err();
            assert!(error.contains(reason), "{error}");
        }
    }

    #[test]
    fn a_save_into_a_directory_another_save_filled_is_refused_whole() {
        let root = tempfile::tempdir().unwrap();
        let source = root.path().join("trajectory.json");
        fs::write(&source, "{}").unwrap();
        let mut step_range = range(0, 3);
        let late = options("--save-checkpoint", &root.path().join("checkpoint"))
            .validate(
                || setup(&source, "docker"),
                &mut Some("image".to_owned()),
                &mut step_range,
                None,
                None,
                false,
            )
            .unwrap();
        let directory = saved(root.path(), &source, true, None).unwrap();
        let report = json!({"checkpoint_image": {"image": "sha256:late", "tag": "t"}});
        let bin = tempfile::tempdir().unwrap();
        let error = late
            .save(
                step_range,
                &report,
                &root.path().join("save-run"),
                Some(image(bin.path(), "t:late")),
            )
            .unwrap_err();
        assert!(error.contains("unable to write checkpoint"), "{error}");
        assert_eq!(removed(bin.path()), "image rm t:late\n");
        let manifest = fs::read_to_string(directory.join(MANIFEST)).unwrap();
        assert!(manifest.contains("sha256:saved"), "{manifest}");
        // trajectory.json, checkpoint and save-run; no staging directory is left.
        assert_eq!(fs::read_dir(root.path()).unwrap().count(), 3);
    }

    #[test]
    fn a_save_neither_reuses_nor_removes_a_staging_directory_it_did_not_create() {
        let root = tempfile::tempdir().unwrap();
        let source = root.path().join("trajectory.json");
        fs::write(&source, "{}").unwrap();
        let stale = root.path().join(".checkpoint.saving-saved");
        fs::create_dir(&stale).unwrap();
        fs::write(stale.join("left-over"), "").unwrap();
        let error = saved(root.path(), &source, true, None).unwrap_err();
        assert!(error.contains("unable to write checkpoint"), "{error}");
        assert!(stale.join("left-over").is_file());
        assert!(!root.path().join("checkpoint").exists());
    }

    #[test]
    fn the_saved_image_is_named_after_the_checkpoint_directory() {
        for (directory, label) in [
            ("/tmp/django-before-12", Some("django-before-12")),
            ("/tmp/Run 3: step 5", Some("Run-3--step-5")),
            ("/tmp/.hidden", Some("hidden")),
            ("/tmp/...", Some("checkpoint")),
        ] {
            assert_eq!(
                options("--save-checkpoint", Path::new(directory))
                    .image_label()
                    .as_deref(),
                label
            );
        }
        assert_eq!(CheckpointArgs::default().image_label(), None);
    }

    #[test]
    fn a_checkpoint_records_what_its_files_do_not_reflect() {
        let root = tempfile::tempdir().unwrap();
        let source = root.path().join("trajectory.json");
        fs::write(&source, "{}").unwrap();
        let directory = root.path().join("checkpoint");
        let mut step_range = range(0, 3);
        let save = options("--save-checkpoint", &directory)
            .validate(
                || setup(&source, "docker"),
                &mut Some("image".to_owned()),
                &mut step_range,
                None,
                Some("make check"),
                false,
            )
            .unwrap();
        let output = root.path().join("save-run");
        fs::create_dir_all(output.join("replay")).unwrap();
        let replay = json!({"summary": {"sessions_terminated_at_end": ["7"]}});
        fs::write(output.join("replay/replay_report.json"), replay.to_string()).unwrap();
        let left_running = json!([
            {"pid": 9, "cmdline": "npm run dev", "comm": "node"},
            {"pid": 10, "cmdline": "", "comm": "sleep"},
        ]);
        let report = json!({
            "image": "task:1",
            "checkpoint_image": {
                "image": "sha256:saved",
                "tag": "t",
                "left_running": left_running,
                "unsaved_volumes": ["/app"],
            },
            "checkpoint": {"valid": true},
        });
        save.save(step_range, &report, &output, None).unwrap();

        let resumed = options("--checkpoint", &directory)
            .validate(
                || setup(&source, "docker"),
                &mut None,
                &mut StepRange::default(),
                None,
                None,
                false,
            )
            .unwrap();
        let mut fields = json!({});
        resumed
            .report_into(&mut fields, &root.path().join("resumed"))
            .unwrap();
        let prefix = &fields["step_range"]["prefix"];
        assert_eq!(
            prefix["left_running"],
            json!(["npm run dev", "sleep", "background session 7"])
        );
        assert_eq!(prefix["unsaved_volumes"], json!(["/app"]));
        assert_eq!(prefix["verification_command"], "make check");
        assert_eq!(resumed.source_image(), Some("task:1"));
    }

    #[test]
    fn an_invalid_checkpoint_is_refused() {
        let root = tempfile::tempdir().unwrap();
        let source = root.path().join("trajectory.json");
        fs::write(&source, "{}").unwrap();
        let directory = saved(root.path(), &source, false, None).unwrap();
        let error = options("--checkpoint", &directory)
            .validate(
                || setup(&source, "docker"),
                &mut None,
                &mut StepRange::default(),
                None,
                None,
                false,
            )
            .unwrap_err();
        assert!(error.contains("is invalid"), "{error}");
    }

    #[test]
    fn a_save_keeps_its_image_only_for_a_valid_checkpoint() {
        let bin = tempfile::tempdir().unwrap();
        for (valid, tag) in [(true, "t:valid"), (false, "t:invalid")] {
            let root = tempfile::tempdir().unwrap();
            let source = root.path().join("trajectory.json");
            fs::write(&source, "{}").unwrap();
            saved(root.path(), &source, valid, Some(image(bin.path(), tag))).unwrap();
        }
        assert_eq!(removed(bin.path()), "image rm t:invalid\n");
    }

    #[test]
    fn saving_needs_docker_one_replay_from_step_1_and_a_new_directory() {
        let root = tempfile::tempdir().unwrap();
        let source = root.path().join("trajectory.json");
        fs::write(&source, "{}").unwrap();
        let directory = root.path().join("checkpoint");
        let save = |runtime: &str, mut step_range: StepRange, allowlist: bool| {
            options("--save-checkpoint", &directory).validate(
                || setup(&source, runtime),
                &mut Some("image".to_owned()),
                &mut step_range,
                None,
                None,
                allowlist,
            )
        };
        save("docker", range(0, 3), false).unwrap();
        for (runtime, step_range, allowlist, reason) in [
            ("enroot", range(0, 3), false, "needs --runtime docker"),
            ("docker", range(0, 0), false, "needs --through-step"),
            ("docker", range(2, 3), false, "drop --from-step"),
            ("docker", range(0, 3), true, "allowlist"),
        ] {
            let error = save(runtime, step_range, allowlist).unwrap_err();
            assert!(error.contains(reason), "{error}");
        }
        fs::create_dir(&directory).unwrap();
        fs::write(directory.join(MANIFEST), "{}").unwrap();
        let error = save("docker", range(0, 3), false).unwrap_err();
        assert!(error.contains("new or empty"), "{error}");
    }
}
