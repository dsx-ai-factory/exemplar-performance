// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A range of recorded steps to replay or measure: ATIF `step_id` values or trace `action_index` values.

use serde::Serialize;
use serde_json::{json, Value};
use std::fmt;
use std::num::NonZeroU64;
use std::path::Path;

/// Inclusive bounds on the recorded step numbers a replay keeps.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct StepRange {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from_step: Option<NonZeroU64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub through_step: Option<NonZeroU64>,
}

impl StepRange {
    pub fn is_bounded(&self) -> bool {
        self.from_step.is_some() || self.through_step.is_some()
    }

    pub fn contains(&self, step: u64) -> bool {
        self.from_step.map_or(true, |from| step >= from.get())
            && self
                .through_step
                .map_or(true, |through| step <= through.get())
    }

    /// Set the bound that `option` (`--from-step` or `--through-step`) names.
    pub fn set(&mut self, option: &str, value: &str) -> Result<(), String> {
        let step = value
            .parse()
            .map_err(|_| format!("invalid value for {option}: {value:?}"))?;
        *if option == "--from-step" {
            &mut self.from_step
        } else {
            &mut self.through_step
        } = Some(step);
        Ok(())
    }

    pub fn validate(self) -> Result<Self, String> {
        match (self.from_step, self.through_step) {
            (Some(from), Some(through)) if from > through => {
                Err(format!("from step {from} is after through step {through}"))
            }
            _ => Ok(self),
        }
    }

    /// The `--from-step` and `--through-step` arguments that select this range.
    pub fn arguments(&self) -> Vec<String> {
        [
            ("--from-step", self.from_step),
            ("--through-step", self.through_step),
        ]
        .into_iter()
        .filter_map(|(option, step)| Some([option.to_owned(), step?.to_string()]))
        .flatten()
        .collect()
    }

    /// The steps replayed before measurement starts: those before the range,
    /// when it does not start at step 1 and `replays` finds work among them.
    pub fn prefix(&self, replays: impl FnOnce(StepRange) -> bool) -> Option<StepRange> {
        let through_step = NonZeroU64::new(self.from_step?.get() - 1)?;
        Some(StepRange {
            from_step: None,
            through_step: Some(through_step),
        })
        .filter(|prefix| replays(*prefix))
    }

    /// Join the prepare steps, then replay `prefix`. Exit status 1 means the
    /// replay finished with outcome differences; the pipeline judges those
    /// from the prefix report, so only a replay that could not finish fails
    /// preparation.
    pub fn prepare_command(
        prefix: Option<StepRange>,
        mut steps: Vec<String>,
        prefix_replay: impl FnOnce(StepRange) -> String,
    ) -> Option<String> {
        if let Some(prefix) = prefix {
            steps.push(format!("{{ {}; [ $? -le 1 ]; }}", prefix_replay(prefix)));
        }
        (!steps.is_empty()).then(|| steps.join(" && "))
    }

    /// Record the range, and where its prefix replay report lands, in a
    /// profile's report fields; the pipeline judges that report.
    pub fn report_into(&self, prefix: Option<StepRange>, fields: &mut Value, output_dir: &Path) {
        if self.is_bounded() {
            fields["step_range"] = json!(self);
            fields["step_range"]["prefix"] = json!(prefix.map(|prefix| json!({
                "through_step": prefix.through_step,
                "replay_report": output_dir.join("replay/prefix/replay_report.json").to_string_lossy(),
            })));
        }
    }
}

impl fmt::Display for StepRange {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let from = self.from_step.map_or(1, NonZeroU64::get);
        match self.through_step {
            Some(through) => write!(formatter, "steps {from} through {through}"),
            None => write!(formatter, "steps {from} through the end"),
        }
    }
}
