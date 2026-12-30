// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pacing mode names shared by the replayers, the profilers and run manifests.

/// Replay the recorded work back to back, without the recorded gaps.
pub const UNPACED: &str = "unpaced";

/// A note naming the current mode when `value` is a former name, else empty.
pub fn former_name_note(value: &str) -> String {
    if value == "as-fast-as-possible" {
        format!("; {value} is now {UNPACED}")
    } else {
        String::new()
    }
}
