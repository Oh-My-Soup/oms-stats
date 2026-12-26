//! Trace waterfall builder computing validated span trees, parallel tool lanes, and `O(N log N)`
//! critical-path bottleneck chains for `/trace` and the embedded dashboard.

mod render_ascii;
mod types;

use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet, BinaryHeap},
};

use oms_contracts::SessionId;
pub(crate) use render_ascii::write_waterfall_ascii_escaped_bounded;
pub use render_ascii::{AsciiWaterfallOptions, render_waterfall_ascii};
pub use types::{
    CriticalPath, MAX_SPAN_DETAIL_BYTES, MAX_SPAN_LABEL_BYTES, MAX_TRACE_DEPTH, MAX_TRACE_MARKERS,
    MAX_TRACE_SPANS, MAX_TRACE_TRACKS, TraceMarker, TraceMarkerInput, TraceMarkerKind, TraceSpan,
    TraceSpanInput, TraceSpanKind, TraceSummary, TraceToolStat, TraceTrack, TraceTrackInput,
    TraceWaterfall,
};

use crate::{
    error::StatsError,
    ids::{ProjectKey, SpanId, TrackId},
    redact::redact_and_cap,
    store::BASIS_POINTS_DENOM,
};

impl TraceWaterfall {
    /// Render this waterfall as a compact terminal/ASCII diagram for `/trace`.
    pub fn render_ascii(&self, options: &AsciiWaterfallOptions) -> String {
        render_waterfall_ascii(self, options)
    }
}

/// Incremental builder that validates tracks, spans, and markers fail-closed (`CS-34`, `CS-37`)
/// and produces a [`TraceWaterfall`] with packed parallel lanes and exact critical-path analysis.
#[derive(Debug, Clone)]
pub struct TraceWaterfallBuilder {
    session_id: SessionId,
    title: Option<String>,
    project: Option<ProjectKey>,
    tracks: Vec<TraceTrackInput>,
    spans: Vec<TraceSpanInput>,
    markers: Vec<TraceMarkerInput>,
}

impl TraceWaterfallBuilder {
    /// Start building a [`TraceWaterfall`] for `session_id`.
    pub const fn new(session_id: SessionId) -> Self {
        Self {
            session_id,
            title: None,
            project: None,
            tracks: Vec::new(),
            spans: Vec::new(),
            markers: Vec::new(),
        }
    }

    /// Attach an optional session title (automatically secret-redacted and capped).
    pub fn with_title(mut self, title: impl AsRef<str>) -> Self {
        let cleaned = redact_and_cap(title.as_ref().trim(), MAX_SPAN_LABEL_BYTES);
        if !cleaned.is_empty() {
            self.title = Some(cleaned);
        }
        self
    }

    /// Attach an optional project key.
    pub fn with_project(mut self, project: ProjectKey) -> Self {
        self.project = Some(project);
        self
    }

    /// Add one track (main session or subagent lane), enforcing [`MAX_TRACE_TRACKS`].
    pub fn add_track(&mut self, track: TraceTrackInput) -> Result<&mut Self, StatsError> {
        if self.tracks.len() >= MAX_TRACE_TRACKS {
            return Err(StatsError::LimitExceeded {
                resource: "trace_tracks",
                observed: u64::try_from(self.tracks.len().saturating_add(1)).unwrap_or(u64::MAX),
                max: u64::try_from(MAX_TRACE_TRACKS).unwrap_or(u64::MAX),
            });
        }
        self.tracks.push(track);
        Ok(self)
    }

    /// Add one span, enforcing [`MAX_TRACE_SPANS`] and timing bounds.
    pub fn add_span(&mut self, span: TraceSpanInput) -> Result<&mut Self, StatsError> {
        if self.spans.len() >= MAX_TRACE_SPANS {
            return Err(StatsError::LimitExceeded {
                resource: "trace_spans",
                observed: u64::try_from(self.spans.len().saturating_add(1)).unwrap_or(u64::MAX),
                max: u64::try_from(MAX_TRACE_SPANS).unwrap_or(u64::MAX),
            });
        }
        if span.end_unix_ms < span.start_unix_ms {
            return Err(StatsError::invalid_trace(format!(
                "span `{}` end_unix_ms ({}) precedes start_unix_ms ({})",
                span.id, span.end_unix_ms, span.start_unix_ms
            )));
        }
        let duration_ms = span.end_unix_ms - span.start_unix_ms;
        if let Some(ttft) = span.ttft_ms {
            if ttft > duration_ms {
                return Err(StatsError::invalid_trace(format!(
                    "span `{}` ttft_ms ({ttft}) exceeds duration_ms ({duration_ms})",
                    span.id
                )));
            }
        }
        self.spans.push(span);
        Ok(self)
    }

    /// Add one point marker, enforcing [`MAX_TRACE_MARKERS`].
    pub fn add_marker(&mut self, marker: TraceMarkerInput) -> Result<&mut Self, StatsError> {
        if self.markers.len() >= MAX_TRACE_MARKERS {
            return Err(StatsError::LimitExceeded {
                resource: "trace_markers",
                observed: u64::try_from(self.markers.len().saturating_add(1)).unwrap_or(u64::MAX),
                max: u64::try_from(MAX_TRACE_MARKERS).unwrap_or(u64::MAX),
            });
        }
        self.markers.push(marker);
        Ok(self)
    }

    /// Validate the complete graph and build the resolved [`TraceWaterfall`].
    pub fn build(self) -> Result<TraceWaterfall, StatsError> {
        // 1. Validate unique tracks and parent references (cycle-free and depth-bounded).
        let mut track_map: BTreeMap<TrackId, TraceTrackInput> = BTreeMap::new();
        for track in self.tracks {
            if track_map.contains_key(&track.id) {
                return Err(StatsError::invalid_trace(format!(
                    "duplicate track_id `{}`",
                    track.id
                )));
            }
            track_map.insert(track.id.clone(), track);
        }

        let track_depths = compute_track_depths(&track_map)?;

        // 2. Validate unique spans, track links, parent span links, cycles, and depths.
        let mut span_parents: BTreeMap<SpanId, Option<SpanId>> = BTreeMap::new();
        let mut parent_has_children: BTreeSet<SpanId> = BTreeSet::new();

        for span in &self.spans {
            if span_parents.contains_key(&span.id) {
                return Err(StatsError::invalid_trace(format!(
                    "duplicate span_id `{}`",
                    span.id
                )));
            }
            if !track_map.contains_key(&span.track_id) {
                return Err(StatsError::invalid_trace(format!(
                    "span `{}` references unknown track_id `{}`",
                    span.id, span.track_id
                )));
            }
            if let Some(child_track) = &span.child_track_id {
                if !track_map.contains_key(child_track) {
                    return Err(StatsError::invalid_trace(format!(
                        "span `{}` references unknown child_track_id `{child_track}`",
                        span.id
                    )));
                }
            }
            if span.end_unix_ms < span.start_unix_ms {
                return Err(StatsError::invalid_trace(format!(
                    "span `{}` end_unix_ms precedes start_unix_ms",
                    span.id
                )));
            }
            span_parents.insert(span.id.clone(), span.parent_id.clone());
            if let Some(parent) = &span.parent_id {
                parent_has_children.insert(parent.clone());
            }
        }

        for (span_id, parent_opt) in &span_parents {
            if let Some(parent_id) = parent_opt {
                if !span_parents.contains_key(parent_id) {
                    return Err(StatsError::invalid_trace(format!(
                        "span `{span_id}` references unknown parent_id `{parent_id}`"
                    )));
                }
            }
        }
        let span_depths = compute_span_depths(&span_parents)?;

        // 3. Validate markers reference known tracks.
        for marker in &self.markers {
            if !track_map.contains_key(&marker.track_id) {
                return Err(StatsError::invalid_trace(format!(
                    "marker references unknown track_id `{}`",
                    marker.track_id
                )));
            }
        }

        // 4. Compute global trace bounds `[started_at_unix_ms, ended_at_unix_ms]`.
        let mut started_opt: Option<u64> = None;
        let mut ended_opt: Option<u64> = None;
        for span in &self.spans {
            started_opt =
                Some(started_opt.map_or(span.start_unix_ms, |cur| cur.min(span.start_unix_ms)));
            ended_opt = Some(ended_opt.map_or(span.end_unix_ms, |cur| cur.max(span.end_unix_ms)));
        }
        for marker in &self.markers {
            started_opt =
                Some(started_opt.map_or(marker.time_unix_ms, |cur| cur.min(marker.time_unix_ms)));
            ended_opt =
                Some(ended_opt.map_or(marker.time_unix_ms, |cur| cur.max(marker.time_unix_ms)));
        }
        let started_at_unix_ms = started_opt.unwrap_or(0);
        let ended_at_unix_ms = ended_opt.unwrap_or(started_at_unix_ms);
        let wall_ms = ended_at_unix_ms.saturating_sub(started_at_unix_ms);

        // 5. Compute critical path over leaf execution spans (non-container spans).
        let critical_path = compute_critical_path(&self.spans, &parent_has_children, wall_ms);
        let critical_set: BTreeSet<SpanId> = critical_path.span_ids.iter().cloned().collect();

        // 6. Build resolved spans per track with parallel lane packing.
        let mut spans_by_track: BTreeMap<TrackId, Vec<TraceSpan>> = BTreeMap::new();
        let mut intervals: Vec<(u64, u64)> = Vec::with_capacity(self.spans.len());
        let mut model_ms = 0_u64;
        let mut tool_ms = 0_u64;
        let mut subagent_ms = 0_u64;
        let mut turn_count = 0_u64;
        let mut model_call_count = 0_u64;
        let mut tool_call_count = 0_u64;
        let mut error_count = 0_u64;
        let mut total_tokens = 0_u128;
        let mut total_cost_micro_usd = 0_u128;
        let mut tool_stats_map: BTreeMap<String, TraceToolStat> = BTreeMap::new();

        for input in self.spans {
            let duration_ms = input.end_unix_ms.saturating_sub(input.start_unix_ms);
            intervals.push((input.start_unix_ms, input.end_unix_ms));

            match input.kind {
                TraceSpanKind::Turn => turn_count = turn_count.saturating_add(1),
                TraceSpanKind::Model => {
                    model_call_count = model_call_count.saturating_add(1);
                    model_ms = model_ms.saturating_add(duration_ms);
                }
                TraceSpanKind::Tool => {
                    tool_call_count = tool_call_count.saturating_add(1);
                    tool_ms = tool_ms.saturating_add(duration_ms);
                    let stat_key = input
                        .tool_name
                        .as_ref()
                        .map_or_else(|| input.label.clone(), |name| name.as_str().to_owned());
                    let entry =
                        tool_stats_map
                            .entry(stat_key.clone())
                            .or_insert_with(|| TraceToolStat {
                                tool_name: redact_and_cap(&stat_key, MAX_SPAN_LABEL_BYTES),
                                calls: 0,
                                errors: 0,
                                total_ms: 0,
                                max_ms: 0,
                            });
                    entry.calls = entry.calls.saturating_add(1);
                    if input.is_error {
                        entry.errors = entry.errors.saturating_add(1);
                    }
                    entry.total_ms = entry.total_ms.saturating_add(duration_ms);
                    entry.max_ms = entry.max_ms.max(duration_ms);
                }
                TraceSpanKind::Subagent => {
                    subagent_ms = subagent_ms.saturating_add(duration_ms);
                }
                TraceSpanKind::Background | TraceSpanKind::Compaction => {}
            }
            if input.is_error {
                error_count = error_count.saturating_add(1);
            }
            if let Some(tokens) = input.tokens {
                total_tokens = total_tokens.saturating_add(u128::from(tokens));
            }
            if let Some(cost) = input.cost_micro_usd {
                total_cost_micro_usd = total_cost_micro_usd.saturating_add(cost);
            }

            let depth = span_depths.get(&input.id).copied().unwrap_or(0);
            let on_critical_path = critical_set.contains(&input.id);
            let resolved = TraceSpan {
                id: input.id,
                parent_id: input.parent_id,
                track_id: input.track_id.clone(),
                kind: input.kind,
                label: redact_and_cap(&input.label, MAX_SPAN_LABEL_BYTES),
                detail: input
                    .detail
                    .as_deref()
                    .map(|det| redact_and_cap(det, MAX_SPAN_DETAIL_BYTES)),
                start_unix_ms: input.start_unix_ms,
                end_unix_ms: input.end_unix_ms,
                duration_ms,
                ttft_ms: input.ttft_ms,
                tokens: input.tokens,
                cost_micro_usd: input.cost_micro_usd,
                tool_name: input.tool_name,
                is_error: input.is_error,
                unterminated: input.unterminated,
                child_track_id: input.child_track_id,
                depth,
                lane: 0,
                on_critical_path,
            };
            spans_by_track
                .entry(input.track_id)
                .or_default()
                .push(resolved);
        }

        let mut markers_by_track: BTreeMap<TrackId, Vec<TraceMarker>> = BTreeMap::new();
        for marker in self.markers {
            markers_by_track
                .entry(marker.track_id)
                .or_default()
                .push(TraceMarker {
                    time_unix_ms: marker.time_unix_ms,
                    kind: marker.kind,
                    label: redact_and_cap(&marker.label, MAX_SPAN_LABEL_BYTES),
                });
        }
        for markers in markers_by_track.values_mut() {
            markers.sort_by_key(|item| item.time_unix_ms);
        }

        // 7. Order tracks in DFS order (root tracks first, ordered by earliest activity).
        let ordered_track_ids = order_tracks_dfs(&track_map, &spans_by_track);
        let mut tracks = Vec::with_capacity(ordered_track_ids.len());
        let mut subagent_track_count = 0_u64;

        for track_id in ordered_track_ids {
            let Some(input_track) = track_map.get(&track_id) else {
                continue;
            };
            let depth = track_depths.get(&track_id).copied().unwrap_or(0);
            if depth > 0 {
                subagent_track_count = subagent_track_count.saturating_add(1);
            }
            let mut track_spans = spans_by_track.remove(&track_id).unwrap_or_default();
            let lane_count = assign_parallel_lanes(&mut track_spans);
            let track_markers = markers_by_track.remove(&track_id).unwrap_or_default();

            tracks.push(TraceTrack {
                id: input_track.id.clone(),
                parent_track_id: input_track.parent_track_id.clone(),
                depth,
                label: redact_and_cap(&input_track.label, MAX_SPAN_LABEL_BYTES),
                agent_name: input_track
                    .agent_name
                    .as_deref()
                    .map(|name| redact_and_cap(name, MAX_SPAN_LABEL_BYTES)),
                model: input_track
                    .model
                    .as_deref()
                    .map(|mdl| redact_and_cap(mdl, MAX_SPAN_LABEL_BYTES)),
                lane_count,
                spans: track_spans,
                markers: track_markers,
            });
        }

        let active_ms = union_interval_length(&mut intervals).min(wall_ms);
        let idle_ms = wall_ms.saturating_sub(active_ms);
        let mut tool_stats: Vec<TraceToolStat> = tool_stats_map.into_values().collect();
        tool_stats.sort_by(|left, right| {
            right
                .total_ms
                .cmp(&left.total_ms)
                .then_with(|| right.calls.cmp(&left.calls))
                .then_with(|| left.tool_name.cmp(&right.tool_name))
        });

        Ok(TraceWaterfall {
            session_id: self.session_id,
            title: self.title,
            project: self.project,
            started_at_unix_ms,
            ended_at_unix_ms,
            tracks,
            critical_path,
            summary: TraceSummary {
                wall_ms,
                active_ms,
                idle_ms,
                model_ms,
                tool_ms,
                subagent_ms,
                turn_count,
                model_call_count,
                tool_call_count,
                error_count,
                subagent_track_count,
                total_tokens,
                total_cost_micro_usd,
                tool_stats,
            },
        })
    }
}

fn compute_track_depths(
    track_map: &BTreeMap<TrackId, TraceTrackInput>,
) -> Result<BTreeMap<TrackId, usize>, StatsError> {
    let mut depths = BTreeMap::new();
    for track_id in track_map.keys() {
        let mut depth = 0_usize;
        let mut cursor = track_id;
        let mut visited = BTreeSet::new();
        visited.insert(cursor.clone());

        while let Some(parent_id) = track_map
            .get(cursor)
            .and_then(|track| track.parent_track_id.as_ref())
        {
            if !track_map.contains_key(parent_id) {
                return Err(StatsError::invalid_trace(format!(
                    "track `{cursor}` references unknown parent_track_id `{parent_id}`"
                )));
            }
            if !visited.insert(parent_id.clone()) {
                return Err(StatsError::invalid_trace(format!(
                    "cycle detected in track hierarchy involving `{parent_id}`"
                )));
            }
            depth = depth.saturating_add(1);
            if depth > MAX_TRACE_DEPTH {
                return Err(StatsError::LimitExceeded {
                    resource: "trace_track_depth",
                    observed: u64::try_from(depth).unwrap_or(u64::MAX),
                    max: u64::try_from(MAX_TRACE_DEPTH).unwrap_or(u64::MAX),
                });
            }
            cursor = parent_id;
        }
        depths.insert(track_id.clone(), depth);
    }
    Ok(depths)
}

fn compute_span_depths(
    span_parents: &BTreeMap<SpanId, Option<SpanId>>,
) -> Result<BTreeMap<SpanId, usize>, StatsError> {
    let mut depths = BTreeMap::new();
    for span_id in span_parents.keys() {
        let mut depth = 0_usize;
        let mut cursor = span_id;
        let mut visited = BTreeSet::new();
        visited.insert(cursor.clone());

        while let Some(parent_id) = span_parents.get(cursor).and_then(Option::as_ref) {
            if !visited.insert(parent_id.clone()) {
                return Err(StatsError::invalid_trace(format!(
                    "cycle detected in span hierarchy involving `{parent_id}`"
                )));
            }
            depth = depth.saturating_add(1);
            if depth > MAX_TRACE_DEPTH {
                return Err(StatsError::LimitExceeded {
                    resource: "trace_span_depth",
                    observed: u64::try_from(depth).unwrap_or(u64::MAX),
                    max: u64::try_from(MAX_TRACE_DEPTH).unwrap_or(u64::MAX),
                });
            }
            cursor = parent_id;
        }
        depths.insert(span_id.clone(), depth);
    }
    Ok(depths)
}

/// Assign non-overlapping parallel execution lanes (`0`-based) on a single track using greedy
/// interval packing. Container `Turn` spans stay on lane `0`; overlapping non-turn spans (such as
/// concurrent tool calls) are placed onto distinct lanes so they never collide visually.
fn assign_parallel_lanes(spans: &mut [TraceSpan]) -> usize {
    spans.sort_by(|left, right| {
        left.start_unix_ms
            .cmp(&right.start_unix_ms)
            .then_with(|| left.depth.cmp(&right.depth))
            .then_with(|| right.duration_ms.cmp(&left.duration_ms))
            .then_with(|| left.id.cmp(&right.id))
    });

    let mut lane_ends: Vec<u64> = Vec::new();
    for span in spans.iter_mut() {
        if span.kind == TraceSpanKind::Turn {
            span.lane = 0;
            continue;
        }
        let mut assigned: Option<usize> = None;
        for (lane_idx, end_ms) in lane_ends.iter_mut().enumerate() {
            if *end_ms <= span.start_unix_ms {
                *end_ms = span.end_unix_ms;
                assigned = Some(lane_idx);
                break;
            }
        }
        if let Some(lane_idx) = assigned {
            span.lane = lane_idx;
        } else {
            let new_lane = lane_ends.len();
            lane_ends.push(span.end_unix_ms);
            span.lane = new_lane;
        }
    }

    if spans.is_empty() {
        0
    } else {
        lane_ends.len().max(1)
    }
}

/// Compute the optimal longest non-overlapping execution chain across leaf spans in `O(N log N)`
/// time using sweep-line dynamic programming.
fn compute_critical_path(
    spans: &[TraceSpanInput],
    parent_has_children: &BTreeSet<SpanId>,
    wall_ms: u64,
) -> CriticalPath {
    // Select leaf execution spans (any span that does not enclose child spans).
    let mut leaves: Vec<&TraceSpanInput> = spans
        .iter()
        .filter(|span| !parent_has_children.contains(&span.id))
        .collect();
    if leaves.is_empty() {
        return CriticalPath::default();
    }

    leaves.sort_by(|left, right| {
        left.start_unix_ms
            .cmp(&right.start_unix_ms)
            .then_with(|| left.end_unix_ms.cmp(&right.end_unix_ms))
            .then_with(|| left.id.cmp(&right.id))
    });

    let count = leaves.len();
    let mut dp_weight: Vec<u128> = vec![0; count];
    let mut predecessor: Vec<Option<usize>> = vec![None; count];

    // Min-heap of `(end_unix_ms, leaf_idx)` for intervals that have not yet finished before `start`.
    let mut active_heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
    let mut best_finished: Option<(u128, usize)> = None;

    for (idx, span) in leaves.iter().enumerate() {
        while let Some(&Reverse((fin_end, fin_idx))) = active_heap.peek() {
            if fin_end <= span.start_unix_ms {
                let _ = active_heap.pop();
                let candidate_weight = dp_weight.get(fin_idx).copied().unwrap_or(0);
                let improves = match best_finished {
                    None => true,
                    Some((cur_weight, _)) => candidate_weight > cur_weight,
                };
                if improves {
                    best_finished = Some((candidate_weight, fin_idx));
                }
            } else {
                break;
            }
        }

        let own_weight = u128::from(span.end_unix_ms.saturating_sub(span.start_unix_ms));
        let (prev_weight, prev_idx) = match best_finished {
            Some((weight, prev)) if weight > 0 => (weight, Some(prev)),
            _ => (0, None),
        };
        if let Some(slot) = dp_weight.get_mut(idx) {
            *slot = prev_weight.saturating_add(own_weight);
        }
        if let Some(slot) = predecessor.get_mut(idx) {
            *slot = prev_idx;
        }
        active_heap.push(Reverse((span.end_unix_ms, idx)));
    }

    let mut best_end: Option<(u128, usize)> = None;
    for (idx, &weight) in dp_weight.iter().enumerate() {
        let improves = match best_end {
            None => true,
            Some((cur_weight, _)) => weight > cur_weight,
        };
        if improves {
            best_end = Some((weight, idx));
        }
    }

    let Some((best_total_u128, mut cursor)) = best_end else {
        return CriticalPath::default();
    };

    let mut chain_rev = Vec::new();
    loop {
        if let Some(span) = leaves.get(cursor) {
            chain_rev.push(span.id.clone());
        }
        match predecessor.get(cursor).copied().flatten() {
            Some(prev_idx) => cursor = prev_idx,
            None => break,
        }
    }
    chain_rev.reverse();

    let total_active_ms = u64::try_from(best_total_u128).unwrap_or(u64::MAX);
    let share_of_wall_bps = if wall_ms == 0 {
        0
    } else {
        let scaled = best_total_u128
            .saturating_mul(u128::from(BASIS_POINTS_DENOM))
            .saturating_add(u128::from(wall_ms) / 2)
            / u128::from(wall_ms);
        u32::try_from(scaled.min(u128::from(BASIS_POINTS_DENOM))).unwrap_or(BASIS_POINTS_DENOM)
    };

    CriticalPath {
        span_ids: chain_rev,
        total_active_ms,
        share_of_wall_bps,
    }
}

fn order_tracks_dfs(
    track_map: &BTreeMap<TrackId, TraceTrackInput>,
    spans_by_track: &BTreeMap<TrackId, Vec<TraceSpan>>,
) -> Vec<TrackId> {
    let earliest_for = |id: &TrackId| -> u64 {
        spans_by_track
            .get(id)
            .and_then(|spans| spans.iter().map(|span| span.start_unix_ms).min())
            .unwrap_or(u64::MAX)
    };

    let mut children_map: BTreeMap<Option<TrackId>, Vec<TrackId>> = BTreeMap::new();
    for track in track_map.values() {
        children_map
            .entry(track.parent_track_id.clone())
            .or_default()
            .push(track.id.clone());
    }
    for siblings in children_map.values_mut() {
        siblings.sort_by(|left, right| {
            // Keep `"main"` ahead of peer root tracks when timestamps tie.
            let left_is_main = left.as_str() == "main";
            let right_is_main = right.as_str() == "main";
            right_is_main
                .cmp(&left_is_main)
                .then_with(|| earliest_for(left).cmp(&earliest_for(right)))
                .then_with(|| left.cmp(right))
        });
    }

    let mut ordered = Vec::with_capacity(track_map.len());
    let mut stack: Vec<TrackId> = children_map
        .get(&None)
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .rev()
        .collect();

    while let Some(current) = stack.pop() {
        ordered.push(current.clone());
        if let Some(kids) = children_map.get(&Some(current)) {
            for kid in kids.iter().rev() {
                stack.push(kid.clone());
            }
        }
    }
    ordered
}

fn union_interval_length(intervals: &mut [(u64, u64)]) -> u64 {
    if intervals.is_empty() {
        return 0;
    }
    intervals.sort_by_key(|&(start, end)| (start, end));
    let mut total = 0_u64;
    let mut iter = intervals.iter().copied();
    let Some((mut cur_start, mut cur_end)) = iter.next() else {
        return 0;
    };
    for (start, end) in iter {
        if start > cur_end {
            total = total.saturating_add(cur_end.saturating_sub(cur_start));
            cur_start = start;
            cur_end = end;
        } else if end > cur_end {
            cur_end = end;
        }
    }
    total.saturating_add(cur_end.saturating_sub(cur_start))
}
