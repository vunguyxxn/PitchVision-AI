export type Nullable = number | null;
export type XY = [number, number];
export type Json = null | boolean | number | string | Json[] | { [key: string]: Json };
export interface PlayerAnalytics {
  valid_samples: number; outlier_samples: number; missing_samples: number; invalid_samples: number;
  estimated_samples: number; observed_duration_s: number; total_distance_m: Nullable;
  mean_speed_mps: Nullable; max_speed_mps: Nullable; pitch_assumption_note: string;
  sprint_count: number; sprint_distance_m: Nullable; avg_position_m: XY | null;
  heatmap_grid: number[][] | null; scope_note: string;
}
export interface PlayerEntry { track_id: number; role: 'player' | 'goalkeeper'; team_ids_seen: number[]; analytics: PlayerAnalytics; original_role_counts?: Record<string, number> }
export interface TeamShapeAggregate {
  total_frames: number; valid_frames: number; valid_frame_rate_pct: Nullable; visibility_note: string;
  mean_width_m: Nullable; median_width_m: Nullable; mean_length_m: Nullable; median_length_m: Nullable;
  mean_compactness_m: Nullable; median_compactness_m: Nullable; mean_convex_hull_area_m2: Nullable; median_convex_hull_area_m2: Nullable;
}
export interface TeamLinesSummary {
  valid_frames: number; reference_attack_direction: number; median_defensive_line_x_m: Nullable;
  median_midfield_x_m: Nullable; median_attacking_line_x_m: Nullable; median_block_depth_m: Nullable;
}
export interface VoronoiSummary { valid_frames: number; team0_mean_share: Nullable; team1_mean_share: Nullable }
export interface PossessionSummary {
  total_frames: number; controlled_frames: number; team0_frames: number; team1_frames: number;
  contested_frames: number; free_ball_frames: number; unknown_frames: number;
  team0_share_of_controlled_pct: Nullable; team1_share_of_controlled_pct: Nullable;
  known_ball_rate_pct: Nullable; scope_note: string;
}
export interface BallEvent {
  event_type: 'PASS' | 'TURNOVER'; start_frame: number; end_frame: number; start_time_s: number; end_time_s: number;
  from_track_id: number; to_track_id: number; from_team_id: number; to_team_id: number; team_id: number | null;
  distance_m: Nullable; confidence: number; release_position_m?: XY | null; reception_position_m?: XY | null;
  scope_note: string; confidence_note: string;
}
export interface PassingNetwork {
  team_id: number; total_passes: number; nodes: Record<string, { passes_made: number; passes_received: number }>;
  edges: { from_track_id: number; to_track_id: number; count: number; mean_distance_m: Nullable }[]; scope_note: string;
}
export interface RoleSegment { analysis_track_id: number; source_track_id: number; role: string; start_frame: number; end_frame: number; sample_count: number }
export interface MatchReport {
  schema_version: number; source_jsonl: string; pitch_dimensions_m: { length: number; width: number };
  summary_meta: {
    frame_count: number; start_time_s: Nullable; end_time_s: Nullable; calibration_status_counts: Record<string, number>;
    run_summary: Record<string, Json>; source_jsonl_original?: string;
    track_role_mapping?: { role_change_count: number; segments: RoleSegment[]; note: string };
    role_flicker_tracks_count?: number; role_resolution?: Record<string, { resolved_role: string; original_role_counts: Record<string, number> }>;
  };
  players: Record<string, PlayerEntry>; teams: Record<string, TeamShapeAggregate>;
  tactical_spatial: { team_lines: Record<string, TeamLinesSummary>; voronoi: VoronoiSummary };
  possession: PossessionSummary; events: BallEvent[]; passing_networks: Record<string, PassingNetwork>; honesty_notes: string[];
}
export interface AnalysisJobSummary {
  job_id: string; status: 'QUEUED' | 'RUNNING' | 'COMPLETED' | 'FAILED'; video_path: string; output_dir: string;
  progress_pct: number; current_stage: string; frames_processed: number; frames_total: Nullable;
  created_at: string; updated_at: string; error_message: string | null;
  frames_jsonl_path: string | null; run_summary_path: string | null; report_json_path: string | null; radar_video_path: string | null;
  config: Record<string, Json>;
}
export interface EvidenceClaim { category: string; statement: string; metrics: Record<string, Json>; timestamps_s: number[]; confidence: 'HIGH' | 'MEDIUM' | 'LOW'; limitations: string[] }
export interface AnalystAnswer { supported: boolean; answer: string; claims: EvidenceClaim[]; refusal_reason: string | null }
export interface TimelineBucket { index: number; t_start_s: number; t_end_s: number; player_ratio: number; ball_ratio: number; cal_ok_ratio: number }
export interface JobTimeline { job_id: string; total_frames: number; duration_s: number; buckets: TimelineBucket[] }
export type OverlayPlayerTuple = [number, number, number, number, number | null, number | null];
export type OverlayBallTuple = [number, number, number | null, number | null];
export interface OverlayFrame { t: number; p: OverlayPlayerTuple[]; b: OverlayBallTuple | null }
export interface OverlayFramesResponse { job_id: string; width: number; height: number; fps: number; frames: OverlayFrame[] }
