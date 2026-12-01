import type { AnalysisJobSummary, AnalystAnswer, JobTimeline, MatchReport, OverlayFramesResponse } from '../types/matchReport';
export const API_BASE = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');
async function request(path: string, init?: RequestInit): Promise<Response> {
  let response: Response;
  try { response = await fetch(`${API_BASE}${path}`, { ...init, signal: AbortSignal.timeout(20000) }); }
  catch { throw new Error('Không kết nối được API. Hãy kiểm tra địa chỉ Backend/CORS hoặc nạp báo cáo cục bộ.'); }
  if (!response.ok) throw new Error(`Yêu cầu API thất bại (${response.status}).`);
  return response;
}
const jobPath = (id: string) => `/api/jobs/${encodeURIComponent(id)}`;
export async function listJobs(): Promise<AnalysisJobSummary[]> { return (await request('/api/jobs')).json(); }
export async function getJob(id: string): Promise<AnalysisJobSummary> { return (await request(jobPath(id))).json(); }
export async function getJobReport(id: string): Promise<MatchReport> { return parseMatchReport(await (await request(`${jobPath(id)}/report`)).json()); }
export async function getJobMarkdown(id: string, lang: 'vi' | 'en'): Promise<string> { return (await request(`${jobPath(id)}/markdown?language=${lang}`)).text(); }
export async function askJobAnalyst(id: string, question: string, lang: 'vi' | 'en'): Promise<AnalystAnswer> {
  return (await request(`${jobPath(id)}/ask`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question, language: lang }) })).json();
}
export const getRadarVideoUrl = (id: string) => `${API_BASE}${jobPath(id)}/radar-video`;
export const getSourceVideoUrl = (id: string) => `${API_BASE}${jobPath(id)}/source-video`;
export async function getHealth(): Promise<{ status: string }> { return (await request('/api/health')).json(); }
export async function getJobTimeline(id: string): Promise<JobTimeline> { return (await request(`${jobPath(id)}/timeline`)).json(); }
export async function getJobOverlayFrames(id: string): Promise<OverlayFramesResponse> { return (await request(`${jobPath(id)}/overlay-frames`)).json(); }
export async function deleteJob(id: string): Promise<{ deleted: boolean; job_id: string }> {
  return (await request(jobPath(id), { method: 'DELETE' })).json();
}
export async function uploadVideoJob(file: File): Promise<AnalysisJobSummary> {
  const body = new FormData();
  body.append('file', file);
  let response: Response;
  try {
    response = await fetch(`${API_BASE}/api/jobs/upload`, { method: 'POST', body, signal: AbortSignal.timeout(60000) });
  } catch {
    throw new Error('Không kết nối được API. Hãy kiểm tra địa chỉ Backend/CORS hoặc nạp báo cáo cục bộ.');
  }
  if (!response.ok) throw new Error(`Tải lên thất bại (${response.status}).`);
  return response.json();
}

// Validate the complete canonical shape without coercing nulls into invented zeros.
export function parseMatchReport(value: unknown): MatchReport {
  const fail = (path: string): never => { throw new Error(`Invalid match report at ${path}.`); };
  const object = (v: unknown, p: string): Record<string, unknown> => v && typeof v === 'object' && !Array.isArray(v) ? v as Record<string, unknown> : fail(p);
  const num = (v: unknown, p: string, nullable = false) => { if (!(nullable && v === null) && !(typeof v === 'number' && Number.isFinite(v))) fail(p); };
  const str = (v: unknown, p: string) => { if (typeof v !== 'string') fail(p); };
  const array = (v: unknown, p: string): unknown[] => Array.isArray(v) ? v : fail(p);
  const numbers = (o: Record<string, unknown>, keys: string[], p: string, nullable = false) => keys.forEach(k => num(o[k], `${p}.${k}`, nullable));
  const pair = (v: unknown, p: string) => { if (v !== null) { const a = array(v,p); if (a.length !== 2) fail(p); a.forEach(n=>num(n,p)); } };
  const r = object(value, 'root'); if (r.schema_version !== 1) fail('schema_version'); str(r.source_jsonl, 'source_jsonl');
  const dims = object(r.pitch_dimensions_m, 'pitch_dimensions_m'); numbers(dims,['length','width'],'pitch_dimensions_m'); if (Number(dims.length)<=0 || Number(dims.width)<=0) fail('pitch_dimensions_m');
  const meta = object(r.summary_meta, 'summary_meta'); numbers(meta,['frame_count'],'summary_meta'); numbers(meta,['start_time_s','end_time_s'],'summary_meta',true);
  Object.values(object(meta.calibration_status_counts,'calibration_status_counts')).forEach(v=>num(v,'calibration_status_counts')); object(meta.run_summary,'run_summary');
  Object.entries(object(r.players,'players')).forEach(([id, raw])=>{
    const p = object(raw,`players.${id}`); num(p.track_id,'track_id'); if (!['player','goalkeeper'].includes(String(p.role))) fail('role'); array(p.team_ids_seen,'team_ids_seen').forEach(v=>num(v,'team_ids_seen'));
    const a = object(p.analytics,'analytics'); numbers(a,['valid_samples','outlier_samples','missing_samples','invalid_samples','estimated_samples','observed_duration_s','sprint_count'],'analytics');
    numbers(a,['total_distance_m','mean_speed_mps','max_speed_mps','sprint_distance_m'],'analytics',true); str(a.scope_note,'scope_note'); str(a.pitch_assumption_note,'pitch_assumption_note'); pair(a.avg_position_m,'avg_position_m');
    if (a.heatmap_grid !== null) { const rows=array(a.heatmap_grid,'heatmap_grid'); if(rows.length!==8) fail('heatmap_grid rows'); rows.forEach(row=>{const cells=array(row,'heatmap_grid row'); if(cells.length!==12)fail('heatmap_grid columns'); cells.forEach(v=>{num(v,'heatmap'); if(Number(v)<0)fail('heatmap');});}); }
  });
  Object.values(object(r.teams,'teams')).forEach(raw=>{const t=object(raw,'team'); numbers(t,['total_frames','valid_frames'],'team'); numbers(t,['valid_frame_rate_pct','mean_width_m','median_width_m','mean_length_m','median_length_m','mean_compactness_m','median_compactness_m','mean_convex_hull_area_m2','median_convex_hull_area_m2'],'team',true); str(t.visibility_note,'visibility_note');});
  const s=object(r.tactical_spatial,'tactical_spatial'); const v=object(s.voronoi,'voronoi'); numbers(v,['valid_frames'],'voronoi'); numbers(v,['team0_mean_share','team1_mean_share'],'voronoi',true);
  Object.values(object(s.team_lines,'team_lines')).forEach(raw=>{const l=object(raw,'lines'); numbers(l,['valid_frames','reference_attack_direction'],'lines'); numbers(l,['median_defensive_line_x_m','median_midfield_x_m','median_attacking_line_x_m','median_block_depth_m'],'lines',true);});
  const p=object(r.possession,'possession'); numbers(p,['total_frames','controlled_frames','team0_frames','team1_frames','contested_frames','free_ball_frames','unknown_frames'],'possession'); numbers(p,['team0_share_of_controlled_pct','team1_share_of_controlled_pct','known_ball_rate_pct'],'possession',true); str(p.scope_note,'possession.scope_note');
  array(r.events,'events').forEach(raw=>{const e=object(raw,'event'); if(!['PASS','TURNOVER'].includes(String(e.event_type)))fail('event_type'); numbers(e,['start_frame','end_frame','start_time_s','end_time_s','from_track_id','to_track_id','from_team_id','to_team_id','confidence'],'event'); numbers(e,['team_id','distance_m'],'event',true); str(e.scope_note,'event scope'); str(e.confidence_note,'confidence_note'); if(e.release_position_m!==undefined)pair(e.release_position_m,'release_position_m'); if(e.reception_position_m!==undefined)pair(e.reception_position_m,'reception_position_m');});
  Object.values(object(r.passing_networks,'passing_networks')).forEach(raw=>{
    const n=object(raw,'network'); numbers(n,['team_id','total_passes'],'network');
    Object.values(object(n.nodes,'nodes')).forEach(rawNode=>{const node=object(rawNode,'network node');numbers(node,['passes_made','passes_received'],'network node');});
    array(n.edges,'edges').forEach(rawEdge=>{const edge=object(rawEdge,'network edge');numbers(edge,['from_track_id','to_track_id','count'],'network edge');num(edge.mean_distance_m,'mean_distance_m',true);});
    str(n.scope_note,'network.scope_note');
  });
  array(r.honesty_notes,'honesty_notes').forEach(n=>str(n,'honesty_note'));
  return value as MatchReport;
}
