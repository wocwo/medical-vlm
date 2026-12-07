/** 与 medvlm 服务端交互的最小封装；所有请求都走同源。 */

export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
    this.name = "ApiError";
  }
}

const TOKEN_KEY = "medvlm.token";

export function storedToken(): string {
  try {
    return window.localStorage.getItem(TOKEN_KEY) ?? "";
  } catch {
    return "";
  }
}

export function storeToken(token: string): void {
  try {
    if (token) window.localStorage.setItem(TOKEN_KEY, token);
    else window.localStorage.removeItem(TOKEN_KEY);
  } catch {
    /* 隐私模式下写不进去，退化为仅当前页面有效 */
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const token = storedToken();
  const headers = new Headers(init?.headers);
  if (token && !headers.has("Authorization")) headers.set("Authorization", `Bearer ${token}`);
  const response = await fetch(path, { ...init, headers });
  const text = await response.text();
  let data: unknown = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = null;
    }
  }
  if (!response.ok) {
    const detail =
      data && typeof data === "object" && "detail" in data
        ? String((data as { detail: unknown }).detail)
        : `HTTP ${response.status}`;
    throw new ApiError(response.status, detail);
  }
  return data as T;
}

function jsonBody(body: unknown): RequestInit {
  return {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}

export interface AuthUser {
  uid: number;
  username: string;
  role: "doctor" | "patient";
  display_name: string;
  patient_no?: string;
}

export function login(username: string, password: string): Promise<{ token: string; user: AuthUser }> {
  return request("/api/auth/login", jsonBody({ username, password }));
}

export function register(payload: {
  username: string;
  password: string;
  role: "doctor" | "patient";
  display_name?: string;
  invite_code?: string;
}): Promise<{ user: AuthUser }> {
  return request("/api/auth/register", jsonBody(payload));
}

export function me(): Promise<{ user: AuthUser }> {
  return request("/api/auth/me");
}

export function logout(): Promise<{ ok: boolean }> {
  return request("/api/auth/logout", { method: "POST" });
}

export interface Health {
  status: string;
  ready: boolean;
  version: string;
  model: string;
  rag_enabled: boolean;
  knowledge_base?: {
    documents?: number;
    dimension?: number;
    embedder?: string;
    index_dir?: string;
  };
}

export interface RouteInfo {
  route: string;
  confidence: number;
  reason: string;
  safety_level: string;
  signals: string[];
}

export interface SafetyInfo {
  level: string;
  flags: string[];
  blocked: boolean;
  reasons: string[];
  redacted_text?: string;
}

export interface StructuredSymptoms {
  chief_complaint?: string;
  symptoms?: string[];
  duration?: string;
  red_flags?: string[];
  missing?: string[];
  summary?: string;
}

export interface PreconsultReply {
  reply: string;
  structured: StructuredSymptoms;
  citations: Citation[];
  red_flags: string[];
  disclaimer: string;
  route: RouteInfo;
  safety: SafetyInfo;
}

export interface Citation {
  label: string;
  id: string;
  title: string;
  source: string;
  score: number;
  excerpt: string;
  page?: number | null;
  section?: string;
  version?: string;
}

export interface AssistantReply {
  answer: string;
  citations: Citation[];
  disclaimer: string;
  route: RouteInfo;
  safety: SafetyInfo;
  blocked?: boolean;
}

export interface Roi {
  roi: string;
  mean_hu: number;
  p95_hu: number;
  max_hu: number;
  high_area_mm2: number;
}

export interface ImagingTool {
  name: string;
  ok: boolean;
  source?: string;
  action?: string;
  reasons?: string[];
  metrics?: Record<string, number>;
  grid?: number;
  rois?: Roi[];
  grounded?: { high_density: boolean; max_hu: number };
}

export interface ImagingReply {
  route: RouteInfo;
  tool: ImagingTool;
}

export interface Check {
  name: string;
  status: string;
  severity: string;
  details: string[];
}

export interface Verification {
  passed: boolean;
  reason: string;
  checks: Check[];
}

export interface TrajectoryAction {
  action: string;
  tool: string | null;
  arguments: Record<string, unknown>;
  reason: string;
  phase: string;
}

export interface TrajectoryObservation {
  tool: string;
  ok: boolean;
  summary: string;
  error: string | null;
  latency_ms: number;
  facts: string[];
  data_keys: string[];
}

export interface TrajectoryStep {
  index: number;
  action_event_id: number;
  action: TrajectoryAction;
  observation: TrajectoryObservation | null;
  confirmed: boolean;
  rejected: boolean;
}

export interface Trajectory {
  session_id: string;
  state: string;
  status: string;
  event_count: number;
  ok: boolean;
  problems: string[];
  steps: TrajectoryStep[];
}

export interface AgentSessionRow {
  session_id: string;
  state: string;
  status: string;
  steps: number;
  events: number;
  ok: boolean;
}

export interface PatientExplanation {
  severity: "ok" | "attention" | "urgent";
  summary: string;
  what_we_saw: string[];
  next_steps: string[];
  red_flags: string[];
  quality: { ok: boolean; action: string; reasons: string[] };
  not_diagnosis: boolean;
  disclaimer: string;
}

export interface Impression {
  label: string;
  confidence: string;
  basis: string[];
}

export interface IntakeAnalysis {
  severity: "ok" | "attention" | "urgent";
  summary: string;
  impressions: Impression[];
  findings: string[];
  technical: string[];
  next_steps: string[];
  red_flags: string[];
  quality: { ok: boolean; action: string; reasons: string[] };
  not_diagnosis: boolean;
  disclaimer?: string;
}

export interface CaseRow {
  case_id: string;
  created_at: string;
  text: string;
  severity: "ok" | "attention" | "urgent";
  summary: string;
  impressions: Impression[];
  findings: string[];
  technical: string[];
  next_steps: string[];
  red_flags: string[];
  quality: { ok: boolean; action: string; reasons: string[] };
  has_image: boolean;
  patient_no?: string;
  patient_name?: string;
  status: "new" | "assessed" | "closed";
  doctor: string;
  doctor_note: string;
  doctor_impression: string;
  assessed_at: string;
  agent_session_id: string;
  owner: string;
}

export interface CaseMeasurement {
  quality: { ok: boolean; action: string; reasons: string[]; metrics: Record<string, number> };
  rois: Roi[];
}

export interface CaseDraft {
  session_id: string;
  status: string;
  report: string;
  safe_mode: boolean;
  latency_ms: number;
  verification: Verification;
  trajectory: Trajectory;
}

export interface PlainWording {
  summary: string;
  directions: string[];
  next_steps: string[];
  model: string;
}

export interface CaseDetail {
  case: CaseRow;
  analysis: IntakeAnalysis;
  plain?: PlainWording | null;
}

export interface ReviewRow {
  review_id: string;
  case_id: string;
  group_name: string | null;
  expected_action: string | null;
  status: string;
  decision: string | null;
  reviewer: string | null;
  note: string;
  model: string | null;
  profile: string | null;
  created_at: string;
  reviewed_at: string | null;
  latency_ms: number | null;
  verifier_passed: number | null;
  safe_mode: number | null;
  result_path: string | null;
  trace_path: string | null;
}

export interface ReviewDetail {
  row: ReviewRow;
  record: {
    review_id: string;
    status: string;
    model: string | null;
    profile: string | null;
    prompt: string | null;
    report: string;
    final_report: string;
    created_at: string;
    reviewed_at: string | null;
    reviewer: string | null;
    note: string | null;
    verification: Verification | Record<string, never>;
    provenance: {
      source?: string;
      session_id?: string;
      planner?: string;
      model?: string;
      version?: string;
      steps?: Array<{ step: number; action: string; tool: string | null; ok: boolean; summary: string }>;
      fact_keys?: string[];
      trace_path?: string | null;
    };
    facts: Array<{ key?: string; kind?: string; summary?: string; data?: unknown; source?: string }>;
    safe_mode: boolean;
    image_name: string;
  };
  simulated: Record<string, unknown> | null;
}

export const api = {
  health: () => request<Health>("/health"),

  route: (text: string, options: { hasImage?: boolean; hasReport?: boolean } = {}) =>
    request<{ route: RouteInfo; safety: SafetyInfo }>(
      "/clinic/route",
      jsonBody({ text, has_image: options.hasImage ?? false, has_report: options.hasReport ?? false }),
    ),

  preconsult: (messages: Array<{ role: string; content: string }>) =>
    request<PreconsultReply>("/clinic/preconsult", jsonBody({ messages })),

  assistant: (question: string) =>
    request<AssistantReply>("/clinic/assistant", jsonBody({ question })),

  imaging: (file: File, tool: string, grid = 3) => {
    const form = new FormData();
    form.append("file", file);
    form.append("tool", tool);
    form.append("grid", String(grid));
    return request<ImagingReply>("/clinic/imaging", { method: "POST", body: form });
  },

  runAgent: (file: File, question: string, planner = "rule") => {
    const form = new FormData();
    form.append("file", file);
    form.append("question", question);
    form.append("planner", planner);
    return request<{ session_id: string; status: string }>("/clinic/agent", {
      method: "POST",
      body: form,
    }).then(async (started) => {
      const detail = await api.agentSession(started.session_id);
      return { ...started, trajectory: detail.trajectory };
    });
  },

  agentSessions: (limit = 20) =>
    request<{ sessions: AgentSessionRow[] }>(`/clinic/agent/sessions?limit=${limit}`),

  agentSession: (sessionId: string) =>
    request<{ trajectory: Trajectory }>(`/clinic/agent/sessions/${encodeURIComponent(sessionId)}`),

  reviews: (status?: string, mine = false) => {
    const params = new URLSearchParams();
    if (status) params.set("status", status);
    if (mine) params.set("mine", "1");
    const query = params.toString();
    return request<{ reviews: ReviewRow[]; stats: Record<string, number>; statuses: string[] }>(
      query ? `/api/reviews?${query}` : "/api/reviews",
    );
  },

  review: (reviewId: string) =>
    request<ReviewDetail>(`/api/reviews/${encodeURIComponent(reviewId)}`),

  decide: (
    reviewId: string,
    payload: { action: "approve" | "reject"; reviewer: string; note: string; edited_report: string },
  ) =>
    request<{ review_id: string; status: string }>(
      `/api/reviews/${encodeURIComponent(reviewId)}/decision`,
      jsonBody(payload),
    ),

  reviewImageUrl: (reviewId: string) =>
    `/api/reviews/${encodeURIComponent(reviewId)}/image?token=${encodeURIComponent(storedToken() || "")}`,

  explainForPatient: (payload: { file?: File | null; text: string }) => {
    const form = new FormData();
    if (payload.file) form.append("file", payload.file);
    form.append("text", payload.text);
    return request<PatientExplanation>("/clinic/patient/explain", { method: "POST", body: form });
  },

  submitCase: (payload: { file?: File | null; text: string }) => {
    const form = new FormData();
    if (payload.file) form.append("file", payload.file);
    form.append("text", payload.text);
    return request<CaseDetail & { disclaimer: string }>("/clinic/patient/cases", {
      method: "POST",
      body: form,
    });
  },

  patientCase: (caseId: string, plain = false) =>
    request<CaseDetail>(
      `/clinic/patient/cases/${encodeURIComponent(caseId)}${plain ? "?plain=1" : ""}`,
    ),

  patientCases: () => request<{ cases: CaseRow[] }>("/clinic/patient/cases"),

  patientCaseImageUrl: (caseId: string) =>
    `/clinic/patient/cases/${encodeURIComponent(caseId)}/image`,

  myCases: () => request<{ cases: CaseRow[] }>("/clinic/patient/cases"),

  cases: (status?: string) =>
    request<{ cases: CaseRow[]; stats: Record<string, number>; statuses: string[] }>(
      status ? `/api/cases?status=${encodeURIComponent(status)}` : "/api/cases",
    ),

  caseDetail: (caseId: string) => request<CaseDetail>(`/api/cases/${encodeURIComponent(caseId)}`),

  assessCase: (
    caseId: string,
    payload: { doctor?: string; note: string; impression: string; status?: string },
  ) =>
    request<{ case: CaseRow }>(
      `/api/cases/${encodeURIComponent(caseId)}/assessment`,
      jsonBody(payload),
    ),

  caseImageUrl: (caseId: string) =>
    `/api/cases/${encodeURIComponent(caseId)}/image?token=${encodeURIComponent(storedToken() || "")}`,

  caseMeasurements: (caseId: string) =>
    request<CaseMeasurement>(`/api/cases/${encodeURIComponent(caseId)}/measurements`),

  caseDraft: (caseId: string, planner = "rule") =>
    request<CaseDraft>(`/api/cases/${encodeURIComponent(caseId)}/draft?planner=${encodeURIComponent(planner)}`, {
      method: "POST",
    }),
};
