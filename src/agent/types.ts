export type SkillRiskLevel = 'read' | 'write' | 'sensitive';

export interface SkillParameterSchema {
  type: 'string' | 'number' | 'boolean';
  description: string;
  required?: boolean;
  enum?: string[];
}

export interface SkillExecutionContext {
  personaId: string;
  personaName: string;
  turnId: number;
  clearTranscript: () => void;
  getTranscriptText: () => string;
  onReminderTriggered: (label: string) => void;
}

export interface SkillExecutionResult {
  ok: boolean;
  summary: string;
  data?: Record<string, unknown>;
}

export interface IAgentSkill {
  id: string;
  name: string;
  description: string;
  riskLevel: SkillRiskLevel;
  requiresApproval: boolean;
  enabledByDefault: boolean;
  parameters: Record<string, SkillParameterSchema>;
  execute(
    args: Record<string, unknown>,
    ctx: SkillExecutionContext,
  ): Promise<SkillExecutionResult>;
}

export interface GuardrailConfig {
  agentModeEnabled: boolean;
  enabledSkillIds: string[];
  requireApprovalForWrites: boolean;
  promptInjectionDefense: boolean;
  piiRedaction: boolean;
  maxToolStepsPerTurn: number;
  customGuardrailRules: string;
}

export type GuardrailViolationCode =
  | 'PROMPT_INJECTION'
  | 'PII_REDACTED'
  | 'SECRET_REDACTED'
  | 'SKILL_DISABLED'
  | 'SKILL_UNKNOWN'
  | 'STEP_LIMIT_REACHED'
  | 'LOOP_DETECTED'
  | 'INVALID_ARGS';

export interface GuardrailViolation {
  code: GuardrailViolationCode;
  severity: 'info' | 'warning' | 'block';
  message: string;
  count?: number;
}

export interface GuardrailDecision {
  action: 'allow' | 'redact' | 'block';
  sanitizedText: string;
  violations: GuardrailViolation[];
  blockReply?: string;
}

export interface ParsedToolCall {
  skillId: string;
  args: Record<string, unknown>;
  raw: string;
}

export interface PendingToolApproval {
  approvalId: string;
  turnId: number;
  skillId: string;
  skillName: string;
  riskLevel: SkillRiskLevel;
  args: Record<string, unknown>;
  description: string;
  requestedAt: number;
}

export type ToolAuditStatus = 'auto' | 'approved' | 'denied' | 'blocked' | 'error';

export interface ToolInvocationAudit {
  id: string;
  skillId: string;
  skillName: string;
  riskLevel: SkillRiskLevel;
  args: Record<string, unknown>;
  status: ToolAuditStatus;
  summary: string;
  durationMs: number;
}

export interface ActiveLocalReminder {
  id: string;
  label: string;
  fireAtMs: number;
  createdAtMs: number;
}
