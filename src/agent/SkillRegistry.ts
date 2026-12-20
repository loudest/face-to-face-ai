import type { GuardrailConfig, IAgentSkill } from './types';
import { createBuiltinSkills } from './skills/builtinSkills';

/**
 * Modular local skills registry for standalone agentic execution.
 * Built-in browser-local skills register automatically, and custom skills
 * can be added at runtime via `register()`.
 */
export class SkillRegistry {
  private readonly skills = new Map<string, IAgentSkill>();

  constructor(initialSkills: IAgentSkill[] = createBuiltinSkills()) {
    for (const skill of initialSkills) {
      this.register(skill);
    }
  }

  public register(skill: IAgentSkill): void {
    this.skills.set(skill.id, skill);
  }

  public get(skillId: string): IAgentSkill | undefined {
    return this.skills.get(skillId);
  }

  public listAll(): IAgentSkill[] {
    return Array.from(this.skills.values());
  }

  public listEnabled(enabledSkillIds: string[]): IAgentSkill[] {
    const allowed = new Set(enabledSkillIds);
    return this.listAll().filter((s) => allowed.has(s.id));
  }

  public getDefaultEnabledIds(): string[] {
    return this.listAll()
      .filter((s) => s.enabledByDefault)
      .map((s) => s.id);
  }

  /**
   * Builds a compact, local-LLM-friendly skill invocation spec that works reliably
   * across WebLLM (1B/3B), Ollama, and LM Studio models without extra network hops.
   */
  public buildSkillPromptSection(config: GuardrailConfig): string {
    if (!config.agentModeEnabled) {
      return '';
    }
    const enabled = this.listEnabled(config.enabledSkillIds);
    if (enabled.length === 0) {
      return '';
    }

    const skillLines = enabled.map((skill) => {
      const params = Object.entries(skill.parameters)
        .map(([k, p]) => `${k}${p.required ? '*' : ''}: ${p.enum ? p.enum.join('|') : p.type}`)
        .join(', ');
      const approvalNote =
        config.requireApprovalForWrites && (skill.requiresApproval || skill.riskLevel !== 'read')
          ? ' [asks user approval]'
          : '';
      return `- ${skill.id} (${params || 'no args'}): ${skill.description}${approvalNote}`;
    });

    return [
      'Standalone Local Skills (use ONLY when the user genuinely asks for math, time/calendar, saving/recalling memory, timers, or session actions):',
      ...skillLines,
      'How to invoke a skill:',
      '- When you need a skill, reply ONLY with a single inline directive and no extra prose: [skill:<skill_id> {"arg": "value"}]',
      '- Call each read skill at most once per turn. Never repeat a skill call after receiving its [Skill result]; answer the user directly in spoken English starting with your [mood:...] tag.',
      '- For ordinary conversation that does not need a skill, do NOT emit a [skill:...] tag; answer directly.',
    ].join('\n');
  }
}

export const DEFAULT_ENABLED_SKILL_IDS: string[] = new SkillRegistry().getDefaultEnabledIds();
