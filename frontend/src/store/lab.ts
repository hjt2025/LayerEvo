import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import { DEFAULT_RUNTIME_CONFIG } from '../api/types'
import type {
  RuntimeConfig,
  RuntimeWorkspaceConfig,
  Dimension,
  ExampleDescriptor,
  CustomRuntime,
  DimensionDragPayload,
} from '../api/types'
import { defaultCustomWorkspace, workspaceFromRuntimeName } from '../lib/labWorkspace'

export type BuilderView = 'config' | 'chat'

interface LabState {
  // Schema loaded from /api/schema
  dimensions:       Dimension[]
  setDimensions:    (d: Dimension[]) => void

  // Example runtimes loaded from /api/examples
  examples:    ExampleDescriptor[]
  setExamples: (e: ExampleDescriptor[]) => void

  // Builder page: current runtime config being edited
  runtimeConfig:      RuntimeConfig
  workspaceConfig:    RuntimeWorkspaceConfig
  savedRuntimeConfig: RuntimeConfig
  savedWorkspaceConfig: RuntimeWorkspaceConfig
  isDirty:            boolean
  setRuntimeConfig:   (c: RuntimeConfig) => void
  updateProcessors:   (processors: Record<string, unknown>[]) => void
  setWorkspaceConfig: (ws: Partial<RuntimeWorkspaceConfig>) => void
  saveCurrentRuntime: () => void
  discardCurrentEdits: () => void
  replaceCurrentConfig: (
    runtimeConfig: RuntimeConfig,
    workspace?: RuntimeWorkspaceConfig,
  ) => void

  // Global drag state — set when any DimensionCard is being dragged
  draggingDimension:    DimensionDragPayload | null
  setDraggingDimension: (p: DimensionDragPayload | null) => void

  // Dimension clipboard — persists across route changes (Builder → Compare)
  dimensionClipboard:    DimensionDragPayload | null
  copyDimension:         (p: DimensionDragPayload) => void
  clearDimensionClipboard: () => void

  // Builder view state machine
  builderView:      BuilderView
  selectedCustomId: string | null
  selectedExampleKey: string | null

  selectCustom:  (id: string, runtimeConfig: RuntimeConfig, workspace?: RuntimeWorkspaceConfig) => void
  selectExample: (key: string, runtimeConfig: RuntimeConfig, workspace?: RuntimeWorkspaceConfig) => void
  startChat:     () => void
  backToConfig:  () => void

  // Custom runtimes (user-defined, persisted to localStorage)
  customRuntimees:          CustomRuntime[]
  addCustomRuntime:         (name: string, runtimeConfig: RuntimeConfig, workspace?: RuntimeWorkspaceConfig) => void
  createAndSelectCustom:    (name: string, runtimeConfig: RuntimeConfig, workspace?: RuntimeWorkspaceConfig) => void
  removeCustomRuntime:      (id: string) => void
  renameCustomRuntime:      (id: string, name: string) => void
  duplicateCustomRuntime:   (id: string) => void
  switchToDefault:          () => void  // select the built-in CLI agent

  // Validation: custom runtimes whose processor files no longer exist on the backend.
  // Not persisted — recomputed on BuilderPage mount via GET /processors/custom.
  brokenIds:                  string[]
  validateAgainstInstalled:   (validTargets: string[]) => void

  // Repair: after re-importing a custom processor, replace stale file:// targets
  // in runtimeConfig / savedRuntimeConfig / customRuntimees with fresh paths.
  repairFileTargets: (installedProcessors: { target: string }[]) => void

  // Task input (shared across builder + compare)
  successCriteria: string
  setSuccessCriteria: (s: string) => void
}

let _nextCustomId = 1
function newId() { return `custom-${Date.now()}-${_nextCustomId++}` }

function cloneRuntimeConfig(cfg: RuntimeConfig): RuntimeConfig {
  if (typeof structuredClone === 'function') return structuredClone(cfg)
  return JSON.parse(JSON.stringify(cfg)) as RuntimeConfig
}

function cloneWorkspaceConfig(ws: RuntimeWorkspaceConfig): RuntimeWorkspaceConfig {
  return { agent_id: ws.agent_id, project: ws.project }
}

function normalizeWorkspaceConfig(
  ws: RuntimeWorkspaceConfig | undefined | null,
  fallbackName: string,
): RuntimeWorkspaceConfig {
  const fallback = workspaceFromRuntimeName(fallbackName)
  const agent_id = (ws?.agent_id || '').trim() || fallback.agentId
  const project = (ws?.project || '').trim() || fallback.project
  return { agent_id, project }
}

function sameRuntimeConfig(a: RuntimeConfig, b: RuntimeConfig): boolean {
  return JSON.stringify(a) === JSON.stringify(b)
}

function sameWorkspaceConfig(a: RuntimeWorkspaceConfig, b: RuntimeWorkspaceConfig): boolean {
  return a.agent_id === b.agent_id && a.project === b.project
}

/**
 * Remove duplicate processors by class name, keeping the last occurrence.
 * Handles file:// targets (file:///path.py::ClassName) and module-path targets
 * (module.path.ClassName). Eliminates stale file:// paths and module-path entries
 * that accumulated from multiple re-imports of the same processor class.
 */
function deduplicateProcessors(processors: Record<string, unknown>[]): Record<string, unknown>[] {
  const lastIndex = new Map<string, number>()
  processors.forEach((p, i) => {
    const t = p._target_
    if (typeof t !== 'string') return
    const cls = t.startsWith('file://')
      ? (t.split('::').pop()?.trim() ?? '')
      : (t.split('.').pop()?.trim() ?? '')
    if (cls) lastIndex.set(cls, i)
  })
  return processors.filter((p, i) => {
    const t = p._target_
    if (typeof t !== 'string') return true
    const cls = t.startsWith('file://')
      ? (t.split('::').pop()?.trim() ?? '')
      : (t.split('.').pop()?.trim() ?? '')
    return !cls || lastIndex.get(cls) === i
  })
}

/**
 * Replace stale file:// targets in a processor list with fresh installed ones
 * that share the same class name.  Module-path targets are left untouched.
 */
function repairProcessors(
  processors: Record<string, unknown>[],
  classToTarget: Map<string, string>,
): { repaired: Record<string, unknown>[]; changed: boolean } {
  let changed = false
  const repaired = processors.map((p) => {
    const t = p._target_
    if (typeof t !== 'string' || !t.startsWith('file://')) return p
    const cls = t.split('::').pop()?.trim() ?? ''
    if (!cls) return p
    const fresh = classToTarget.get(cls)
    if (!fresh || fresh === t) return p
    changed = true
    return { ...p, _target_: fresh }
  })
  return { repaired, changed }
}

/** Collect all file:// _target_ strings from a runtime config's processor list. */
function getCustomTargets(runtimeConfig: RuntimeConfig): string[] {
  return runtimeConfig.processors
    .map((p) => p._target_ as string | undefined)
    .filter((t): t is string => typeof t === 'string' && t.startsWith('file://'))
}

export const useLabStore = create<LabState>()(
  persist(
    (set) => ({
      dimensions:       [],
      setDimensions:    (dimensions) => set({ dimensions }),

      examples:    [],
      setExamples: (examples) => set({ examples }),

      runtimeConfig:      { ...DEFAULT_RUNTIME_CONFIG },
      workspaceConfig:    normalizeWorkspaceConfig(null, 'cli-agent'),
      savedRuntimeConfig: { ...DEFAULT_RUNTIME_CONFIG },
      savedWorkspaceConfig: normalizeWorkspaceConfig(null, 'cli-agent'),
      isDirty:            false,
      setRuntimeConfig: (runtimeConfig) =>
        set((s) => {
          const next = cloneRuntimeConfig(runtimeConfig)
          return {
            runtimeConfig: next,
            isDirty: !sameRuntimeConfig(next, s.savedRuntimeConfig)
              || !sameWorkspaceConfig(s.workspaceConfig, s.savedWorkspaceConfig),
          }
        }),
      updateProcessors: (processors) =>
        set((s) => {
          const nextRuntimeConfig = { ...s.runtimeConfig, processors } as RuntimeConfig
          return {
            runtimeConfig: nextRuntimeConfig,
            isDirty: !sameRuntimeConfig(nextRuntimeConfig, s.savedRuntimeConfig)
              || !sameWorkspaceConfig(s.workspaceConfig, s.savedWorkspaceConfig),
          }
        }),
      setWorkspaceConfig: (ws) =>
        set((s) => {
          const selectedCustomName = s.selectedCustomId
            ? (s.customRuntimees.find((c) => c.id === s.selectedCustomId)?.name ?? s.selectedCustomId)
            : null
          const selectedExampleName = s.selectedExampleKey
            ? (s.examples.find((e) => e.key === s.selectedExampleKey)?.label ?? s.selectedExampleKey)
            : null
          const fallbackName = selectedCustomName ?? selectedExampleName ?? 'cli-agent'
          const next = normalizeWorkspaceConfig(
            { ...s.workspaceConfig, ...ws },
            fallbackName,
          )
          return {
            workspaceConfig: next,
            isDirty: !sameWorkspaceConfig(next, s.savedWorkspaceConfig)
              || !sameRuntimeConfig(s.runtimeConfig, s.savedRuntimeConfig),
          }
        }),
      saveCurrentRuntime: () =>
        set((s) => {
          const cleanRuntime = {
            ...s.runtimeConfig,
            processors: deduplicateProcessors(s.runtimeConfig.processors),
          }
          const nextSavedRuntime = cloneRuntimeConfig(cleanRuntime)
          const nextSavedWorkspace = cloneWorkspaceConfig(s.workspaceConfig)
          const statePatch: Partial<LabState> = {
            runtimeConfig: cleanRuntime,
            savedRuntimeConfig: nextSavedRuntime,
            savedWorkspaceConfig: nextSavedWorkspace,
            isDirty: false,
          }
          if (s.selectedCustomId !== null) {
            statePatch.customRuntimees = s.customRuntimees.map((c) =>
              c.id === s.selectedCustomId
                ? {
                    ...c,
                    runtime_config: cloneRuntimeConfig(nextSavedRuntime),
                    workspace: cloneWorkspaceConfig(nextSavedWorkspace),
                  }
                : c
            )
          }
          return statePatch
        }),
      discardCurrentEdits: () =>
        set((s) => ({
          runtimeConfig: cloneRuntimeConfig(s.savedRuntimeConfig),
          workspaceConfig: cloneWorkspaceConfig(s.savedWorkspaceConfig),
          isDirty: false,
        })),
      replaceCurrentConfig: (runtimeConfig, workspace) =>
        set((s) => {
          const fallbackName = s.selectedCustomId ?? s.selectedExampleKey ?? 'cli-agent'
          const nextRuntime = cloneRuntimeConfig(runtimeConfig)
          const nextWorkspace = normalizeWorkspaceConfig(workspace, fallbackName)
          return {
            runtimeConfig: nextRuntime,
            savedRuntimeConfig: cloneRuntimeConfig(nextRuntime),
            workspaceConfig: nextWorkspace,
            savedWorkspaceConfig: cloneWorkspaceConfig(nextWorkspace),
            isDirty: false,
          }
        }),

      draggingDimension:    null,
      setDraggingDimension: (draggingDimension) => set({ draggingDimension }),

      dimensionClipboard:      null,
      copyDimension:           (dimensionClipboard) => set({ dimensionClipboard }),
      clearDimensionClipboard: () => set({ dimensionClipboard: null }),

      // Builder view state — default to 'chat' so Lab opens ready to converse
      builderView:      'chat',
      selectedCustomId: null,
      selectedExampleKey: null,

      selectCustom: (id, runtimeConfig, workspace) =>
        set((s) => {
          const selected = s.customRuntimees.find((c) => c.id === id)
          const nextRuntime = cloneRuntimeConfig(selected?.runtime_config ?? runtimeConfig)
          const nextWorkspace = normalizeWorkspaceConfig(
            selected?.workspace ?? workspace,
            selected?.name ?? id,
          )
          return {
            selectedCustomId: id,
            selectedExampleKey: null,
            runtimeConfig: nextRuntime,
            savedRuntimeConfig: cloneRuntimeConfig(nextRuntime),
            workspaceConfig: nextWorkspace,
            savedWorkspaceConfig: cloneWorkspaceConfig(nextWorkspace),
            isDirty: false,
            builderView: 'config',
          }
        }),

      selectExample: (key, runtimeConfig, workspace) =>
        set((s) => {
          const ex = s.examples.find((e) => e.key === key)
          const nextRuntime = cloneRuntimeConfig(ex?.runtime_config ?? runtimeConfig)
          const fallbackName = ex?.label || ex?.key || key
          const nextWorkspace = normalizeWorkspaceConfig(ex?.workspace ?? workspace, fallbackName)
          return {
            selectedCustomId: null,
            selectedExampleKey: key,
            runtimeConfig: nextRuntime,
            savedRuntimeConfig: cloneRuntimeConfig(nextRuntime),
            workspaceConfig: nextWorkspace,
            savedWorkspaceConfig: cloneWorkspaceConfig(nextWorkspace),
            isDirty: false,
            builderView: 'config',
          }
        }),

      startChat:    () => set({ builderView: 'chat' }),
      backToConfig: () => set({ builderView: 'config' }),

      // Custom runtimes
      customRuntimees: [],

      addCustomRuntime: (name, runtimeConfig, workspace) =>
        set((s) => {
          // New custom runtimes default to lab_agent/default unless explicitly overridden.
          // This avoids inheriting CLI workspace (e.g. leagent/...) unintentionally.
          const customWs = normalizeWorkspaceConfig(
            workspace ?? defaultCustomWorkspace(),
            name,
          )
          return {
            customRuntimees: [
              ...s.customRuntimees,
              {
                id: newId(),
                name,
                runtime_config: cloneRuntimeConfig(runtimeConfig),
                workspace: customWs,
              },
            ],
          }
        }),

      createAndSelectCustom: (name, runtimeConfig, workspace) => {
        const id = newId()
        const next = cloneRuntimeConfig(runtimeConfig)
        const nextWorkspace = normalizeWorkspaceConfig(
          workspace ?? defaultCustomWorkspace(),
          name,
        )
        set((s) => ({
          customRuntimees:  [
            ...s.customRuntimees,
            { id, name, runtime_config: cloneRuntimeConfig(next), workspace: cloneWorkspaceConfig(nextWorkspace) },
          ],
          selectedCustomId: id,
          selectedExampleKey: null,
          runtimeConfig: next,
          savedRuntimeConfig: cloneRuntimeConfig(next),
          workspaceConfig: nextWorkspace,
          savedWorkspaceConfig: cloneWorkspaceConfig(nextWorkspace),
          isDirty: false,
          builderView: 'config',
        }))
      },

      removeCustomRuntime: (id) =>
        set((s) => ({
          customRuntimees: s.customRuntimees.filter((c) => c.id !== id),
          brokenIds:       s.brokenIds.filter((bid) => bid !== id),
          // If removed item was selected, go back to chat
          selectedCustomId:  s.selectedCustomId === id ? null : s.selectedCustomId,
          builderView:       s.selectedCustomId === id ? 'chat' : s.builderView,
        })),

      renameCustomRuntime: (id, name) =>
        set((s) => ({
          customRuntimees: s.customRuntimees.map((c) => c.id === id ? { ...c, name } : c),
        })),

      duplicateCustomRuntime: (id) =>
        set((s) => {
          const src = s.customRuntimees.find((c) => c.id === id)
          if (!src) return s
          const copy: CustomRuntime = {
            id: newId(),
            name: `${src.name} (copy)`,
            runtime_config: cloneRuntimeConfig(src.runtime_config),
            workspace: normalizeWorkspaceConfig(src.workspace, `${src.name} (copy)`),
          }
          return { customRuntimees: [...s.customRuntimees, copy] }
        }),

      switchToDefault: () =>
        set({ selectedCustomId: null, selectedExampleKey: null, builderView: 'config' }),

      brokenIds: [],
      validateAgainstInstalled: (validTargets) =>
        set((s) => {
          const validSet = new Set(validTargets)
          const brokenIds = s.customRuntimees
            .filter((ch) => getCustomTargets(ch.runtime_config).some((t) => !validSet.has(t)))
            .map((ch) => ch.id)
          return { brokenIds }
        }),

      repairFileTargets: (installedProcessors) =>
        set((s) => {
          // Build class-name → freshTarget map from currently installed processors
          const classToTarget = new Map<string, string>()
          for (const { target } of installedProcessors) {
            if (typeof target !== 'string' || !target.startsWith('file://')) continue
            const cls = target.split('::').pop()?.trim() ?? ''
            if (cls) classToTarget.set(cls, target)
          }
          if (classToTarget.size === 0) return s

          const patch: Partial<typeof s> = {}

          // Repair live runtimeConfig
          const { repaired: rh, changed: ch } = repairProcessors(s.runtimeConfig.processors, classToTarget)
          if (ch) patch.runtimeConfig = { ...s.runtimeConfig, processors: rh }

          // Repair saved runtimeConfig
          const { repaired: rs, changed: cs } = repairProcessors(s.savedRuntimeConfig.processors, classToTarget)
          if (cs) patch.savedRuntimeConfig = { ...s.savedRuntimeConfig, processors: rs }

          // Repair each stored custom runtime
          let anyCustomChanged = false
          const customRuntimees = s.customRuntimees.map((c) => {
            const { repaired: rp, changed: cp } = repairProcessors(c.runtime_config.processors, classToTarget)
            if (!cp) return c
            anyCustomChanged = true
            return { ...c, runtime_config: { ...c.runtime_config, processors: rp } }
          })
          if (anyCustomChanged) patch.customRuntimees = customRuntimees

          // Re-run broken-ID validation after repair
          if (ch || cs || anyCustomChanged) {
            const validSet = new Set(installedProcessors.map((p) => p.target))
            const effectiveCustom = (patch.customRuntimees ?? s.customRuntimees)
            patch.brokenIds = effectiveCustom
              .filter((c) => getCustomTargets(c.runtime_config).some((t) => !validSet.has(t)))
              .map((c) => c.id)
          }

          return patch
        }),

      successCriteria:    '',
      setSuccessCriteria: (successCriteria) => set({ successCriteria }),
    }),
    {
      name: 'layerevo-lab-custom',
      // Only persist custom runtimes; all other state is ephemeral
      partialize: (s) => ({ customRuntimees: s.customRuntimees }),
    },
  ),
)
