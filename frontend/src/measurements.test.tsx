import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { QuantizationResults } from './benchmarks'
import { AgentReview, CacheResults, EvaluationScores, TrainingResults, VariantTable, experimentProtocol } from './measurements'

describe('engineering results', () => {
  it('distinguishes saved RAG scoring settings from verified dataset protocols', () => {
    const rag = { experiment_type: 'rag_evaluation', parameters: { scoring_protocol: 'nli-v3' } }
    expect(experimentProtocol(rag)).toEqual(['Scoring protocol', 'nli-v3'])
    expect(experimentProtocol({ ...rag, evaluation_protocol: 'verified-v1' })).toEqual(['Protocol', 'verified-v1'])
    expect(experimentProtocol({ ...rag, experiment_type: 'neural_training' })).toEqual(['Protocol', '—'])
    expect(experimentProtocol({ ...rag, parameters: { scoring_protocol: {} } })).toEqual(['Protocol', '—'])
  })

  it('shows measured slowdowns and preserves missing quantization metrics', () => {
    const html = renderToStaticMarkup(<QuantizationResults result={{
      speedup: 0.5, original_performance: { average_latency_ms: 4 },
      quantized_performance: { average_latency_ms: 8 }, token_agreement: 0,
    }} />)
    expect(html).toContain('Speedup (×)</dt><dd>0.5')
    expect(html).toContain('Token agreement</dt><dd>0%')
    expect(html).toContain('Size reduction (%)</dt><dd>—')
    expect(html).toContain('<td>8</td><td>—</td>')
  })

  it('keeps absent and measured zero scores distinct and displays claim verdicts', () => {
    const html = renderToStaticMarkup(<EvaluationScores result={{
      evaluation_state: 'unavailable', correctness: null, token_f1: 0, claim_statuses: ['Contradicted'],
    }} />)
    expect(html).toContain('Correctness</dt><dd>—')
    expect(html).toContain('Token f1</dt><dd>0%')
    expect(html).toContain('contradicted')
  })

  it('shows no score grid on failure and no synthetic cache or training figures', () => {
    expect(renderToStaticMarkup(<EvaluationScores result={{ evaluation_state: 'failed' }} />)).not.toContain('Faithfulness')
    expect(renderToStaticMarkup(<CacheResults result={{ cached: null }} />)).toContain('unavailable')
    expect(renderToStaticMarkup(<TrainingResults result={{ total_parameters: 12 }} />)).toContain('Stopped early</dt><dd>—')
  })

  it('compares persisted variants by measurement and split even when out of order', () => {
    const html = renderToStaticMarkup(<VariantTable metrics={[
      { id: '1', split: 'quantized', name: 'model_size', value: 8, unit: 'MiB' },
      { id: '2', split: 'original', name: 'model_size', value: 12, unit: 'MiB' },
    ]} />)
    expect(html).toContain('Original</th><th>Quantized')
    expect(html).toContain('12 MiB</td><td>8 MiB')
  })

  it('preserves reviewer caveats even for accepted agents', () => {
    expect(renderToStaticMarkup(<AgentReview review={{ accepted: true, unavailable: ['No claim'] }} />)).toContain('No claim')
  })
})
