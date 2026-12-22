// Opt-in only. Use the isolated feature stack. Training and evaluation jobs persist.
import process from 'node:process'
import console from 'node:console'
import { URL } from 'node:url'
import assert from 'node:assert/strict'
import { chromium, expect } from '@playwright/test'

const { SMOKE_EMAIL, SMOKE_PASSWORD } = process.env
assert(SMOKE_EMAIL && SMOKE_PASSWORD, 'Supply isolated smoke credentials')
const browser = await chromium.launch()
const page = await browser.newPage({ baseURL: 'http://127.0.0.1:5173', viewport: {width: 1440, height: 960} })
page.setDefaultTimeout(15000)
const errors = []
page.on('pageerror', error => errors.push(error.name))
const button = name => page.getByRole('button', { name, exact: true })
const label = name => ['Model','Workload','Status','Model A','Model B','Execution','Experiment type'].includes(name)
  ? page.getByRole('combobox', {name, exact:true}) : page.getByLabel(name, {exact:true})
const region = name => page.getByRole('region', { name, exact: true })
const navigation = page.getByRole('navigation', { name: 'Workspace navigation' })
const go = name => navigation.getByRole('link', { name, exact: true }).click()
const response = path => page.waitForResponse(r => r.url().split('?')[0].endsWith('/api/v1/' + path), {timeout: 180000})
async function read(pending) {
  const result = await pending
  assert(result.ok(), result.status() + ' ' + new URL(result.url()).pathname)
  return result.json()
}
async function shot(name, target = page.locator('main')) {
  await target.screenshot({path: 'test-results/engineering/' + name + '.png'})
}
async function checkWidth() {
  const overflow = await page.evaluate(() => globalThis.document.documentElement.scrollWidth - globalThis.innerWidth)
  assert(overflow <= 0, 'Page overflow by ' + overflow)
}
try {
  await page.goto('/#/overview')
  assert.equal(new URL(page.url()).origin, 'http://127.0.0.1:5173')
  await label('Email address').fill(SMOKE_EMAIL)
  await label('Password').fill(SMOKE_PASSWORD)
  await button('Sign in').click()
  const overview = page.getByRole('heading', { name: 'Workspace overview' })
  await overview.waitFor()
  const refresh = response('auth/refresh')
  await page.reload()
  assert.equal((await refresh).status(), 200)
  await overview.waitFor()
  console.log('Sign-in and refresh OK')
  for (const step of process.argv.slice(2)) {
    console.log(step)
    // Start independent checks from a fresh screen, even when both open the same lab.
    if (step !== 'logout' && !(await overview.isVisible())) {
      await go('Overview')
      await overview.waitFor()
    }
    await run(step)
    assert.deepEqual(errors, [])
  }
} catch (error) {
  console.error(page.url(), await page.getByRole('alert').allTextContents())
  throw error
} finally {
  await browser.close()
}

async function verifyClaimExperiment(result) {
  await expect(result.locator('.claim-list .badge')).toHaveText(['supported', 'contradicted'])
  await expect(result.getByText('nli-v3', {exact:true})).toBeVisible()
  const link = result.getByRole('link', { name:'View experiment' })
  const href = await link.getAttribute('href')
  assert.match(href, /^#\/experiments\/[a-f0-9-]{32,36}$/i)
  const id = href.split('/').at(-1)
  const saved = response('experiments/' + id)
  const metrics = response('experiments/' + id + '/metrics')
  await link.click()
  const experiment = await read(saved)
  assert.equal(experiment.experiment_id.replaceAll('-',''), id.replaceAll('-',''))
  assert.equal(experiment.status, 'completed')
  assert.equal(experiment.parameters.scoring_protocol, 'nli-v3')
  assert((await read(metrics)).items.some(m => m.name === 'faithfulness' && Number.isFinite(m.value)))
  await expect(region('Experiment details').getByText('nli-v3', {exact:true})).toBeVisible()
  await expect(region('Comparable models')).toHaveCount(0)
  await checkWidth()
}

async function run(step) {
  if (step === 'cache') {
    await go('Evaluation lab')
    await page.locator('select').first().selectOption('optimization')
    const result = response('evaluate/optimization')
    await button('Run evaluation').click()
    const data = await read(result)
    console.log(data)
    await region('Evaluation results').getByRole('table').waitFor()
    await shot('cache')
    return
  }
  if (step === 'inventory') {
    const catalog = response('llm/models')
    await go('LLM Playground')
    console.log((await read(catalog)).models.map(m => m.id))
    const info = response('rag/info')
    await page.getByRole('group', {name:'Playground mode'}).getByRole('button',{name:/RAG/}).click()
    console.log(await read(info))
    await region('Knowledge base').locator('dl').waitFor()
    await shot('index')
    return
  }
  if (step === 'providers') {
    // Exercise a partial catalog without stopping a shared Ollama daemon.
    await page.route('**/api/v1/llm/models', async route => {
      const result = await route.fetch()
      const {models} = await result.json()
      await route.fulfill({response: result, json: {models: models.filter(m => m.provider === 'local')}})
    }, {times: 1})
    await go('LLM Playground')
    const card = region('Available models')
    await expect(card).toContainText('No models available')
    await expect(label('Model')).toHaveValue('evalarena-gpt2')
    await expect(label('Model')).toBeEnabled()
    await card.getByRole('button', {name: 'Refresh'}).click()
    await expect(label('Model').locator('option')).not.toHaveCount(1)
    await expect(card).not.toContainText('No models available')
    await checkWidth()
    return
  }
  if (step === 'int8') {
    await go('Evaluation lab')
    const availability = response('evaluate/quantization')
    await page.getByRole('combobox',{name:'Evaluation',exact:true}).selectOption('quantization')
    assert.equal((await read(availability)).unavailable_reason, null)
    await label('Timed runs per model').fill('1')
    const pending = response('evaluate/quantization')
    await button('Run benchmark').click()
    const result = await read(pending)
    assert.equal(result.original_performance.runs, 1)
    assert.equal(result.quantized_performance.runs, 1)
    assert(result.original_size_mb > 0 && result.quantized_size_mb > 0)
    await region('Original and quantized models').getByText('INT8',{exact:true}).waitFor()
    console.log(result)
    await checkWidth()
    return
  }
  if (step === 'compare') {
    await go('LLM Playground')
    await button('Compare models').click()
    await label('Prompt').fill('The capital of France is')
    await label('Model A').selectOption('evalarena-gpt2')
    await label('Model B').selectOption('qwen2.5:1.5b')
    await expect(label('Model B').locator('option')).toHaveCount(4)
    await expect(label('Model B')).not.toContainText('embeddinggemma')
    const set = (key, value) => page.locator('[name="'+key+'"]').fill(value)
    await set('Amax_new_tokens','6')
    await set('Bmax_new_tokens','8')
    await set('Btemperature','0.6')
    await set('Btop_p','0.85')
    await set('Bseed','7')
    const order = []
    const path = r => new URL(r.url()).pathname
    page.on('request', r => { if(path(r).endsWith('/generate')) order.push('start') })
    page.on('response', r => { if(path(r).endsWith('/generate')) order.push('response') })
    const both = Promise.all([response('llm/generate'), response('llm/ollama/generate')])
    await region('Shared prompt').getByRole('button',{name:'Compare models'}).click()
    const [a,b] = await both
    for (const pending of [a,b]) {
      const data = await read(pending)
      const input = pending.request().postDataJSON()
      assert(data.generated_text.trim())
      if (pending === b) {
        assert.equal(input.seed,7)
        assert.equal(input.top_p,0.85)
        assert.equal(input.temperature,0.6)
      }
      assert(Number.isInteger(data.generated_tokens) && data.generated_tokens <= input.max_new_tokens)
      console.log(data.model_name, data.strategy, data.generated_tokens, data.generation_time, data.tokens_per_second)
    }
    assert.deepEqual(order,['start','response','start','response'])
    await expect(page.getByText('End-to-end request (s)')).toHaveCount(2)
    await checkWidth()
    await shot('compare')
    await page.setViewportSize({width:390,height:844})
    await checkWidth()
    await shot('compare-mobile')
    await page.setViewportSize({width:1440,height:960})
    return
  }
  if (['classical_training','neural_training','llm_fine_tuning','agent_execution'].includes(step)) {
    const agent = step === 'agent_execution'
    await go(agent ? 'Agent lab' : 'Training lab')
    if (agent) await label('Session name').fill('ui-validation-' + Date.now())
    else {
      await label('Workload').selectOption(step)
      if (step === 'neural_training') {
        await label('Epochs').fill('3')
        await label('Hidden size').fill('12')
        await label('Dropout rate').fill('0.15')
      }
      if (step === 'llm_fine_tuning') {
        await label('Token limit').fill('32')
        await label('Batch size').fill('2')
      }
    }
    await page.getByText('Job priority and retries').click()
    await label('Maximum retries').fill('0')
    const job = response('jobs')
    await button(agent ? 'Run agent team' : 'Submit training job').click()
    const created = await read(job)
    assert.equal(created.job_type,step)
    console.log('job', created.id)
    assert.equal(created.max_retries,0)
    const details = region('Job details')
    await details.locator('.badge').filter({hasText:/completed|failed|cancelled/}).waitFor({timeout:360000})
    console.log('status',await details.locator('.badge').first().innerText())
    await expect(details.locator('.badge').first()).toHaveText('completed')
    await details.getByText('Full job result').waitFor()
    console.log((await details.innerText()).split('Finished').pop().slice(-550))
    await checkWidth()
    await shot(step,details)
    await details.getByRole('link',{name:agent?'View agent run':'View experiment'}).click()
    if (agent) {
      const traces = region('Agent run and tool traces')
      await traces.locator('tbody tr').first().waitFor()
      console.log('attempts',await traces.locator('tbody tr').count())
      await shot('traces',traces)
    } else {
      const record = region('Experiment details')
      await record.locator('dl').nth(1).waitFor()
      if(step==='classical_training'){
        await record.getByText('Inference benchmarks').waitFor()
        const leaders = region('Comparable models')
        await leaders.locator('tbody tr').first().waitFor()
        console.log(await leaders.innerText())
        await shot('leaderboard',leaders)
      }
      console.log((await record.innerText()).slice(0,620))
      await shot('record-'+step,record)
    }
    return
  }
  if (step === 'operations') {
    await go('Evaluation lab')
    await page.locator('select').first().selectOption('classification')
    await label('Model name').fill('Iris')
    await label('Actual labels').fill('0,1,2')
    await label('Predicted labels').fill('0,1,1')
    const scores = response('evaluate')
    await button('Run evaluation').click()
    console.log(await read(scores))
    await region('Evaluation results').getByText('Accuracy',{exact:true}).waitFor()
    return
  }
  if(step === 'monitoring') {
    await go('Monitoring')
    await region('Service availability').getByText('PostgreSQL').waitFor()
    await region('Job outcomes').getByText('Retries').waitFor()
    await region('API activity').getByText('Requests').waitFor()
    console.log(await page.locator('main').innerText())
    await shot('monitoring')
    await page.setViewportSize({width:390,height:844})
    await checkWidth()
    await button('Open navigation').click()
    await go('Job center')
    await label('Workload').selectOption('classical_training')
    await label('Status').selectOption('completed')
    const row = region('Background jobs').locator('tbody tr').first()
    await row.getByText('Classical ML').waitFor()
    await row.getByRole('link').click()
    await region('Job details').getByText('Full job result').waitFor()
    await checkWidth()
    await shot('job-mobile',region('Job details'))
    await page.setViewportSize({width:1440,height:960})
    return
  }
  if (step === 'controls') {
    await go('Training lab')
    await label('Model').selectOption('IrisNeuralNetwork')
    await expect(label('Hidden size')).toHaveCount(0)
    await label('Workload').selectOption('llm_fine_tuning')
    for (const [name, max] of [['Epochs','5'], ['Batch size','4'], ['Token limit','128'], ['Trainable layers','2'], ['Learning rate','0.001']]) {
      await expect(label(name)).toHaveAttribute('max',max)
    }
    await shot('tuning')
    await go('Evaluation lab')
    await page.locator('select').first().selectOption('retrieval')
    await page.getByText('Manage document index').click()
    await label('Overlap').fill('100')
    await page.getByRole('checkbox').check()
    // Guard against accidental index replacement even if client validation regresses.
    let attempted = false
    await page.route('**/api/v1/rag/index', route => { attempted = true; return route.abort() })
    await button('Index documents').click()
    await page.getByText('Overlap must be smaller than the chunk size.').waitFor()
    assert(!attempted)
    await page.setViewportSize({width:390,height:844})
    await checkWidth()
    await shot('index-mobile',region('Knowledge base'))
    await page.setViewportSize({width:1440,height:960})
    return
  }
  if (step === 'logout') {
    const logout = response('auth/logout')
    await button('Sign out').click()
    assert((await logout).ok())
    await button('Sign in').waitFor()
    return
  }
  if (step === 'records') {
    await go('Experiments')
    const filter = label('Experiment type')
    for (const type of ['quantization_benchmark','cache_benchmark','llm_fine_tuning','rag_evaluation']) {
      const records = page.waitForResponse(r => r.url().includes('experiment_type=' + type))
      await filter.selectOption(type)
      const data = await read(records)
      console.log(type, data.total)
      if (!data.total) await page.getByText('No experiments match this view.').waitFor()
    }
    await go('Model registry')
    await page.locator('.catalog-list button').first().click()
    const versions = page.getByRole('combobox', {name:'Experiments for version'})
    await versions.waitFor()
    const count = await versions.locator('option').count()
    console.log('visible versions', count)
    if (count > 1) {
      const versionsId = await versions.locator('option').nth(1).getAttribute('value')
      const records = page.waitForResponse(r => r.url().includes('model_version_id=' + versionsId))
      await versions.selectOption({index:1})
      console.log('linked records', (await read(records)).total)
    }
    await go('Job center')
    await label('Status').selectOption('completed')
    await label('Workload').selectOption('neural_training')
    await region('Background jobs').locator('tr').filter({hasText:'Neural network'}).first().getByRole('link').click()
    await region('Job details').getByRole('img').waitFor()
    await region('Job details').getByRole('link',{name:'View experiment'}).click()
    const detail = region('Experiment details')
    await detail.getByRole('img').waitFor()
    console.log((await detail.innerText()).slice(0,340))
    await shot('neural-record',detail)
    await go('Agent lab')
    await region('Agent execution history').getByRole('link').first().click()
    const trace = region('Agent run and tool traces')
    await trace.getByText('Review notes').waitFor()
    console.log(await trace.locator('.claim-list').innerText())
    await checkWidth()
    return
  }
  if (step === 'ranking') {
    await go('Evaluation lab')
    const mode = page.getByRole('combobox', {name:'Evaluation', exact:true})
    await mode.selectOption('ranking')
    await page.getByRole('textbox',{name:'Ranked chunk IDs',exact:true}).fill('training.txt#0\nevalarena.txt#0')
    await label('Relevant chunk IDs').fill('evalarena.txt#0')
    await label('Rank cutoff (k)').fill('2')
    const result = response('evaluate/retrieval')
    await button('Score retrieval').click()
    const data = await read(result)
    assert.equal(data.mrr,0.5)
    console.log(data)
    await region('Ranking metrics').getByText('MRR @ 2').waitFor()
    await checkWidth()
    await shot('ranking')
    for (const width of [768,390,320]) {
      await page.setViewportSize({width,height:844})
      await checkWidth()
      if (width===390) await shot('ranking-mobile')
    }
    const availability = response('evaluate/quantization')
    await mode.selectOption('quantization')
    const status = await read(availability)
    console.log(status)
    if (status.unavailable_reason) {
      await page.getByText(status.unavailable_reason).waitFor()
      await expect(button('Run benchmark')).toHaveCount(0)
    } else await button('Run benchmark').waitFor()
    await checkWidth()
    await page.setViewportSize({width:1440,height:960})
    await shot('quantization')
    return
  }
  if (step === 'prior-results') {
    await go('Job center')
    for (const type of ['llm_fine_tuning','rag_evaluation']) {
      const pending = page.waitForResponse(r => r.url().includes('job_type='+type))
      await label('Workload').selectOption(type)
      const data = await read(pending)
      console.log(type, data.items.map(job=>[job.status,job.error_message]))
      const job = data.items.find(item => item.status==='completed')
      if(job) {
        await page.getByRole('link',{name:'View job '+job.id.slice(0,8)}).click()
        await region('Job details').getByText('Full job result').waitFor()
        console.log((await region('Job details').innerText()).slice(-450))
      }
    }
    return
  }
  if (step === 'rag' || step === 'miss') {
    await go('LLM Playground')
    await button('RAG Studio').click()
    await label('Question').fill('What is EvalArena?')
    await label('Minimum score').fill(step === 'miss' ? '1' : '0.3')
    const pending = response('rag/query')
    await button('Ask knowledge base').click()
    const data = await read(pending)
    console.log(data.status, data.sources.map(item => item.id), data.citation_status, data.retrieval_time, data.generation_time)
    assert.equal(data.status, step === 'miss' ? 'No Evidence' : 'Generated')
    await button('Evaluate retrieval').click()
    await expect(page.getByRole('textbox',{name:'Ranked chunk IDs',exact:true})).toHaveValue(data.sources.map(item => item.id).join('\n'))
    if (step === 'rag') {
      assert(data.answer.trim() && data.sources.length)
      await button('Evaluate response').click()
      await expect(page.getByRole('textbox',{name:'Candidate answer',exact:true})).toHaveValue(data.answer)
    }
    await checkWidth()
    await shot('answer-'+step,region('Grounded answer'))
    return
  }
  if (step === 'judge' || step === 'claims') {
    await go('Evaluation lab')
    await page.getByRole('combobox',{name:'Evaluation',exact:true}).selectOption('rag')
    await label('Question').fill('What is EvalArena?')
    for (const field of ['Candidate answer','Reference answer','Retrieved context'])
      await label(field).fill('EvalArena is an AI laboratory.')
    if (step === 'judge') await label('Execution').selectOption('save')
    if (step==='claims') {
      await label('Candidate answer').fill('EvalArena is an AI laboratory. EvalArena is not an AI laboratory.')
      await label('Execution').selectOption('job')
      await page.getByText('Job priority and retries').click()
      await label('Maximum retries').fill('0')
    }
    const pending = response(step==='judge' ? 'rag/evaluate' : 'jobs')
    await button('Run evaluation').click()
    const data = await read(pending)
    if (step==='claims') {
      console.log('job',data.id)
      const result = region('Job details')
      await result.locator('.badge').first().filter({hasText:/completed|failed/}).waitFor({timeout:300000})
      await expect(result.locator('.badge').first()).toHaveText('completed')
      await result.getByText('Claim verification').waitFor()
      await shot('claims',result)
      await verifyClaimExperiment(result)
      console.log('Verified saved experiment and ordered claim verdicts')
    } else {
      console.log(data.scoring_protocol,data.evaluation_state,data.correctness,data.faithfulness)
      await region('Evaluation results').getByText('Answer evaluation').waitFor()
      await shot('judge',region('Evaluation results'))
    }
    return
  }
  if (step === 'index-ranking') {
    await go('Evaluation lab')
    await page.getByRole('combobox',{name:'Evaluation',exact:true}).selectOption('ranking')
    await label('Search the index').fill('What is EvalArena?')
    const retrieved = response('rag/retrieval')
    await button('Retrieve up to 10').click()
    const result = await read(retrieved)
    console.log(result)
    assert(result.chunk_ids.length > 0)
    await expect(page.getByRole('textbox',{name:'Ranked chunk IDs',exact:true})).toHaveValue(result.chunk_ids.join('\n'))
    await label('Relevant chunk IDs').fill('evalarena.txt#0')
    const scored = response('evaluate/retrieval')
    await button('Score retrieval').click()
    console.log(await read(scored))
    await region('Ranking metrics').getByText('MRR @ 3').waitFor()
    await checkWidth()
    await shot('index-ranking')
    await page.setViewportSize({width:390,height:844})
    await checkWidth()
    await page.setViewportSize({width:1440,height:960})
    return
  }
  if (step === 'layout') {
    for (const route of ['Training lab','LLM Playground','Evaluation lab','Experiments','Agent lab','Job center','Monitoring']) {
      await go(route)
      if (route==='LLM Playground') {
        await button('Compare models').click()
        await label('Model B').selectOption('qwen2.5:1.5b')
        await shot('comparison-controls')
      }
      if (route==='Evaluation lab') {
        await page.getByRole('combobox',{name:'Evaluation',exact:true}).selectOption('rag')
        await label('Execution').selectOption('job')
        await page.getByText('Job priority and retries').click()
      }
      if (route==='Monitoring') await region('Service availability').getByText('PostgreSQL').waitFor()
      for (const width of [1440,1024,768,390,320]) {
        await page.setViewportSize({width,height:844})
        await checkWidth()
        if (width===390 && route==='LLM Playground') await shot('comparison-controls-mobile')
        if (width===390 && route==='Evaluation lab') await shot('answer-controls-mobile')
      }
      await page.setViewportSize({width:1440,height:960})
      console.log(route,'widths OK')
    }
    return
  }
  if (step === 'contracts') {
    // Isolate the contract check. No ML inference, index replacement or job creation.
    assert.deepEqual(process.argv.slice(2), ['contracts','logout'])
    console.log('Fixture-only workload responses. No performance measurements.')
    const calls = []
    const fixtureID = '11111111-1111-4111-8111-111111111111'
    const experimentID = '22222222-2222-4222-8222-222222222222'
    const evaluation = { evaluation_state:'evaluated', scoring_protocol:'nli-v3', claim_statuses:['Supported','Contradicted'], uncertain:true }
    await page.route('**/api/v1/**', async route => {
      const req = route.request()
      const key = new URL(req.url()).pathname.slice('/api/v1/'.length)
      const reply = json => route.fulfill({json})
      if (key==='jobs/'+fixtureID) return reply({id:fixtureID, status:'completed', job_type:'rag_evaluation', progress:100, experiment_id:experimentID})
      if (key==='jobs/'+fixtureID+'/result') return reply({id:fixtureID,status:'completed',result:evaluation})
      if (key==='experiments/'+experimentID) return reply({experiment_id:experimentID.replaceAll('-',''), status:'completed',
        model:'Fixture', experiment_type:'rag_evaluation', parameters:{scoring_protocol:'nli-v3'}})
      if (key==='experiments/'+experimentID+'/metrics') return reply({items:[{name:'faithfulness',value:0.5,unit:'ratio',split:'test'}]})
      if (key.startsWith('experiments/'+experimentID+'/')) return reply({items:[]})
      if (req.method()==='GET' || key.startsWith('auth/')) return route.continue()
      const body = req.postDataJSON()
      calls.push({key,body})
      if (key.endsWith('/generate')) return reply({prompt:body.prompt, model_name:body.model_name || 'EvalArena-GPT2',
        generated_text:'Test continuation',full_text:body.prompt+' Test continuation',strategy:body.strategy})
      if (key==='rag/query') return reply({status:'Generated',question:body.question,answer:'Test answer',
        sources:[{id:'test#0',reference:'Source 1',source:'test'}],cited_sources:[1],citation_status:'present_unverified'})
      if (key==='rag/evaluate') return reply({...evaluation,scoring_protocol:'legacy-guarded-v1',claim_statuses:[]})
      if (key==='jobs') return reply({id:fixtureID})
      return route.abort()
    })
    await go('LLM Playground')
    await button('Compare models').click()
    await label('Model A').selectOption('evalarena-gpt2')
    await label('Model B').selectOption('qwen2.5:1.5b')
    await label('Prompt').fill('Fixture')
    const submit = region('Shared prompt').getByRole('button',{name:'Compare models'})
    await page.locator('[name=Btop_p]').fill('0')
    await submit.click()
    await page.getByText('Temperature and Top-P must be greater than zero.').waitFor()
    assert.equal(calls.length,0)
    await page.locator('[name=Btop_p]').fill('0.8')
    await page.locator('[name=Bseed]').fill('7')
    const order = []
    for (const event of ['request','response']) page.on(event,r => {
      if(r.url().endsWith('/generate')) order.push(event)
    })
    await submit.click()
    await expect(page.getByText('End-to-end request (s)')).toHaveCount(2)
    assert.deepEqual(order,['request','response','request','response'])
    assert.deepEqual(calls.map(c=>c.key),['llm/generate','llm/ollama/generate'])
    assert.equal(calls[1].body.seed,7)
    assert.equal(calls[1].body.top_p,0.8)
    assert.equal(calls[1].body.model_name,'qwen2.5:1.5b')
    await region('Response B').getByRole('button',{name:'Evaluate response'}).click()
    await expect(page.getByRole('textbox',{name:'Candidate answer'})).toHaveValue('Test continuation')
    await button('RAG Studio').click()
    await label('Question').fill('Test question')
    await button('Ask knowledge base').click()
    await button('Evaluate response').click()
    await expect(page.getByRole('textbox',{name:'Candidate answer'})).toHaveValue('Test answer')
    await label('Reference answer').fill('Reference')
    await label('Retrieved context').fill('Evidence')
    await label('Execution').selectOption('save')
    await button('Run evaluation').click()
    await page.getByText('Answer evaluation',{exact:true}).waitFor()
    assert.equal(calls.at(-1).body.persist,true)
    await label('Execution').selectOption('job')
    await button('Run evaluation').click()
    await region('Job details').getByText('Claim verification').waitFor()
    assert.equal(calls.at(-1).body.job_type,'rag_evaluation')
    await page.setViewportSize({width:320,height:844})
    await checkWidth()
    await verifyClaimExperiment(region('Job details'))
    await page.setViewportSize({width:1440,height:960})
    console.log('Sequential submission, prevalidation, handoff, saved evaluation, claims and linked experiment OK')
    return
  }
  throw Error('Unknown check ' + step)
}
