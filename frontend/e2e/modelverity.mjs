// Opt in on a private test installation. Creates and deletes a tiny classifier and its result.
import { chromium, expect } from '@playwright/test'
import assert from 'node:assert/strict'
import process from 'node:process'
import console from 'node:console'
import { Buffer } from 'node:buffer'
import { randomUUID } from 'node:crypto'

const browser = await chromium.launch()
const page = await browser.newPage({baseURL:'http://127.0.0.1:5173',viewport:{width:1440,height:960}})
const errors=[]
page.on('pageerror',error=>errors.push(error.name))
const action=name=>page.getByRole('button',{name,exact:true})
const filename='iris-'+randomUUID().slice(0,8)+'.json'
try {
  await page.goto('/')
  await page.getByLabel('Email address').fill(process.env.SMOKE_EMAIL)
  await page.getByLabel('Password').fill(process.env.SMOKE_PASSWORD)
  await action('Sign in').click()
  await page.getByRole('heading',{name:'What would you like to test?'}).waitFor({timeout:15000})
  await action('Upload file').click()
  const weights=[[0,0,0,0],[0,0,0,0],[0,0,0,0]]
  await page.getByLabel('Model file').setInputFiles({name:filename,mimeType:'application/json',
    buffer:Buffer.from(JSON.stringify({weights,bias:[1,0,0]}))})
  await action('Validate file').click()
  await expect(page.getByRole('combobox',{name:'Model',exact:true}).locator('option:checked')).toContainText(filename)
  await action('Start evaluation').click()
  await expect(page.getByRole('heading',{name:filename})).toBeVisible()
  await page.reload()
  await expect(page.getByText('50 / 100',{exact:true})).toBeVisible({timeout:60000})
  await expect(page.getByText('1 of 2 model checks passed',{exact:false})).toBeVisible()
  await action('Read report / PDF').click()
  const frame=page.frameLocator('#mv-report')
  await expect(frame.locator('h2')).toHaveCount(24)
  for (const width of [1440,390,320]) {
    await page.setViewportSize({width,height:900})
    assert(await page.evaluate(()=>globalThis.document.documentElement.scrollWidth<=globalThis.innerWidth))
  }
  for (const format of ['JSON','HTML','Markdown']) {
    const download=page.waitForEvent('download')
    await action(format).click()
    const file=await download
    assert.equal(await file.failure(),null)
    await file.delete()
  }
  page.on('dialog',dialog=>dialog.accept())
  await action('Delete record').click()
  await expect(action('Upload file')).toBeVisible()
  const models=page.getByRole('combobox',{name:'Model',exact:true})
  const selected=await models.locator('option').filter({hasText:filename}).getAttribute('value')
  await models.selectOption(selected)
  await action('Remove').click()
  await expect(models.locator('option').filter({hasText:filename})).toHaveCount(0)
  await action('Sign out').click()
  await expect(action('Sign in')).toBeVisible()
  assert.deepEqual(errors,[])
  console.log('Classifier, reload, score, 24 sections, responsive layout, exports and deletion passed.')
} finally {
  await browser.close()
}
