import { expect, test } from '@playwright/test'

const email = process.env.SMOKE_EMAIL
const password = process.env.SMOKE_PASSWORD

test('signs in, submits real training, and displays its persisted result', async ({ page }) => {
  test.skip(!email || !password, 'Supply credentials for the isolated dashboard stack.')
  await page.goto('/#/overview')
  await page.getByLabel('Email address').fill(email!)
  await page.getByLabel('Password').fill(password!)
  await page.getByRole('button', { name: 'Sign in' }).click()
  await expect(page.getByRole('heading', { name: 'Workspace overview' })).toBeVisible()
  await expect(page.getByRole('region', { name: 'System health' }).getByText('PostgreSQL', { exact: true })).toBeVisible()
  if (process.env.EVALARENA_SMOKE_SCREENSHOT) {
    await page.screenshot({ path: process.env.EVALARENA_SMOKE_SCREENSHOT, fullPage: true })
  }
  await page.getByRole('link', { name: 'Training lab', exact: true }).click()
  await page.getByLabel('Epochs', { exact: true }).fill('3')
  await page.getByRole('button', { name: 'Submit training job' }).click()
  const result = page.getByRole('region', { name: 'Job details' })
  await expect(result.getByText('completed', { exact: true })).toBeVisible({ timeout: 70_000 })
  await expect(result.getByText('100%', { exact: true })).toBeVisible()
  await expect(result.getByText('Testing accuracy', { exact: true })).toBeVisible()
  await expect(result.getByRole('img', { name: 'Loss across 3 completed epochs' })).toBeVisible()
  await result.getByRole('link', { name: 'View experiment' }).click()
  await expect(page.getByRole('heading', { name: 'Experiment details' })).toBeVisible()
  await expect(page.getByText('Test · accuracy', { exact: true })).toBeVisible()
  await page.setViewportSize({ width: 390, height: 844 })
  await page.getByRole('button', { name: 'Open navigation' }).click()
  await page.getByRole('link', { name: 'Job center', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'Job center' })).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390)
})
