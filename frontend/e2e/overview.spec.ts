import { expect, test } from '@playwright/test'

test('keeps navigation accessible and overview cards contained as the viewport changes', async ({ page }) => {
  const { SMOKE_EMAIL, SMOKE_PASSWORD } = process.env
  test.skip(!SMOKE_EMAIL || !SMOKE_PASSWORD, 'Supply credentials for the isolated dashboard stack.')
  await page.emulateMedia({ colorScheme: 'light', reducedMotion: 'reduce' })
  await page.goto('/#/overview')
  await page.getByLabel('Email address').fill(SMOKE_EMAIL!)
  await page.getByLabel('Password').fill(SMOKE_PASSWORD!)
  await page.getByRole('button', { name: 'Sign in' }).click()
  await page.getByRole('button', { name: 'Collapse sidebar' }).click()
  await expect(page.getByRole('link', { name: 'Overview', exact: true })).toHaveAttribute('aria-current', 'page')
  await page.getByRole('button', { name: 'Switch to dark theme' }).click()
  await page.reload()
  await expect(page.getByRole('button', { name: 'Switch to light theme' })).toBeVisible()
  await expect(page.getByRole('region', { name: 'Job distribution' }).getByText('Completed')).toBeVisible()

  for (const width of [768, 390, 320]) {
    await page.setViewportSize({ width, height: 844 })
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width)
    const cards = page.locator('.stat-card')
    await expect(cards).toHaveCount(4)
    expect(await cards.evaluateAll(elements => elements.every(element => {
      const card = element.getBoundingClientRect()
      const symbol = element.querySelector('svg')!.getBoundingClientRect()
      return symbol.top >= card.top && symbol.bottom <= card.bottom && symbol.left >= card.left && symbol.right <= card.right
    }))).toBe(true)
  }

  const open = page.getByRole('button', { name: 'Open navigation' })
  await open.click()
  await expect(page.getByRole('dialog', { name: 'Navigation' })).toBeVisible()
  await page.keyboard.press('Escape')
  await expect(open).toBeFocused()
  await open.click()
  await page.getByRole('link', { name: 'Training lab', exact: true }).click()
  await expect(page.getByRole('dialog')).toHaveCount(0)
  await expect(page.getByRole('heading', { name: 'Training laboratory' })).toBeVisible()
})
