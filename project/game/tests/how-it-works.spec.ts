import { test,expect } from '@playwright/test';
test('public explanation page shows verified research, interactive ranking and notebook excerpts',async({page})=>{
 await page.setViewportSize({width:1440,height:1000});await page.goto('/how-it-works');
 await expect(page.getByRole('heading',{name:'Visual geolocation in mainland Spain'})).toBeVisible();
 await page.getByRole('button',{name:/Rank references/}).click();await expect(page.locator('.pipeline-detail')).toContainText('All references remain eligible');
 const slider=page.getByLabel('Illustrative geographic weight');await slider.focus();await slider.press('Home');await expect(page.locator('.ranking-candidates .winning')).toContainText('A · strongest visual match');await page.getByRole('button',{name:'Use deployed λ = 0.005'}).click();await expect(page.locator('.ranking-candidates .winning')).toContainText('B · supported area');
 await expect(page.locator('.cohort-grid article')).toHaveCount(4);await expect(page.locator('.cohort-grid article').nth(0)).toContainText('36.5');await expect(page.locator('.cohort-grid article').nth(1)).toContainText('21.2');await expect(page.locator('.cohort-grid article').nth(2)).toContainText('99.7');
 await expect(page.locator('.cohort-grid article').nth(3)).toContainText('44.7');await expect(page.locator('.evaluation-warning')).toContainText('66.13%');const testFigure=await page.request.get('/research/final-test.png');expect(testFigure.status()).toBe(200);
 await page.getByText('Is the classroom game a new benchmark?',{exact:true}).click();await expect(page.locator('.faq-list')).toContainText('1,816-photo mainland official-test set');
 await page.getByText('Selected excerpts from the actual research notebook',{exact:true}).click();await expect(page.locator('.notebook-excerpt')).toHaveCount(4);
 const graph=await page.request.get('/research/progression.png');expect(graph.status()).toBe(200);expect(graph.headers()['content-type']).toContain('image/png');
 await page.getByRole('heading',{name:'Image encoding, area prediction and reference retrieval'}).scrollIntoViewIfNeeded();await page.screenshot({path:'test-results/screenshots/how-model.png'});
 await page.setViewportSize({width:390,height:844});await page.goto('/how-it-works');await expect(page.getByRole('heading',{name:'Visual geolocation in mainland Spain'})).toBeVisible();expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBe(390);
});
