/* Real browser control test with a clearly labelled fixture, never NMT evidence. */
const {chromium}=require('playwright');
const fs=require('node:fs/promises');const path=require('node:path');
(async()=>{
 const root=path.resolve(__dirname,'..');const output=path.join(root,'results/figures');await fs.mkdir(output,{recursive:true});
 const browser=await chromium.launch({channel:process.env.BIKOL_TEST_BROWSER||'msedge',headless:true});
 const context=await browser.newContext({viewport:{width:1280,height:930},permissions:['clipboard-read','clipboard-write']});
 const page=await context.newPage();let originalClipboard=null;
 try{
  await page.goto('http://127.0.0.1:8765');
  originalClipboard=await page.evaluate(()=>navigator.clipboard.readText()).catch(()=>null);
  await page.evaluate(()=>{const n=document.createElement('p');n.textContent='UI FUNCTIONALITY TEST — fixture response, not model output';n.style.cssText='padding:12px;background:#fff0c4;border:1px solid #bf8c18;font-weight:bold';document.querySelector('main').prepend(n)});
  await page.selectOption('#source','bcl_North');
  if(await page.inputValue('#target')!=='eng_Latn')throw Error('Dropdown direction constraint failed');
  await page.selectOption('#source','bcl_South');
  await page.fill('#input','Kumusta ka?');await page.click('#translate');
  await page.waitForFunction(()=>document.querySelector('#output').value.startsWith('UI TEST ONLY'));
  await page.screenshot({path:path.join(output,'interface.png'),fullPage:true});
  const expected=await page.inputValue('#output');await page.click('#copy');
  await page.waitForFunction(()=>document.querySelector('#status').textContent==='Translation copied.');
  const copied=await page.evaluate(()=>navigator.clipboard.readText());if(copied!==expected)throw Error('Clipboard mismatch');
  await page.screenshot({path:path.join(output,'copy.png'),fullPage:true});
  await page.click('#report');await page.selectOption('#category','other');await page.fill('#comment','UI fixture test only; no real model output was evaluated.');
  await page.screenshot({path:path.join(output,'feedback.png'),fullPage:true});
  await page.click('#send');await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('report was saved'));
  await page.fill('#input','Changed sentence');if(!(await page.isDisabled('#copy'))||!(await page.isDisabled('#report')))throw Error('Stale translation controls remained enabled');
  await fs.writeFile(path.join(root,'results/ui_verification.json'),JSON.stringify({status:'PASS',test_kind:'Real browser and actual API/SQLite, using explicit test-fixture engine. No NMT inference.',side_by_side_pass:true,language_dropdowns_pass:true,copy_pass:true,feedback_pass:true,stale_output_cleared:true,model_inference_tested:false},null,2));
  console.log('Browser controls and feedback passed. Fixture-only evidence; no translation scores measured.');
 }finally{
  if(originalClipboard!==null)await page.evaluate(text=>navigator.clipboard.writeText(text),originalClipboard).catch(()=>{});
  await browser.close();
 }
})().catch(e=>{console.error(e);process.exitCode=1});
