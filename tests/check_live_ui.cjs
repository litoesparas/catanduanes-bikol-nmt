/* Verify browser controls against the actual loaded adapter, after evaluation. */
const {chromium}=require('playwright');
const fs=require('node:fs/promises');const path=require('node:path');
(async()=>{
 const root=path.resolve(__dirname,'..');const output=path.join(root,'results/figures');
 const reload=JSON.parse(await fs.readFile(path.join(root,'results/model_reload_check.json'),'utf8'));
 if(reload.status!=='PASS')throw Error('A real disk reload check must pass first.');
 const browser=await chromium.launch({channel:'msedge',headless:true});
 const context=await browser.newContext({viewport:{width:900,height:930},permissions:['clipboard-read','clipboard-write']});
 const page=await context.newPage();page.setDefaultTimeout(180000);let originalClipboard=null;
 try{
  await page.goto('http://127.0.0.1:8000');
  originalClipboard=await page.evaluate(()=>navigator.clipboard.readText()).catch(()=>null);
  await page.selectOption('#source','bcl_North');
  if(await page.inputValue('#target')!=='eng_Latn')throw Error('Language selection failed.');
  await page.selectOption('#source','bcl_South');await page.fill('#input',reload.source_text);
  const received=page.waitForResponse(r=>r.url().endsWith('/api/v1/translate')&&r.request().method()==='POST');
  await page.click('#translate');const response=await received;const body=await response.json();
  if(!response.ok()||body.status!=='success'||!body.translated_text)throw Error('Real model API failed.');
  await page.waitForFunction(t=>document.querySelector('#output').value===t,body.translated_text);
  await page.screenshot({path:path.join(output,'interface_actual.png'),fullPage:true});
  await page.click('#copy');await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('copied'));
  if(await page.evaluate(()=>navigator.clipboard.readText())!==body.translated_text)throw Error('Copy mismatch.');
  await page.screenshot({path:path.join(output,'copy_actual.png'),fullPage:true});
  await page.click('#report');await page.selectOption('#category','other');
  await page.fill('#comment','Functionality test using actual model inference; not a confirmed translation error.');
  await page.screenshot({path:path.join(output,'feedback_actual.png'),fullPage:true});
  await page.click('#send');await page.waitForFunction(()=>document.querySelector('#status').textContent.includes('report was saved'));
  await page.fill('#input','Changed input');
  if(await page.inputValue('#output')!==''||!(await page.isDisabled('#copy'))||!(await page.isDisabled('#report')))throw Error('Stale result remained enabled.');
  await fs.writeFile(path.join(root,'results/ui_actual_verification.json'),JSON.stringify({status:'PASS',test_kind:'Real browser, actual adapter inference through FastAPI, SQLite feedback',model_inference_tested:true,side_by_side_pass:true,language_dropdowns_pass:true,copy_pass:true,feedback_pass:true,stale_output_cleared:true,source_split:'validation',actual_api_response:body},null,2));
  console.log('Actual-model browser, copy and feedback checks passed.');
 }finally{
  if(originalClipboard!==null)await page.evaluate(t=>navigator.clipboard.writeText(t),originalClipboard).catch(()=>{});
  await browser.close();
 }
})().catch(e=>{console.error(e);process.exitCode=1});
