import test from "node:test";
import assert from "node:assert/strict";
import { contractFromForm, ResearchMathContractSchema } from "./research-math-contracts.ts";
import { requestResearchMath } from "./research-math-client.ts";

function form(values: Array<[string,string]>) {
  const fields = new FormData();
  for (const [key, value] of values) fields.append(key, value);
  return fields;
}
const result = {
  source: "deterministic_research_math_v1",
  model_used: false,
  operation: "both_changes",
  status: "computed",
  reply: "**-12.00 percentage points** and **-100.00%**",
  warnings: ["Calculated only from the supplied operands."],
};
test("the form converts reviewed rate operands to the explicit contract, not chat syntax", () => {
  const contract=contractFromForm(form([
    ["operation","both_changes"],["baseline","12"],["after","0"],
    ["unit","kg"],["out_of_scope","compare papers"],
  ]));
  assert.deepEqual(contract,{operation:"both_changes",baseline:"12",after:"0",unit:"%"});
});
test("relative change keeps decimal strings and explicit unit without converting to JS numbers", () => {
  assert.deepEqual(
    contractFromForm(form([
      ["operation","relative_change"],["baseline","0.000000000001"],["after","0.000000000004"],["unit","mg/L"],
    ])),
    {operation:"relative_change",baseline:"0.000000000001",after:"0.000000000004",unit:"mg/L"},
  );
});
test("blank fields become null instead of accidental zero", () => {
  assert.deepEqual(contractFromForm(form([
    ["operation","relative_change"],["baseline",""],["after","0"],["unit","%"],
  ])), {operation:"relative_change",baseline:null,after:"0",unit:"%"});
});
test("pooled form arrays preserve row order and missing count", () => {
  assert.deepEqual(contractFromForm(form([
    ["operation","pooled_mean"],["group_n","10"],["group_mean","12"],["group_unit","mg/L"],
    ["group_n",""],["group_mean","18"],["group_unit","mg/L"],
  ])),{operation:"pooled_mean",groups:[
    {n:"10",mean:"12",unit:"mg/L"},{n:null,mean:"18",unit:"mg/L"},
  ]});
});
test("the uncertainty form omits stale hidden operands and accepts explicit t critical values", () => {
  assert.deepEqual(contractFromForm(form([
    ["operation","ci_halfwidth"],["method","normal"],["confidence_pct","95"],["unit","kg"],
    ["uncertainty_kind","se"],["se","0.5"],["sd","9"],["n","3"],["critical_value","10"],
  ])),{operation:"ci_halfwidth",method:"normal",confidence_pct:"95",unit:"kg",se:"0.5"});
  assert.deepEqual(contractFromForm(form([
    ["operation","ci_halfwidth"],["method","student_t"],["confidence_pct","95"],["unit","kg"],
    ["uncertainty_kind","sd_n"],["sd","2"],["n","4"],["critical_value","3.182"],
  ])),{operation:"ci_halfwidth",method:"student_t",confidence_pct:"95",unit:"kg",sd:"2",n:"4",critical_value:"3.182"});
});
test("malformed operands, invalid operations, mismatched rows and extra contract keys are rejected", () => {
  assert.throws(()=>contractFromForm(form([["operation","both_changes"],["baseline","12/2"],["after","0"]])));
  assert.throws(()=>contractFromForm(form([["operation","unsafe"],["baseline","1"]])));
  assert.throws(()=>contractFromForm(form([["operation","pooled_mean"],["group_n","4"],["group_mean","2"]])));
  assert.equal(ResearchMathContractSchema.safeParse({operation:"relative_change",baseline:"1",after:"2",unit:"kg",other:true}).success,false);
  assert.equal(ResearchMathContractSchema.safeParse({operation:"ci_halfwidth",method:"normal",confidence_pct:"95",unit:"kg",sd:"1",se:"2"}).success,false);
});
const contract=contractFromForm(form([["operation","both_changes"],["baseline","12"],["after","0"]]));
test("dedicated request calls exactly one authenticated calculator endpoint with only the reviewed inputs",async()=>{
  const calls: Array<{url:string;init?:RequestInit}>= [];
  const fetchImpl: typeof fetch=async(url,init)=>{
    calls.push({url:String(url),init});
    return new Response(JSON.stringify(result),{status:200});
  };
  const returned=await requestResearchMath(contract,{base:"https://calculation.example.test/",token:"dummy-token",timeoutMs:100,fetchImpl});
  assert.equal(calls.length,1);
  assert.equal(calls[0].url,"https://calculation.example.test/v1/research-math");
  assert.equal(calls[0].init?.redirect,"error");
  assert.equal(new Headers(calls[0].init?.headers).get("Authorization"),"Bearer dummy-token");
  assert.deepEqual(JSON.parse(String(calls[0].init?.body)),contract);
  assert.deepEqual(returned,result);
});
test("backend stale 404 does not fall back to chat/model",async()=>{
  let calls=0;
  const fetchImpl: typeof fetch=async()=>{
    calls++;
    return new Response("not found",{status:404});
  };
  await assert.rejects(requestResearchMath(contract,{base:"https://calculation.example.test",token:"dummy-token",timeoutMs:100,fetchImpl}),/not available on this backend/);
  assert.equal(calls,1);
});
test("a model result or wrong operation cannot be labeled deterministic",async()=>{
  for(const body of [
    {...result,model_used:true},
    {...result,source:"model"},
    {...result,operation:"pooled_mean"},
    {status:"ok",output:{reply:"A model-generated answer"}},
  ]){
    const fetchImpl: typeof fetch=async()=>new Response(JSON.stringify(body),{status:200});
    await assert.rejects(requestResearchMath(contract,{base:"https://calculation.example.test",token:"dummy-token",timeoutMs:100,fetchImpl}),/matching deterministic result/);
  }
});
test("missing configuration causes no external request",async()=>{
  let called=false;
  const fetchImpl: typeof fetch=async()=>{called=true;throw new Error("unexpected");};
  await assert.rejects(requestResearchMath(contract,{base:"",token:"dummy-token",timeoutMs:100,fetchImpl}),/not configured/);
  assert.equal(called,false);
});
test("provider errors are not printed to the user",async()=>{
  const fetchImpl: typeof fetch=async()=>{throw new Error("secret-token-dummy");};
  await assert.rejects(requestResearchMath(contract,{base:"https://calculation.example.test",token:"dummy-token",timeoutMs:100,fetchImpl}),err=> err instanceof Error && !err.message.includes("secret-token-dummy") && err.message.includes("No calculation was verified"));
});
